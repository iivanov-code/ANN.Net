using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Adds normal noise of mean 0 and standard deviation <see cref="StandardDeviation"/> to every value of an input,
    /// or of every vector of a sequence. Inputs only: targets are kept
    /// </summary>
    public sealed class GaussianNoise : AugmentationStep, ISampleAugmentation, ISequenceAugmentation
    {
        public GaussianNoise(float standardDeviation, float probability = 1)
            : base(probability)
        {
            CheckNonNegative(standardDeviation, nameof(standardDeviation));
            StandardDeviation = standardDeviation;
        }

        public float StandardDeviation { get; }

        public (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(input);
            ArgumentNullException.ThrowIfNull(context);
            return (Noisy(input, context.Random), target);
        }

        public (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var result = new Quad[sequence.Length][];
            for (int t = 0; t < sequence.Length; t++) result[t] = Noisy(sequence[t], random);
            return (result, targets);
        }

        private Quad[] Noisy(Quad[] values, Random random)
        {
            var result = new Quad[values.Length];
            for (int i = 0; i < values.Length; i++) result[i] = (Quad)((float)values[i] + (StandardDeviation * Draw.Gaussian(random)));
            return result;
        }
    }

    /// <summary>
    /// Random brightness, contrast and saturation, each scaled by a factor drawn from [max(0, 1 - amount), 1 + amount]
    /// (0 leaves it out), in that order and without clamping, as torchvision's ColorJitter:
    /// <list type="bullet">
    /// <item>brightness multiplies the values;</item>
    /// <item>contrast moves the values away from (or towards) their mean;</item>
    /// <item>saturation moves every channel away from the grey value of its position: the luminance
    /// 0.299 R + 0.587 G + 0.114 B for three channels, the mean of the channels otherwise, nothing for one channel.</item>
    /// </list>
    /// For data that is not RGB (spectral bands, sensor channels, feature maps) <see cref="PerChannel"/> draws brightness
    /// and contrast for every channel on its own, about the channel's own mean, a per-channel gain and contrast jitter;
    /// saturation then means "how much the channels differ at each position"
    /// </summary>
    public sealed class ColorJitter : AugmentationStep, ISampleAugmentation
    {
        public ColorJitter(float brightness = 0, float contrast = 0, float saturation = 0, bool perChannel = false, float probability = 1)
            : base(probability)
        {
            CheckNonNegative(brightness, nameof(brightness));
            CheckNonNegative(contrast, nameof(contrast));
            CheckNonNegative(saturation, nameof(saturation));
            Brightness = brightness;
            Contrast = contrast;
            Saturation = saturation;
            PerChannel = perChannel;
        }

        public float Brightness { get; }

        public float Contrast { get; }

        public float Saturation { get; }

        /// <summary>
        /// Draws brightness and contrast for every channel on its own, with the contrast about the channel's mean
        /// </summary>
        public bool PerChannel { get; }

        public (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            SampleShape shape = context.ShapeOf(input);
            Random random = context.Random;
            int channels = shape.Channels, positions = shape.Positions;
            var x = new double[input.Length];
            for (int i = 0; i < x.Length; i++) x[i] = (float)input[i];

            if (Brightness > 0)
            {
                double factor = Factor(random, Brightness);
                for (int c = 0; c < channels; c++)
                {
                    if (PerChannel && c > 0) factor = Factor(random, Brightness);
                    for (int p = 0; p < positions; p++) x[(c * positions) + p] *= factor;
                }
            }

            if (Contrast > 0) AdjustContrast(x, channels, positions, random);
            if (Saturation > 0 && channels > 1) AdjustSaturation(x, channels, positions, Factor(random, Saturation));

            var result = new Quad[x.Length];
            for (int i = 0; i < x.Length; i++) result[i] = (Quad)x[i];
            return (result, target);
        }

        private void AdjustContrast(double[] x, int channels, int positions, Random random)
        {
            if (!PerChannel)
            {
                double factor = Factor(random, Contrast), mean = 0;
                foreach (double v in x) mean += v;
                mean /= x.Length;
                for (int i = 0; i < x.Length; i++) x[i] = mean + (factor * (x[i] - mean));
                return;
            }

            for (int c = 0; c < channels; c++)
            {
                double factor = Factor(random, Contrast), mean = 0;
                for (int p = 0; p < positions; p++) mean += x[(c * positions) + p];
                mean /= positions;
                for (int p = 0; p < positions; p++) x[(c * positions) + p] = mean + (factor * (x[(c * positions) + p] - mean));
            }
        }

        private static void AdjustSaturation(double[] x, int channels, int positions, double factor)
        {
            for (int p = 0; p < positions; p++)
            {
                double grey = 0;
                if (channels == 3)
                {
                    grey = (0.299 * x[p]) + (0.587 * x[positions + p]) + (0.114 * x[(2 * positions) + p]);
                }
                else
                {
                    for (int c = 0; c < channels; c++) grey += x[(c * positions) + p];
                    grey /= channels;
                }

                for (int c = 0; c < channels; c++) x[(c * positions) + p] = grey + (factor * (x[(c * positions) + p] - grey));
            }
        }

        private static double Factor(Random random, float amount) => Draw.Uniform(random, Math.Max(0, 1 - amount), 1 + amount);
    }

    /// <summary>
    /// Cutout: sets <see cref="Holes"/> boxes of <see cref="Size"/> on every axis longer than 1 (a square of an image, a
    /// cube of a volume, a stretch of a signal), across all channels, to <see cref="Fill"/>. The centre of a box can be
    /// anywhere, so a box at the border is cut off by it. Inputs only
    /// </summary>
    public sealed class Cutout : AugmentationStep, ISampleAugmentation
    {
        public Cutout(int size, int holes = 1, float fill = 0, float probability = 1)
            : base(probability)
        {
            if (size < 1) throw new ArgumentOutOfRangeException(nameof(size), size, "The size must be at least 1");
            if (holes < 1) throw new ArgumentOutOfRangeException(nameof(holes), holes, "At least one hole is needed");
            Size = size;
            Holes = holes;
            Fill = fill;
        }

        public int Size { get; }

        public int Holes { get; }

        public float Fill { get; }

        public (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            SampleShape shape = context.ShapeOf(input);
            var result = (Quad[])input.Clone();
            for (int hole = 0; hole < Holes; hole++)
            {
                var box = new (int Start, int Length)[3];
                for (int axis = 0; axis < 3; axis++)
                {
                    int extent = shape.Extent(axis);
                    if (extent == 1)
                    {
                        box[axis] = (0, 1);
                        continue;
                    }

                    int centre = context.Random.Next(extent);
                    int start = Math.Max(0, centre - (Size / 2)), end = Math.Min(extent, centre - (Size / 2) + Size);
                    box[axis] = (start, Math.Max(0, end - start));
                }

                float fill = Fill;
                Geometry.Paste(result, shape, box, null, () => fill);
            }

            return (result, target);
        }
    }

    /// <summary>
    /// Random erasing: a box of <see cref="MinScale"/> to <see cref="MaxScale"/> of the height x width area with an
    /// aspect ratio (width / height) of <see cref="MinRatio"/> to <see cref="MaxRatio"/>, wholly inside the frame, through
    /// all channels and frames, is set to <see cref="Fill"/>, or to standard normal values when it is null. A signal
    /// erases a stretch of its length. When ten draws do not fit, nothing is erased. Inputs only
    /// </summary>
    public sealed class RandomErasing : AugmentationStep, ISampleAugmentation
    {
        public RandomErasing(float minScale = 0.02f, float maxScale = 0.33f, float minRatio = 0.3f, float maxRatio = 3.3f, float? fill = 0, float probability = 0.5f)
            : base(probability)
        {
            CheckRange(minScale, maxScale, nameof(minScale));
            if (maxScale > 1) throw new ArgumentOutOfRangeException(nameof(maxScale), maxScale, "The scale cannot exceed 1");
            CheckRange(minRatio, maxRatio, nameof(minRatio));
            MinScale = minScale;
            MaxScale = maxScale;
            MinRatio = minRatio;
            MaxRatio = maxRatio;
            Fill = fill;
        }

        public float MinScale { get; }

        public float MaxScale { get; }

        public float MinRatio { get; }

        public float MaxRatio { get; }

        /// <summary>
        /// The value of erased positions; null draws standard normal values
        /// </summary>
        public float? Fill { get; }

        public (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            SampleShape shape = context.ShapeOf(input);
            Random random = context.Random;
            for (int attempt = 0; attempt < 10; attempt++)
            {
                double area = Draw.Uniform(random, MinScale, MaxScale) * shape.Height * shape.Width;
                int h, w;
                if (shape.Height == 1)
                {
                    h = 1;
                    w = (int)Math.Round(area);
                }
                else
                {
                    double ratio = Math.Exp(Draw.Uniform(random, Math.Log(MinRatio), Math.Log(MaxRatio)));
                    h = (int)Math.Round(Math.Sqrt(area / ratio));
                    w = (int)Math.Round(Math.Sqrt(area * ratio));
                }

                if (h < 1 || w < 1 || h > shape.Height || w > shape.Width) continue;

                int top = random.Next(shape.Height - h + 1), left = random.Next(shape.Width - w + 1);
                var result = (Quad[])input.Clone();
                float? fill = Fill;
                Geometry.Paste(result, shape, new[] { (0, shape.Depth), (top, h), (left, w) }, null, () => fill ?? (float)Draw.Gaussian(random));
                return (result, target);
            }

            return (input, target);
        }
    }
}
