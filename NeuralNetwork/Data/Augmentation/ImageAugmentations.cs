using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// A step with the chance that a pipeline applies it
    /// </summary>
    public abstract class AugmentationStep : IAugmentation
    {
        protected AugmentationStep(float probability)
        {
            if (!(probability >= 0 && probability <= 1)) throw new ArgumentOutOfRangeException(nameof(probability), probability, "The probability must be in [0, 1]");
            Probability = probability;
        }

        public float Probability { get; }

        internal static void CheckPositive(float value, string name)
        {
            if (!(value > 0) || float.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, "Must be a positive number");
        }

        internal static void CheckNonNegative(float value, string name)
        {
            if (!(value >= 0) || float.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, "Must be a non-negative number");
        }

        internal static void CheckRange(float low, float high, string name)
        {
            if (!(low > 0 && low <= high) || float.IsInfinity(high)) throw new ArgumentOutOfRangeException(name, $"[{low}, {high}]", "Must be a range of positive numbers");
        }
    }

    /// <summary>
    /// A step that moves values around: it moves a target of the context's <see cref="AugmentationContext.TargetShape"/>
    /// the same way
    /// </summary>
    public abstract class GeometricAugmentation : AugmentationStep, ISampleAugmentation
    {
        protected GeometricAugmentation(float probability)
            : base(probability)
        {
        }

        public (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            SampleShape shape = context.ShapeOf(input);
            SampleShape? targetShape = context.TargetShapeOf(target, shape);
            Func<Quad[], SampleShape, bool, Quad[]> transform = Draw(shape, context.Random);
            return (transform(input, shape, false), targetShape is SampleShape t ? transform(target, t, true) : target);
        }

        /// <summary>
        /// Draws the random parameters for a sample of <paramref name="shape"/> and returns the transform, which is
        /// applied to the input and to a moving target alike (told which it is, as targets are padded with 0)
        /// </summary>
        internal abstract Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random);
    }

    /// <summary>
    /// Mirrors left and right (the width axis; the time axis of a signal)
    /// </summary>
    public sealed class HorizontalFlip : GeometricAugmentation
    {
        public HorizontalFlip(float probability = 0.5f)
            : base(probability)
        {
        }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random) => (x, s, _) => Geometry.Flip(x, s, 2);
    }

    /// <summary>
    /// Mirrors top and bottom (the height axis)
    /// </summary>
    public sealed class VerticalFlip : GeometricAugmentation
    {
        public VerticalFlip(float probability = 0.5f)
            : base(probability)
        {
        }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random) => (x, s, _) => Geometry.Flip(x, s, 1);
    }

    /// <summary>
    /// Mirrors front and back of a volume, or reverses the frames of a video (the depth axis)
    /// </summary>
    public sealed class DepthFlip : GeometricAugmentation
    {
        public DepthFlip(float probability = 0.5f)
            : base(probability)
        {
        }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random) => (x, s, _) => Geometry.Flip(x, s, 0);
    }

    /// <summary>
    /// Pads height and width by <see cref="Padding"/> on every side and crops a window of the original size at a random
    /// place, as the usual CIFAR augmentation. A signal is padded along its length only
    /// </summary>
    public sealed class RandomCrop : GeometricAugmentation
    {
        public RandomCrop(int padding, PaddingMode mode = PaddingMode.Constant, float fill = 0, float probability = 1)
            : base(probability)
        {
            if (padding < 0) throw new ArgumentOutOfRangeException(nameof(padding), padding, "The padding must not be negative");
            Padding = padding;
            Mode = mode;
            Fill = fill;
        }

        public int Padding { get; }

        public PaddingMode Mode { get; }

        /// <summary>
        /// The value of constant padding of inputs; moving targets are padded with 0
        /// </summary>
        public float Fill { get; }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random)
        {
            int dy = shape.Height > 1 ? random.Next((2 * Padding) + 1) - Padding : 0;
            int dx = shape.Width > 1 ? random.Next((2 * Padding) + 1) - Padding : 0;
            return Shifter(dy, dx, Mode, Fill);
        }

        internal static Func<Quad[], SampleShape, bool, Quad[]> Shifter(int dy, int dx, PaddingMode mode, float fill) =>
            (x, s, target) => Geometry.Shift(x, s, 0, dy, dx, mode, target ? 0 : fill);
    }

    /// <summary>
    /// Moves the content by up to <see cref="MaxFraction"/> of the height and of the width in each direction (whole
    /// pixels), padding by <see cref="Mode"/>
    /// </summary>
    public sealed class RandomTranslation : GeometricAugmentation
    {
        public RandomTranslation(float maxFraction, PaddingMode mode = PaddingMode.Constant, float fill = 0, float probability = 1)
            : base(probability)
        {
            if (!(maxFraction >= 0 && maxFraction <= 1)) throw new ArgumentOutOfRangeException(nameof(maxFraction), maxFraction, "Must be in [0, 1]");
            MaxFraction = maxFraction;
            Mode = mode;
            Fill = fill;
        }

        public float MaxFraction { get; }

        public PaddingMode Mode { get; }

        public float Fill { get; }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random)
        {
            int Shift(int size)
            {
                int most = (int)Math.Round(MaxFraction * size);
                return size > 1 ? random.Next((2 * most) + 1) - most : 0;
            }

            int dy = Shift(shape.Height), dx = Shift(shape.Width);
            return RandomCrop.Shifter(dy, dx, Mode, Fill);
        }
    }

    /// <summary>
    /// Crops a random region of <see cref="MinScale"/> to <see cref="MaxScale"/> of the area with an aspect ratio
    /// (width / height) of <see cref="MinRatio"/> to <see cref="MaxRatio"/> (drawn on a log scale) and resizes it to the
    /// whole frame with bilinear sampling, as torchvision's RandomResizedCrop. A signal takes a share of its length; when
    /// ten draws do not fit, the sample stays whole
    /// </summary>
    public sealed class RandomResizedCrop : GeometricAugmentation
    {
        public RandomResizedCrop(float minScale = 0.08f, float maxScale = 1, float minRatio = 3f / 4, float maxRatio = 4f / 3, float probability = 1)
            : base(probability)
        {
            CheckRange(minScale, maxScale, nameof(minScale));
            if (maxScale > 1) throw new ArgumentOutOfRangeException(nameof(maxScale), maxScale, "The scale cannot exceed 1");
            CheckRange(minRatio, maxRatio, nameof(minRatio));
            MinScale = minScale;
            MaxScale = maxScale;
            MinRatio = minRatio;
            MaxRatio = maxRatio;
        }

        public float MinScale { get; }

        public float MaxScale { get; }

        public float MinRatio { get; }

        public float MaxRatio { get; }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random)
        {
            int top = 0, left = 0, height = shape.Height, width = shape.Width;
            for (int attempt = 0; attempt < 10; attempt++)
            {
                double scale = Data.Augmentation.Draw.Uniform(random, MinScale, MaxScale);
                int h, w;
                if (shape.Height == 1)
                {
                    h = 1;
                    w = (int)Math.Round(scale * shape.Width);
                }
                else
                {
                    double ratio = Math.Exp(Data.Augmentation.Draw.Uniform(random, Math.Log(MinRatio), Math.Log(MaxRatio)));
                    double area = scale * shape.Height * shape.Width;
                    w = (int)Math.Round(Math.Sqrt(area * ratio));
                    h = (int)Math.Round(Math.Sqrt(area / ratio));
                }

                if (w >= 1 && w <= shape.Width && h >= 1 && h <= shape.Height)
                {
                    top = random.Next(shape.Height - h + 1);
                    left = random.Next(shape.Width - w + 1);
                    height = h;
                    width = w;
                    break;
                }
            }

            return (x, s, _) => Geometry.ResizeCrop(x, s, top, left, height, width);
        }
    }

    /// <summary>
    /// Rotates every frame by a random number of quarter turns: 1, 2 or 3 for square frames, a half turn otherwise.
    /// Exact, no interpolation
    /// </summary>
    public sealed class RandomRotation90 : GeometricAugmentation
    {
        public RandomRotation90(float probability = 0.5f)
            : base(probability)
        {
        }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random)
        {
            int turns = shape.Height == shape.Width ? 1 + random.Next(3) : 2;
            return (x, s, _) => Geometry.Rotate90(x, s, turns);
        }
    }

    /// <summary>
    /// Rotates every frame about its centre by an angle drawn from [-<see cref="MaxDegrees"/>,
    /// <see cref="MaxDegrees"/>] (positive is counter-clockwise) with bilinear sampling; corners that come from outside
    /// take <see cref="Fill"/>. Needs frames of at least two rows and columns
    /// </summary>
    public sealed class RandomRotation : GeometricAugmentation
    {
        public RandomRotation(float maxDegrees, float fill = 0, float probability = 1)
            : base(probability)
        {
            CheckNonNegative(maxDegrees, nameof(maxDegrees));
            MaxDegrees = maxDegrees;
            Fill = fill;
        }

        public float MaxDegrees { get; }

        public float Fill { get; }

        internal override Func<Quad[], SampleShape, bool, Quad[]> Draw(SampleShape shape, Random random)
        {
            if (shape.Height < 2 || shape.Width < 2) throw new ArgumentException($"Rotation needs frames of at least 2x2, not {shape}", nameof(shape));
            double degrees = Data.Augmentation.Draw.Uniform(random, -MaxDegrees, MaxDegrees);
            float fill = Fill;
            return (x, s, target) => Geometry.Rotate(x, s, degrees, target ? 0 : fill);
        }
    }
}
