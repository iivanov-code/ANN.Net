using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Time masking (SpecAugment): <see cref="Count"/> stretches of 1 to <see cref="MaxWidth"/> positions of the input
    /// sequence are set to <see cref="Fill"/>. Inputs only, for denoising and robustness: the targets stay, so a
    /// sequence labeller still has to label the masked positions
    /// </summary>
    public sealed class TimeMasking : AugmentationStep, ISequenceAugmentation
    {
        public TimeMasking(int maxWidth, int count = 1, float fill = 0, float probability = 1)
            : base(probability)
        {
            if (maxWidth < 1) throw new ArgumentOutOfRangeException(nameof(maxWidth), maxWidth, "The width must be at least 1");
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one mask is needed");
            MaxWidth = maxWidth;
            Count = count;
            Fill = fill;
        }

        public int MaxWidth { get; }

        public int Count { get; }

        public float Fill { get; }

        public (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var result = (Quad[][])sequence.Clone();
            if (sequence.Length == 0) return (result, targets);

            for (int mask = 0; mask < Count; mask++)
            {
                int width = 1 + random.Next(Math.Min(MaxWidth, sequence.Length));
                int start = random.Next(sequence.Length - width + 1);
                for (int t = start; t < start + width; t++)
                {
                    var filled = new Quad[sequence[t].Length];
                    Array.Fill(filled, (Quad)Fill);
                    result[t] = filled;
                }
            }

            return (result, targets);
        }
    }

    /// <summary>
    /// Feature masking (the frequency masking of SpecAugment): <see cref="Count"/> bands of 1 to
    /// <see cref="MaxWidth"/> features are set to <see cref="Fill"/> at every position. Inputs only
    /// </summary>
    public sealed class FeatureMasking : AugmentationStep, ISequenceAugmentation
    {
        public FeatureMasking(int maxWidth, int count = 1, float fill = 0, float probability = 1)
            : base(probability)
        {
            if (maxWidth < 1) throw new ArgumentOutOfRangeException(nameof(maxWidth), maxWidth, "The width must be at least 1");
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one mask is needed");
            MaxWidth = maxWidth;
            Count = count;
            Fill = fill;
        }

        public int MaxWidth { get; }

        public int Count { get; }

        public float Fill { get; }

        public (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            if (sequence.Length == 0 || sequence[0].Length == 0) return ((Quad[][])sequence.Clone(), targets);

            int features = sequence[0].Length;
            var masked = new bool[features];
            for (int mask = 0; mask < Count; mask++)
            {
                int width = 1 + random.Next(Math.Min(MaxWidth, features));
                int start = random.Next(features - width + 1);
                for (int f = start; f < start + width; f++) masked[f] = true;
            }

            var result = new Quad[sequence.Length][];
            for (int t = 0; t < sequence.Length; t++)
            {
                result[t] = (Quad[])sequence[t].Clone();
                for (int f = 0; f < Math.Min(features, result[t].Length); f++)
                {
                    if (masked[f]) result[t][f] = Fill;
                }
            }

            return (result, targets);
        }
    }

    /// <summary>
    /// Shifts the sequence by up to <see cref="MaxShift"/> positions either way. Targets of one vector per position
    /// (the same length as the sequence) shift with it, so sequence labelling stays aligned; other targets (one for the
    /// whole sequence) are kept. With <see cref="Wrap"/> (the default) the positions pushed out come back at the other
    /// end; otherwise new positions are zero vectors whose targets are null, which only networks that skip null targets
    /// (recurrent networks) accept
    /// </summary>
    public sealed class RandomTimeShift : AugmentationStep, ISequenceAugmentation
    {
        public RandomTimeShift(int maxShift, bool wrap = true, float probability = 1)
            : base(probability)
        {
            if (maxShift < 0) throw new ArgumentOutOfRangeException(nameof(maxShift), maxShift, "The shift must not be negative");
            MaxShift = maxShift;
            Wrap = wrap;
        }

        public int MaxShift { get; }

        public bool Wrap { get; }

        public (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            int length = sequence.Length;
            int most = Math.Min(MaxShift, Math.Max(0, length - 1));
            int shift = random.Next((2 * most) + 1) - most;
            bool aligned = targets != null && targets.Length == length;
            return (Shifted(sequence, shift, true), aligned ? Shifted(targets, shift, false) : targets);
        }

        /// <summary>
        /// Position t takes position t - shift
        /// </summary>
        private Quad[][] Shifted(Quad[][] values, int shift, bool inputs)
        {
            var result = new Quad[values.Length][];
            for (int t = 0; t < values.Length; t++)
            {
                int source = t - shift;
                if (Wrap)
                {
                    result[t] = values[((source % values.Length) + values.Length) % values.Length];
                }
                else if (source >= 0 && source < values.Length)
                {
                    result[t] = values[source];
                }
                else
                {
                    result[t] = inputs ? new Quad[values[0].Length] : null;
                }
            }

            return result;
        }
    }

    /// <summary>
    /// Keeps a random window of <see cref="Length"/> consecutive positions of longer sequences. Targets of one vector
    /// per position are cropped with them; other targets are kept. Needs a network that takes sequences of any length
    /// </summary>
    public sealed class RandomTimeCrop : AugmentationStep, ISequenceAugmentation
    {
        public RandomTimeCrop(int length, float probability = 1)
            : base(probability)
        {
            if (length < 1) throw new ArgumentOutOfRangeException(nameof(length), length, "The length must be at least 1");
            Length = length;
        }

        public int Length { get; }

        public (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            if (sequence.Length <= Length) return (sequence, targets);

            int start = random.Next(sequence.Length - Length + 1);
            bool aligned = targets != null && targets.Length == sequence.Length;
            return (sequence[start..(start + Length)], aligned ? targets[start..(start + Length)] : targets);
        }
    }
}
