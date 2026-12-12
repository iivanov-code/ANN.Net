using System;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// How the learning rate changes during training: the learning rate of update n is the starting learning rate of
    /// every optimizer times <see cref="Factor"/>(n), n counting from 0. <c>NetworkTrainer</c> advances it once per
    /// weight update (per sample, or per batch); a <c>LearningRateScheduler</c> applies it to any optimizers
    /// </summary>
    public abstract class LearningRateSchedule
    {
        public abstract double Factor(int step);

        /// <summary>
        /// The same learning rate throughout
        /// </summary>
        public static LearningRateSchedule Constant() => new Function(_ => 1, "constant");

        /// <summary>
        /// Multiplied by <paramref name="gamma"/> every <paramref name="stepSize"/> updates
        /// </summary>
        public static LearningRateSchedule StepDecay(int stepSize, float gamma)
        {
            if (stepSize < 1) throw new ArgumentOutOfRangeException(nameof(stepSize), stepSize, "Must be greater than 0");
            CheckFactor(gamma, nameof(gamma));
            return new Function(step => Math.Pow(gamma, step / stepSize), $"step decay {gamma} every {stepSize}");
        }

        /// <summary>
        /// Multiplied by <paramref name="gamma"/> after every update
        /// </summary>
        public static LearningRateSchedule Exponential(float gamma)
        {
            CheckFactor(gamma, nameof(gamma));
            return new Function(step => Math.Pow(gamma, step), $"exponential {gamma}");
        }

        /// <summary>
        /// Linearly from 1 to <paramref name="endFactor"/> over <paramref name="totalSteps"/> updates, then constant
        /// </summary>
        public static LearningRateSchedule Linear(int totalSteps, float endFactor = 0)
        {
            if (totalSteps < 1) throw new ArgumentOutOfRangeException(nameof(totalSteps), totalSteps, "Must be greater than 0");
            CheckFactor(endFactor, nameof(endFactor));
            return new Function(step => 1 + ((endFactor - 1) * Math.Min(step, totalSteps) / totalSteps), $"linear to {endFactor} in {totalSteps}");
        }

        /// <summary>
        /// Cosine annealing from 1 to <paramref name="minimumFactor"/> over <paramref name="totalSteps"/> updates, then
        /// constant
        /// </summary>
        public static LearningRateSchedule Cosine(int totalSteps, float minimumFactor = 0)
        {
            if (totalSteps < 1) throw new ArgumentOutOfRangeException(nameof(totalSteps), totalSteps, "Must be greater than 0");
            CheckFactor(minimumFactor, nameof(minimumFactor));
            return new Function(step => minimumFactor + ((1 - minimumFactor) * (1 + Math.Cos(Math.PI * Math.Min(step, totalSteps) / totalSteps)) / 2),
                                $"cosine to {minimumFactor} in {totalSteps}");
        }

        /// <summary>
        /// Cosine annealing that starts again every <paramref name="cycleSteps"/> updates (SGDR), every cycle
        /// <paramref name="cycleMultiplier"/> times longer than the one before
        /// </summary>
        public static LearningRateSchedule CosineWithRestarts(int cycleSteps, float minimumFactor = 0, int cycleMultiplier = 1)
        {
            if (cycleSteps < 1) throw new ArgumentOutOfRangeException(nameof(cycleSteps), cycleSteps, "Must be greater than 0");
            if (cycleMultiplier < 1) throw new ArgumentOutOfRangeException(nameof(cycleMultiplier), cycleMultiplier, "Must be greater than 0");
            CheckFactor(minimumFactor, nameof(minimumFactor));
            return new Function(step =>
            {
                long length = cycleSteps, position = step;
                while (position >= length)
                {
                    position -= length;
                    length *= cycleMultiplier;
                }

                return minimumFactor + ((1 - minimumFactor) * (1 + Math.Cos(Math.PI * position / length)) / 2);
            }, $"cosine with restarts every {cycleSteps}");
        }

        /// <summary>
        /// Cyclical learning rate: a triangle between <paramref name="minimumFactor"/> and 1 with
        /// <paramref name="halfCycle"/> updates up and as many down, starting at the minimum
        /// </summary>
        public static LearningRateSchedule Triangular(int halfCycle, float minimumFactor)
        {
            if (halfCycle < 1) throw new ArgumentOutOfRangeException(nameof(halfCycle), halfCycle, "Must be greater than 0");
            CheckFactor(minimumFactor, nameof(minimumFactor));
            return new Function(step =>
            {
                int position = step % (2 * halfCycle);
                double rise = position <= halfCycle ? (double)position / halfCycle : 2 - ((double)position / halfCycle);
                return minimumFactor + ((1 - minimumFactor) * rise);
            }, $"triangular {halfCycle}");
        }

        /// <summary>
        /// The schedule of "Attention Is All You Need": a linear warmup over <paramref name="warmupSteps"/> updates, then
        /// decay with the inverse square root of the update number; the factor is 1 at the end of the warmup
        /// </summary>
        public static LearningRateSchedule InverseSquareRoot(int warmupSteps)
        {
            if (warmupSteps < 1) throw new ArgumentOutOfRangeException(nameof(warmupSteps), warmupSteps, "Must be greater than 0");
            return new Function(step => Math.Min((step + 1.0) / warmupSteps, Math.Sqrt(warmupSteps / (step + 1.0))), $"inverse square root after {warmupSteps}");
        }

        /// <summary>
        /// A linear warmup from <paramref name="startFactor"/> over <paramref name="warmupSteps"/> updates to where this
        /// schedule starts, which then runs from its own first update
        /// </summary>
        public LearningRateSchedule WithWarmup(int warmupSteps, float startFactor = 0)
        {
            if (warmupSteps < 1) throw new ArgumentOutOfRangeException(nameof(warmupSteps), warmupSteps, "Must be greater than 0");
            CheckFactor(startFactor, nameof(startFactor));
            LearningRateSchedule inner = this;
            return new Function(step => step < warmupSteps
                                    ? (startFactor + ((1 - startFactor) * (step + 1.0) / warmupSteps)) * inner.Factor(0)
                                    : inner.Factor(step - warmupSteps),
                                $"{warmupSteps} warmup, then {inner}");
        }

        private static void CheckFactor(float value, string name)
        {
            if (!(value >= 0) || float.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, "Must be a non-negative number");
        }

        private sealed class Function : LearningRateSchedule
        {
            private readonly Func<int, double> factor;
            private readonly string description;

            public Function(Func<int, double> factor, string description)
            {
                this.factor = factor;
                this.description = description;
            }

            public override double Factor(int step)
            {
                if (step < 0) throw new ArgumentOutOfRangeException(nameof(step), step, "Must not be negative");
                return factor(step);
            }

            public override string ToString() => description;
        }
    }
}
