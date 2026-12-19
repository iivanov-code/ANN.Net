using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Applies a <see cref="LearningRateSchedule"/> to optimizers: it keeps their learning rates at creation as the
    /// starting ones and sets every learning rate to its starting one times the factor of the current update
    /// </summary>
    public sealed class LearningRateScheduler
    {
        private readonly LearningRateOptimizer[] optimizers;
        private readonly float[] baseRates;
        private readonly LearningRateSchedule schedule;

        public LearningRateScheduler(IEnumerable<LearningRateOptimizer> optimizers, LearningRateSchedule schedule)
        {
            ArgumentNullException.ThrowIfNull(optimizers);
            this.schedule = schedule ?? throw new ArgumentNullException(nameof(schedule));
            this.optimizers = optimizers.ToArray();
            baseRates = this.optimizers.Select(x => (float)x.LearningRate).ToArray();
            Apply();
        }

        /// <summary>
        /// Updates done so far; the learning rates are those of update <see cref="Step"/>
        /// </summary>
        public int Step { get; private set; }

        public double Factor => schedule.Factor(Step);

        /// <summary>
        /// Moves on to the next update
        /// </summary>
        public void Advance()
        {
            Step++;
            Apply();
        }

        /// <summary>
        /// The starting learning rates, in the order of the optimizers
        /// </summary>
        internal IReadOnlyList<float> BaseRates => baseRates;

        /// <summary>
        /// Continues a resumed training at update <paramref name="step"/>
        /// </summary>
        internal void Resume(int step)
        {
            if (step < 0) throw new System.IO.InvalidDataException($"Invalid learning rate schedule step {step}");

            Step = step;
            Apply();
        }

        /// <summary>
        /// Puts back the learning rates the optimizers had when the scheduler was made
        /// </summary>
        public void Restore()
        {
            for (int i = 0; i < optimizers.Length; i++) optimizers[i].LearningRate = baseRates[i];
        }

        private void Apply()
        {
            double factor = schedule.Factor(Step);
            if (!(factor >= 0) || double.IsInfinity(factor)) throw new InvalidOperationException($"The schedule gave the factor {factor} for update {Step}");
            for (int i = 0; i < optimizers.Length; i++) optimizers[i].LearningRate = (float)(baseRates[i] * factor);
        }
    }
}
