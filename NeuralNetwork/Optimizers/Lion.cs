using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Lion (Chen et al., 2023, "Symbolic Discovery of Optimization Algorithms"): the step is the learning rate times
    /// the sign of an interpolation of the momentum and the gradient, so every value moves by the same amount; the
    /// momentum is then a moving average of the gradients with a slower decay. The weight decay is decoupled, as in the
    /// paper
    /// </summary>
    internal sealed class Lion : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        /// <summary>
        /// Interpolation of the momentum and the gradient whose sign is the step
        /// </summary>
        public const float Beta1 = 0.9f;

        /// <summary>
        /// Decay of the momentum
        /// </summary>
        public const float Beta2 = 0.99f;

        private Quad m;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            Quad direction = Sign((Beta1 * m) + ((1 - Beta1) * gradient));
            m = (Beta2 * m) + ((1 - Beta2) * gradient);
            return LookAhead(previous, weight - (LearningRate * direction));
        }

        /*
         * c = beta_1 * m + (1 - beta_1) * g
         * w = w - step_size * sign(c)
         * m = beta_2 * m + (1 - beta_2) * g
         */

        /// <summary>
        /// -1, 0 or 1; NaN stays NaN
        /// </summary>
        internal static Quad Sign(Quad value) => value > 0 ? 1 : value < 0 ? -1 : value * 0;

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Values = new[] { (float)m } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 1, false);
            m = values[0];
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
