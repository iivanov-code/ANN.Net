using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Adagrad (Duchi, Hazan and Singer, 2011) in the form of <c>torch.optim.Adagrad</c> with its defaults: the step is
    /// divided by the root of the sum of all squared gradients so far, so values with large gradients slow down
    /// </summary>
    internal sealed class Adagrad : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        /// <summary>
        /// Keeps the first steps from dividing by zero; the default of PyTorch
        /// </summary>
        public const float Epsilon = 1e-10f;

        private Quad sum;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            sum += gradient * gradient;
            return LookAhead(previous, weight - (LearningRate * gradient / ((Quad)Sqrt(sum) + Epsilon)));
        }

        /*
         * sum = sum + g^2
         * w = w - step_size * g / (sqrt(sum) + epsilon)
         */

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Values = new[] { (float)sum } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 1, false);
            sum = values[0];
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
