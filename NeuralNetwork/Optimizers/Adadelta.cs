using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Adadelta (Zeiler, 2012) in the form of <c>torch.optim.Adadelta</c> with its defaults: the step is the gradient
    /// times the root of the moving average of the squared steps over that of the squared gradients, so it has the units
    /// of the values. PyTorch multiplies it by the learning rate (1 in the paper)
    /// </summary>
    internal sealed class Adadelta : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        /// <summary>
        /// Decay of both moving averages
        /// </summary>
        public const float Rho = 0.9f;

        /// <summary>
        /// Added under both roots; it also sets the size of the first steps
        /// </summary>
        public const float Epsilon = 1e-6f;

        private Quad squares, deltas;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            squares = (Rho * squares) + ((1 - Rho) * gradient * gradient);
            Quad delta = (Quad)Sqrt(deltas + Epsilon) / (Quad)Sqrt(squares + Epsilon) * gradient;
            deltas = (Rho * deltas) + ((1 - Rho) * delta * delta);
            return LookAhead(previous, weight - (LearningRate * delta));
        }

        /*
         * v = rho * v + (1 - rho) * g^2
         * delta = sqrt(u + epsilon) / sqrt(v + epsilon) * g
         * u = rho * u + (1 - rho) * delta^2
         * w = w - step_size * delta
         */

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Values = new[] { (float)squares, (float)deltas } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 2, false);
            squares = values[0];
            deltas = values[1];
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
