using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// LAMB (You et al., 2020, "Large Batch Optimization for Deep Learning") for one value. LAMB scales the Adam step
    /// plus weight decay × value by the trust ratio ‖values‖ / ‖step‖ of a layer. For a layer of a single value that
    /// ratio would turn every step into ± learning rate × |value|, which can never change the sign of the value, so here
    /// the "layer" takes the trust ratio 1, as LAMB implementations do for the tensors they exclude from layer
    /// adaptation: the step is Adam's with the weight decay added to it. <see cref="ArrayOptimizer"/> applies the real
    /// trust ratio to every tensor of more than one value
    /// </summary>
    internal sealed class Lamb : Optimizer, IOptimizer, IStatefulOptimizer
    {
        /// <summary>
        /// Keeps the step from dividing by zero; the value of the paper
        /// </summary>
        public new const float Epsilon = 1e-6f;

        private readonly BiasCorrection correction1, correction2;

        public Lamb()
            : base(0.9f, 0.999f)
        {
            correction1 = BiasCorrection.For(this.beta1);
            correction2 = BiasCorrection.For(this.beta2);
        }

        public Quad Calculate(Quad gradient, Quad weight)
        {
            m = (beta1 * m) + ((1 - beta1) * gradient);
            v = (beta2 * v) + ((1 - beta2) * gradient * gradient);
            Quad mHat = m / correction1.Of(t);
            Quad vHat = v / correction2.Of(t);
            t++;
            Quad step = Direction(mHat, vHat, weight, WeightDecay);
            return LookAhead(weight, weight - (LearningRate * step));
        }

        /// <summary>
        /// The step before the trust ratio: m̂ / (√v̂ + ε) + weight decay × value
        /// </summary>
        internal static Quad Direction(Quad mHat, Quad vHat, Quad weight, float weightDecay) =>
            (mHat / ((Quad)Sqrt(vHat) + Epsilon)) + (weightDecay * weight);

        /*
         * m = beta_1 * m + (1 - beta_1) * g
         * v = beta_2 * v + (1 - beta_2) * g^2
         * r = m_hat / (sqrt(v_hat) + epsilon) + weight_decay * w
         * w = w - step_size * trust_ratio * r, trust_ratio = ||w|| / ||r|| over the layer (1 for one value)
         */

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Step = t, Values = new[] { (float)m, (float)v } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 2, true);
            m = values[0];
            v = values[1];
            t = state.Step.Value;
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
