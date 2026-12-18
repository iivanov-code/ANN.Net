using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Adam (Kingma and Ba, 2015): bias-corrected moving averages of the gradient and of its square
    /// </summary>
    internal class Adam : Optimizer, IOptimizer, IStatefulOptimizer
    {
        private readonly BiasCorrection correction1, correction2;

        public Adam(float beta1 = 0.9F, float beta2 = 0.999F)
             : base(beta1, beta2)
        {
            correction1 = BiasCorrection.For(this.beta1);
            correction2 = BiasCorrection.For(this.beta2);
        }

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            m = (beta1 * m) + ((1 - beta1) * gradient);
            v = (beta2 * v) + ((1 - beta2) * gradient * gradient);
            Quad mHat = m / correction1.Of(t);
            Quad vHat = v / correction2.Of(t);
            t++;
            return LookAhead(previous, weight - (LearningRate * mHat / ((Quad)Sqrt(vHat) + Epsilon)));
        }

        /*
         * m = beta_1 * m + (1 - beta_1) * g
         * v = beta_2 * v + (1 - beta_2) * g^2
         * m_hat = m / (1 - beta_1^t)
         * v_hat = v / (1 - beta_2^t)
         * w = w - step_size * m_hat / (sqrt(v_hat) + epsilon)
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
