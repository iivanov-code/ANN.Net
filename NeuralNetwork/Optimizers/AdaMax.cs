using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// AdaMax (Kingma and Ba, 2015): Adam with the infinity norm of past gradients instead of their squared average
    /// </summary>
    internal class AdaMax : Optimizer, IOptimizer, IStatefulOptimizer
    {
        private readonly BiasCorrection correction1;

        public AdaMax(float beta1 = 0.9F, float beta2 = 0.999F)
             : base(beta1, beta2)
        {
            correction1 = BiasCorrection.For(this.beta1);
        }

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            m = (beta1 * m) + ((1 - beta1) * gradient);
            Quad mHat = m / correction1.Of(t);
            v = Max(beta2 * v, Abs(gradient));
            t++;
            return LookAhead(previous, weight - (LearningRate * mHat / (v + Epsilon)));
        }

        /*
         * m = beta_1 * m + (1 - beta_1) * g
         * m_hat = m / (1 - beta_1^t)
         * v = max(beta_2 * v, |g|)
         * w = w - step_size * m_hat / (v + epsilon)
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
