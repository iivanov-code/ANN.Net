using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// AMSGrad (Reddi, Kale and Kumar, 2018): Adam that divides by the largest squared average seen so far, so the
    /// step size never grows again. Bias-corrected like Adam, as in PyTorch's <c>Adam(amsgrad=True)</c>; the paper
    /// leaves the correction out of its pseudo-code, which makes the first steps several times the learning rate
    /// </summary>
    internal sealed class AmsGrad : Optimizer, IOptimizer, IStatefulOptimizer
    {
        private Quad vHat = 0;

        private readonly BiasCorrection correction1, correction2;

        public AmsGrad(float beta1 = 0.9F, float beta2 = 0.999F)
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
            vHat = Max(v, vHat);
            Quad mCorrected = m / correction1.Of(t);
            Quad vCorrected = vHat / correction2.Of(t);
            t++;
            return LookAhead(previous, weight - (LearningRate * mCorrected / ((Quad)Sqrt(vCorrected) + Epsilon)));
        }

        /* m = beta_1 * m + (1 - beta_1) * g
         * v = beta_2 * v + (1 - beta_2) * g^2
         * v_hat = max(v, v_hat)
         * w = w - step_size * (m / (1 - beta_1^t)) / (sqrt(v_hat / (1 - beta_2^t)) + epsilon)
         */

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Step = t, Values = new[] { (float)m, (float)v, (float)vHat } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 3, true);
            m = values[0];
            v = values[1];
            vHat = values[2];
            t = state.Step.Value;
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
