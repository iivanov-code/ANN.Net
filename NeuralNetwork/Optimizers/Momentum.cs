using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    internal class Momentum : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        private Quad beta1 = 0.9f;
        private Quad v = 0;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            v = beta1 * v + LearningRate * gradient;
            return LookAhead(previous, weight - v);
        }

        public OptimizerState SaveState() => Lookahead.AddTo(new OptimizerState { Values = new[] { (float)v } }, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 1, false);
            v = values[0];
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }
}
