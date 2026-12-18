using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    internal class Momentum : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        private LookaheadValue lookahead;

        private Quad beta1 = 0.9f;
        private Quad v = 0;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            v = beta1 * v + LearningRate * gradient;
            return lookahead.Step(this, previous, weight - v);
        }

        public OptimizerState SaveState() => lookahead.AddTo(new OptimizerState { Values = new[] { (float)v } });

        public void RestoreState(OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, 1, false);
            v = values[0];
            lookahead.Restore(state);
        }
    }
}
