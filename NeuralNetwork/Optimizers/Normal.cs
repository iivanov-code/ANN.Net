using System;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    [Serializable]
    internal class Normal : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            Quad delta = gradient * LearningRate;
            weight -= delta;
            return LookAhead(previous, weight);
        }

        /// <summary>
        /// Plain gradient descent remembers nothing; with Lookahead under way, its slow value
        /// </summary>
        public OptimizerState SaveState() => Lookahead.AddTo(null, LookaheadPosition, LookaheadSlowValue);

        public void RestoreState(OptimizerState state)
        {
            OptimizerState.Checked(state, 0, false);
            (LookaheadPosition, LookaheadSlowValue) = Lookahead.Restored(state);
        }
    }

    /// <summary>
    /// Plain gradient descent shared by every synapse of a layer, which leaves no room for the slow values of Lookahead
    /// </summary>
    [Serializable]
    internal sealed class SharedNormal : Normal
    {
        protected override bool CanLookAhead => false;
    }
}
