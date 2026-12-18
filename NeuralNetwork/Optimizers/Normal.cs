using System;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    [Serializable]
    internal class Normal : LearningRateOptimizer, IOptimizer, IStatefulOptimizer
    {
        private LookaheadValue lookahead;

        /// <summary>
        /// Whether the optimizer updates every synapse of a layer, which leaves no room for the slow values of Lookahead
        /// </summary>
        internal bool Shared { get; set; }

        protected override bool CanLookAhead => !Shared;

        public Quad Calculate(Quad gradient, Quad weight)
        {
            Quad previous = weight;
            weight = Decay(weight);
            Quad delta = gradient * LearningRate;
            weight -= delta;
            return lookahead.Step(this, previous, weight);
        }

        /// <summary>
        /// Plain gradient descent remembers nothing; with Lookahead under way, its slow value
        /// </summary>
        public OptimizerState SaveState() => lookahead.AddTo(null);

        public void RestoreState(OptimizerState state)
        {
            OptimizerState.Checked(state, 0, false);
            lookahead.Restore(state);
        }
    }
}
