using System;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Lookahead (Zhang, Lucas, Hinton and Ba, 2019) of one value, for the optimizers that update a single value: the
    /// slow value is the value at the start of a cycle of <see cref="LearningRateOptimizer.LookaheadSteps"/> steps of the
    /// optimizer; at the end of the cycle it moves <see cref="LearningRateOptimizer.LookaheadAlpha"/> of the way to the
    /// value the optimizer reached, and the value becomes it. Since the value and the slow value are equal after every
    /// synchronization, the slow value is taken from the value at the first step of every cycle, so it needs no
    /// initialization and follows values set from outside between cycles. <see cref="ArrayOptimizer"/> does the same for
    /// every value of its array with the same expressions
    /// </summary>
    internal struct LookaheadValue
    {
        private Quad slow;
        private int position;

        /// <summary>
        /// The value after a step of the optimizer, with Lookahead: <paramref name="previous"/> is the value before the
        /// step (before the weight decay), <paramref name="updated"/> the value the optimizer computed
        /// </summary>
        public Quad Step(LearningRateOptimizer optimizer, Quad previous, Quad updated)
        {
            int steps = optimizer.LookaheadSteps;
            if (steps == 0)
            {
                position = 0;
                return updated;
            }

            if (position >= steps) position = 0;
            if (position == 0) slow = previous;
            if (++position < steps) return updated;

            position = 0;
            slow = Interpolate(slow, updated, optimizer.LookaheadAlpha);
            return slow;
        }

        /// <summary>
        /// The slow value after a synchronization: slow + α (fast - slow)
        /// </summary>
        public static Quad Interpolate(Quad slow, Quad fast, float alpha) => slow + (alpha * (fast - slow));

        /// <summary>
        /// <paramref name="state"/> with the Lookahead state added when a cycle is under way; a state without values when
        /// the optimizer keeps nothing else, and null when neither keeps anything
        /// </summary>
        public readonly OptimizerState AddTo(OptimizerState state)
        {
            if (position == 0) return state;

            state ??= new OptimizerState { Values = Array.Empty<float>() };
            state.LookaheadPosition = position;
            state.Slow = new[] { (float)slow };
            return state;
        }

        public void Restore(OptimizerState state)
        {
            position = OptimizerState.CheckedLookahead(state, 1);
            slow = position == 0 ? 0 : state.Slow[0];
        }
    }
}
