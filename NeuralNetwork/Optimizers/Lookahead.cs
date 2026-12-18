using System;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// The Lookahead state of an optimizer of one value in its checkpoints. The optimizers take their Lookahead steps
    /// through <see cref="Abstractions.Optimizers.LearningRateOptimizer"/>; <see cref="ArrayOptimizer"/> does the same for
    /// every value of its array with the same expressions
    /// </summary>
    internal static class Lookahead
    {
        /// <summary>
        /// <paramref name="state"/> with the Lookahead state added when a cycle is under way; a state without values when
        /// the optimizer keeps nothing else, and null when neither keeps anything. At the start of a cycle the slow value
        /// is the value itself, so there is nothing to keep
        /// </summary>
        public static OptimizerState AddTo(OptimizerState state, int position, Quad slow)
        {
            if (position == 0) return state;

            state ??= new OptimizerState { Values = Array.Empty<float>() };
            state.LookaheadPosition = position;
            state.Slow = new[] { (float)slow };
            return state;
        }

        /// <summary>
        /// The position in the Lookahead cycle and the slow value of a restored state of one value
        /// </summary>
        public static (int Position, Quad Slow) Restored(OptimizerState state)
        {
            int position = OptimizerState.CheckedLookahead(state, 1);
            return (position, position == 0 ? 0 : state.Slow[0]);
        }
    }
}
