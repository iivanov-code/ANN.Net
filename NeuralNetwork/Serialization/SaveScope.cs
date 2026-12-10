using System;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// The options of the save in progress on this thread, for the writers of every kind of network
    /// </summary>
    internal static class SaveScope
    {
        [ThreadStatic]
        private static bool optimizerState;

        public static bool OptimizerState => optimizerState;

        public static IDisposable Begin(SaveOptions options)
        {
            bool previous = optimizerState;
            optimizerState = options?.OptimizerState ?? false;
            return new Restorer(previous);
        }

        /// <summary>
        /// The state to write for <paramref name="optimizer"/>: null unless the save includes optimizer state
        /// </summary>
        public static OptimizerState StateOf(object optimizer) => optimizerState ? (optimizer as IStatefulOptimizer)?.SaveState() : null;

        /// <summary>
        /// Restores a saved state, if any
        /// </summary>
        public static void Restore(object optimizer, OptimizerState state)
        {
            if (state == null) return;
            if (optimizer is not IStatefulOptimizer stateful) throw new System.IO.InvalidDataException("The file holds state for an optimizer that keeps none");

            stateful.RestoreState(state);
        }

        private sealed class Restorer : IDisposable
        {
            private readonly bool previous;

            public Restorer(bool previous) => this.previous = previous;

            public void Dispose() => optimizerState = previous;
        }
    }
}
