using System.IO;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// What an optimizer remembers between steps, as saved with a network: its moving averages and, for the optimizers
    /// with a bias correction, the number of the next step
    /// </summary>
    internal sealed class OptimizerState
    {
        /// <summary>
        /// Number of the next step (1 before the first one) of Adam, AdamW, AdaMax, Nadam, AMSGrad and LAMB; null otherwise
        /// </summary>
        public uint? Step { get; set; }

        /// <summary>
        /// The moving averages: for one value in the order m, v, v̂ of those the optimizer keeps; for an array of values
        /// all m, then all v, then all v̂
        /// </summary>
        public float[] Values { get; set; }

        /// <summary>
        /// In quantization-aware training, the format the values are rounded to; otherwise None
        /// </summary>
        public Abstractions.Enums.QuantizationFormat Quantization { get; set; }

        /// <summary>
        /// In quantization-aware training, the full-precision master copies the steps change; null otherwise
        /// </summary>
        public float[] Master { get; set; }

        /// <summary>
        /// With Lookahead, the steps taken in the current cycle (1 to LookaheadSteps - 1); null at the start of a cycle
        /// and without Lookahead
        /// </summary>
        public int? LookaheadPosition { get; set; }

        /// <summary>
        /// With <see cref="LookaheadPosition"/>, the slow values of Lookahead: one for an optimizer of one value, one per
        /// value for an array
        /// </summary>
        public float[] Slow { get; set; }

        /// <summary>
        /// The Lookahead position of a restored state, 0 when it has none, checked against the number of slow values
        /// </summary>
        public static int CheckedLookahead(OptimizerState state, int count)
        {
            if (state == null) return 0;
            if (state.LookaheadPosition == null)
            {
                if (state.Slow != null) throw new InvalidDataException("Slow Lookahead values need a position");
                return 0;
            }

            if (state.LookaheadPosition < 1) throw new InvalidDataException($"Invalid Lookahead position {state.LookaheadPosition}");
            if ((state.Slow?.Length ?? 0) != count)
                throw new InvalidDataException($"Lookahead keeps {count} slow values but the file holds {state.Slow?.Length ?? 0}");

            return state.LookaheadPosition.Value;
        }

        /// <summary>
        /// The values of a restored state, checked against what the optimizer keeps
        /// </summary>
        public static float[] Checked(OptimizerState state, int count, bool hasStep)
        {
            if (state == null) throw new InvalidDataException("The optimizer state is missing");
            if ((state.Values?.Length ?? 0) != count)
                throw new InvalidDataException($"The optimizer keeps {count} state values but the file holds {state.Values?.Length ?? 0}");
            if (hasStep != state.Step.HasValue) throw new InvalidDataException(hasStep ? "The optimizer state needs a step" : "The optimizer keeps no step");
            if (state.Step == 0) throw new InvalidDataException("Steps count from 1");

            return state.Values ?? System.Array.Empty<float>();
        }
    }

    /// <summary>
    /// An optimizer whose state can be saved and restored, so training continues as if it had not stopped
    /// </summary>
    internal interface IStatefulOptimizer
    {
        /// <summary>
        /// A copy of the state, or null for an optimizer that keeps none
        /// </summary>
        OptimizerState SaveState();

        void RestoreState(OptimizerState state);
    }
}
