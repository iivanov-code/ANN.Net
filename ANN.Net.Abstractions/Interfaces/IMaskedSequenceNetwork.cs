using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A sequence network whose attention can be limited per sequence, for example to a prefix language model or to
    /// padding of different lengths
    /// </summary>
    public interface IMaskedSequenceNetwork : ISequenceNetwork, ILoraNetwork, IAdapterNetwork
    {
        /// <summary>
        /// Propagates with <paramref name="mask"/> in place of the causal mask of the settings; Backpropagate uses it
        /// as well. Null uses the settings
        /// </summary>
        Quad[][] Propagate(Quad[][] sequence, AttentionMask mask);

        /// <summary>
        /// <see cref="ISequenceNetwork.TrainBatch"/> with one mask per sequence (null entries use the settings)
        /// </summary>
        Quad TrainBatch(IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets, IReadOnlyList<AttentionMask> masks, BatchOptions options = null);

        /// <summary>
        /// Starts decoding after a prompt that is propagated at once with <paramref name="promptMask"/> (for example
        /// <see cref="AttentionMask.Prefix"/> of its length); the session then goes on one position at a time causally.
        /// <paramref name="promptOutputs"/> are the outputs of the prompt's positions
        /// </summary>
        IDecodingSession BeginDecoding(Quad[][] prompt, AttentionMask promptMask, out Quad[][] promptOutputs);
    }
}
