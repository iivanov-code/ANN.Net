using System;
using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A compact network that also propagates when only some inputs have a value, as <see cref="IPartialInputNetwork"/>
    /// does: a missing input is silent, its value is exactly 0 without normalization or activation, so its weights add
    /// nothing; with <c>defaults</c> a missing input takes its default value instead. Compact graph networks (from
    /// <c>NetworkCompactor.Compact</c> of feed-forward, matrix and graph networks, and from <c>CompactGraph</c>)
    /// support it, and give the same outputs as the network they were made from
    /// </summary>
    public interface ICompactPartialInputNetwork : ICompactNetwork
    {
        /// <summary>
        /// Outputs for one value per input, null for a missing one
        /// </summary>
        /// <param name="defaults">Value of every input, used for the missing ones; null leaves them silent</param>
        Quad[] PropagatePartial(Quad?[] values, IReadOnlyList<Quad> defaults = null);

        /// <summary>
        /// Outputs for the inputs given by index; the others are missing
        /// </summary>
        /// <param name="defaults">Value of every input, used for the missing ones; null leaves them silent</param>
        Quad[] PropagatePartial(IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null);

        /// <summary>
        /// Outputs without allocating: one value per input, and whether it is present; the value of a missing input
        /// is ignored and the input stays silent
        /// </summary>
        void PropagatePartial(ReadOnlySpan<float> inputs, ReadOnlySpan<bool> present, Span<float> outputs);

        /// <summary>
        /// Several samples on several threads, as <see cref="ICompactNetwork.PropagateBatch"/>, every one with the
        /// inputs it has
        /// </summary>
        float[][] PropagatePartialBatch(IReadOnlyList<float[]> inputs, IReadOnlyList<bool[]> present);
    }
}
