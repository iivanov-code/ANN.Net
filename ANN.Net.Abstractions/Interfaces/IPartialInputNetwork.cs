using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A network that also propagates when only some inputs have a value. A missing input is silent: its neuron gives
    /// exactly 0, without normalization or activation, so its connections deliver nothing and every other neuron
    /// computes as if that input did not exist. With <c>defaults</c> a missing input takes its default value instead,
    /// which is then normalized and activated like any value. Backpropagation after a partial propagation trains as
    /// usual; the input gradient of a silent input is 0. Feed-forward networks of <c>NetworkFactory.BuildFFN</c>, matrix
    /// networks and graph networks support it
    /// </summary>
    public interface IPartialInputNetwork : INetwork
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
    }
}
