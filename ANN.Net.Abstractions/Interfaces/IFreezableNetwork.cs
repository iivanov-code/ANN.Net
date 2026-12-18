using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// One trainable array of a network (a weight matrix, a bias vector, the scales of a normalization), as
    /// <see cref="IFreezableNetwork.Tensors"/> lists it
    /// </summary>
    public interface INetworkTensor
    {
        /// <summary>
        /// Dot-separated path of the tensor in the network, such as "layers.2.0" (the first tensor of layer 2),
        /// "blocks.0.attention.query.weights" or "head.biases"; stable for networks built from the same settings, and
        /// what the freezing methods of <see cref="FreezingExtensions"/> match
        /// </summary>
        string Name { get; }

        /// <summary>
        /// Number of values
        /// </summary>
        int Length { get; }

        /// <summary>
        /// False for a frozen tensor: it is not updated, its optimizer keeps its state, it gets no weight decay and its
        /// gradient does not count for gradient clipping, while gradients still flow through it to earlier layers
        /// </summary>
        bool Trainable { get; set; }

        /// <summary>
        /// The layer or block the tensor belongs to (the number after "layers" or "blocks" in <see cref="Name"/>), or
        /// null for tensors outside the numbered layers, such as embeddings and output heads of transformers
        /// </summary>
        int? Layer { get; }
    }

    /// <summary>
    /// A network whose trainable tensors can be frozen one by one, for example to fine-tune only the head of a
    /// pretrained network. See <see cref="FreezingExtensions"/> for freezing by name and by layer
    /// </summary>
    public interface IFreezableNetwork
    {
        /// <summary>
        /// Every trainable tensor in the order the network saves them (from the input to the output)
        /// </summary>
        IReadOnlyList<INetworkTensor> Tensors { get; }
    }
}
