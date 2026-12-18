using System.Collections.Generic;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Encoder-decoder transformer (sequence to sequence): the encoder reads the source sequence, and every block of the
    /// decoder attends to its own earlier positions (masked self-attention) and to the encoded source (cross-attention).
    /// It produces one output vector for every decoder input vector; in training the decoder inputs are the targets
    /// shifted right by one position (teacher forcing)
    /// </summary>
    public interface IEncoderDecoderNetwork : ILoraNetwork, IAdapterNetwork
    {
        /// <summary>
        /// Encodes <paramref name="source"/> and decodes <paramref name="decoderInputs"/>; returns one output vector for
        /// every decoder input
        /// </summary>
        Quad[][] Propagate(Quad[][] source, Quad[][] decoderInputs);

        /// <summary>
        /// Backpropagates the error against the targets of the last propagation through the decoder and the encoder and
        /// updates the weights. Returns the total error
        /// </summary>
        Quad Backpropagate(Quad[][] targets);

        /// <summary>
        /// One step of mini-batch gradient descent on several threads; see <see cref="ISequenceNetwork.TrainBatch"/>
        /// </summary>
        Quad TrainBatch(IReadOnlyList<Quad[][]> sources,
                        IReadOnlyList<Quad[][]> decoderInputs,
                        IReadOnlyList<Quad[][]> targets,
                        Settings.BatchOptions options = null);

        /// <summary>
        /// Encodes <paramref name="source"/> once and starts decoding with a key-value cache: every
        /// <see cref="IDecodingSession.Next"/> takes the next decoder input and returns its output vector
        /// </summary>
        IDecodingSession BeginDecoding(Quad[][] source);

        Quad[][] Values { get; }

        Quad[][] Errors { get; }

        ICollection<LearningRateOptimizer> Optimizers { get; }

        int SourceDimension { get; }

        int DecoderInputDimension { get; }

        int OutputDimension { get; }

        int MaxSourceLength { get; }

        int MaxTargetLength { get; }

        bool OutputApplySoftMax { get; }
    }
}
