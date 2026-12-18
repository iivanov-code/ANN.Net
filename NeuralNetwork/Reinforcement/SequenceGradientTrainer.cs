using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Loss of the outputs of several sequences together; fills the gradient with respect to every output of every
    /// sequence (through the soft-max of a soft-max network, as <c>IVectorNetwork.BackpropagateGradient</c>)
    /// </summary>
    internal delegate Quad SequenceBatchLoss(IReadOnlyList<Quad[][]> outputs, Quad[][][] gradients);

    /// <summary>
    /// Sequence network that can take one step on a loss of the outputs of several sequences together, with the
    /// gradients of all sequences computed with the weights before the step and added up
    /// </summary>
    internal interface ISequenceGradientTrainer
    {
        Quad TrainOutputs(IReadOnlyList<Quad[][]> sequences, SequenceBatchLoss loss, BatchOptions options);
    }

    /// <summary>
    /// Sequences of vectors as the single vectors that <c>BatchTrainer.TrainOutputs</c> passes around
    /// </summary>
    internal static class SequenceVectors
    {
        public static Quad[] Flatten(Quad[][] sequence)
        {
            int size = 0;
            foreach (Quad[] vector in sequence) size += vector.Length;
            var flat = new Quad[size];
            int offset = 0;
            foreach (Quad[] vector in sequence)
            {
                Array.Copy(vector, 0, flat, offset, vector.Length);
                offset += vector.Length;
            }

            return flat;
        }

        public static Quad[][] Split(Quad[] flat, int dimension)
        {
            var sequence = new Quad[flat.Length / dimension][];
            for (int t = 0; t < sequence.Length; t++)
            {
                sequence[t] = new Quad[dimension];
                Array.Copy(flat, t * dimension, sequence[t], 0, dimension);
            }

            return sequence;
        }

        /// <summary>
        /// The batch loss on flattened outputs and gradients
        /// </summary>
        public static Abstractions.Interfaces.BatchLoss Flat(SequenceBatchLoss loss, int dimension) => (outputs, gradients) =>
        {
            var sequences = new Quad[outputs.Count][][];
            for (int i = 0; i < sequences.Length; i++) sequences[i] = Split(outputs[i], dimension);

            var sequenceGradients = new Quad[sequences.Length][][];
            Quad value = loss(sequences, sequenceGradients);
            for (int i = 0; i < sequences.Length; i++)
            {
                if (sequenceGradients[i] == null) throw new InvalidOperationException($"The loss gave no gradient for sequence {i}");
                gradients[i] = Flatten(sequenceGradients[i]);
            }

            return value;
        };
    }
}
