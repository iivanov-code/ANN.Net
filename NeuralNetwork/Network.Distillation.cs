using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;

namespace ANN.Net
{
    /// <summary>
    /// The logits of a neuron-graph network: the values of its output neurons, before the soft-max
    /// </summary>
    internal sealed partial class Network : IDistillationStudent<Quad[], Quad[]>
    {
        StudentOutput IDistillationStudent<Quad[], Quad[]>.OutputKind => Kind(applySoftMax, SoftMaxType, shouldNormalize);

        int IDistillationStudent<Quad[], Quad[]>.LogitCount => OutputSize;

        bool IDistillationStudent<Quad[], Quad[]>.CanTrainBatches => false;

        Quad[] IDistillationStudent<Quad[], Quad[]>.PropagateLogits(Quad[] sample)
        {
            Propagate(sample);
            return OutputNeurons.Select(x => x.Value).ToArray();
        }

        void IDistillationStudent<Quad[], Quad[]>.BackpropagateLogits(Quad[] gradients)
        {
            Utils.GradientUtils.CheckLength(gradients, OutputNeurons.Count, nameof(gradients));
            BackpropagateSums(gradients);
        }

        Quad IDistillationStudent<Quad[], Quad[]>.TrainLogits(IReadOnlyList<Quad[]> samples, LogitLoss<Quad[]> loss, BatchOptions options) =>
            throw new NotSupportedException($"A {GetType().Name} trains sample by sample; use a batch size of 1");

        /// <summary>
        /// What a network with these output settings does to the values of its last layer
        /// </summary>
        internal static StudentOutput Kind(bool softMax, SoftMaxType type, bool normalized)
        {
            if (!softMax) return normalized ? StudentOutput.NormalizedLinear : StudentOutput.Linear;
            return type == SoftMaxType.Exponential ? StudentOutput.SoftMax : StudentOutput.DivideBySum;
        }
    }
}
