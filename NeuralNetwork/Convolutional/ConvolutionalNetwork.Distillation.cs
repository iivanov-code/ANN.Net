using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// The logits of a convolutional network: the values of its last layer, before the soft-max
    /// </summary>
    internal sealed partial class ConvolutionalNetwork : IDistillationStudent<Quad[], Quad[]>
    {
        /// <summary>
        /// The values of the last layer in the last propagation
        /// </summary>
        [NonSerialized]
        private Quad[] logits;

        StudentOutput IDistillationStudent<Quad[], Quad[]>.OutputKind => OutputApplySoftMax ? StudentOutput.SoftMax : StudentOutput.Linear;

        int IDistillationStudent<Quad[], Quad[]>.LogitCount => OutputDimension;

        bool IDistillationStudent<Quad[], Quad[]>.CanTrainBatches => true;

        Quad[] IDistillationStudent<Quad[], Quad[]>.PropagateLogits(Quad[] sample)
        {
            Propagate(sample);
            return (Quad[])logits.Clone();
        }

        void IDistillationStudent<Quad[], Quad[]>.BackpropagateLogits(Quad[] gradients)
        {
            Utils.GradientUtils.CheckLength(gradients, OutputDimension, nameof(gradients));
            if (Values == null) throw new InvalidOperationException("Propagate must be called first");

            gradients.CopyTo(Errors, 0);
            BackpropagateLayers((Quad[])gradients.Clone());
        }

        Quad IDistillationStudent<Quad[], Quad[]>.TrainLogits(IReadOnlyList<Quad[]> samples, LogitLoss<Quad[]> loss, BatchOptions options)
        {
            trainer ??= new BatchTrainer<ConvolutionalNetwork>(context => new ConvolutionalNetwork(this, context));
            return StudentBatches.Train<ConvolutionalNetwork, Quad[], Quad[]>(trainer, samples, loss, options);
        }
    }
}
