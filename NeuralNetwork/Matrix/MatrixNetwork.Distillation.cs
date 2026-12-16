using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.Optimizers;

namespace ANN.Net.Matrix
{
    /// <summary>
    /// The logits of a matrix network: the values of its last layer, before the soft-max
    /// </summary>
    internal sealed partial class MatrixNetwork : IDistillationStudent<Quad[], Quad[]>
    {
        StudentOutput IDistillationStudent<Quad[], Quad[]>.OutputKind => Network.Kind(OutputApplySoftMax, SoftMaxType, ShouldNormalize);

        int IDistillationStudent<Quad[], Quad[]>.LogitCount => OutputSize;

        bool IDistillationStudent<Quad[], Quad[]>.CanTrainBatches => true;

        Quad[] IDistillationStudent<Quad[], Quad[]>.PropagateLogits(Quad[] sample)
        {
            Propagate(sample);
            return (Quad[])Layers[^1].Values.Clone();
        }

        void IDistillationStudent<Quad[], Quad[]>.BackpropagateLogits(Quad[] gradients)
        {
            Utils.GradientUtils.CheckLength(gradients, OutputSize, nameof(gradients));
            if (inputValues == null) throw new InvalidOperationException("Propagate must be called first");

            Errors = (Quad[])gradients.Clone();
            BackpropagateLayers(Errors);
        }

        Quad IDistillationStudent<Quad[], Quad[]>.TrainLogits(IReadOnlyList<Quad[]> samples, LogitLoss<Quad[]> loss, BatchOptions options)
        {
            trainer ??= new BatchTrainer<MatrixNetwork>(Replicate);
            return StudentBatches.Train<MatrixNetwork, Quad[], Quad[]>(trainer, samples, loss, options);
        }
    }
}
