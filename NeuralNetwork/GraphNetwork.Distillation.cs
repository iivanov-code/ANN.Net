using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;

namespace ANN.Net
{
    /// <summary>
    /// A graph network trains as the neuron-graph network it wraps
    /// </summary>
    internal partial class GraphNetwork : IDistillationStudent<Quad[], Quad[]>
    {
        private IDistillationStudent<Quad[], Quad[]> Student => network;

        StudentOutput IDistillationStudent<Quad[], Quad[]>.OutputKind => Student.OutputKind;

        int IDistillationStudent<Quad[], Quad[]>.LogitCount => Student.LogitCount;

        bool IDistillationStudent<Quad[], Quad[]>.CanTrainBatches => Student.CanTrainBatches;

        Quad[] IDistillationStudent<Quad[], Quad[]>.PropagateLogits(Quad[] sample) => Student.PropagateLogits(sample);

        void IDistillationStudent<Quad[], Quad[]>.BackpropagateLogits(Quad[] gradients) => Student.BackpropagateLogits(gradients);

        Quad IDistillationStudent<Quad[], Quad[]>.TrainLogits(IReadOnlyList<Quad[]> samples, LogitLoss<Quad[]> loss, BatchOptions options) =>
            Student.TrainLogits(samples, loss, options);
    }
}
