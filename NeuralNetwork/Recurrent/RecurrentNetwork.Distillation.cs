using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.Optimizers;

namespace ANN.Net.Recurrent
{
    /// <summary>
    /// The logits of a recurrent network: W h(t) + b of every step, before the soft-max
    /// </summary>
    internal sealed partial class RecurrentNetwork : IDistillationStudent<Quad[][], Quad[][]>
    {
        StudentOutput IDistillationStudent<Quad[][], Quad[][]>.OutputKind => settings.OutputApplySoftMax ? StudentOutput.SoftMax : StudentOutput.Linear;

        int IDistillationStudent<Quad[][], Quad[][]>.LogitCount => settings.OutputDimension;

        bool IDistillationStudent<Quad[][], Quad[][]>.CanTrainBatches => true;

        Quad[][] IDistillationStudent<Quad[][], Quad[][]>.PropagateLogits(Quad[][] sample)
        {
            Propagate(sample);
            var logits = new Quad[steps][];
            for (int t = 0; t < steps; t++) logits[t] = Logits(topHidden.AsSpan(t * Width, Width));
            return logits;
        }

        void IDistillationStudent<Quad[][], Quad[][]>.BackpropagateLogits(Quad[][] gradients)
        {
            ArgumentNullException.ThrowIfNull(gradients);
            if (Values == null) throw new InvalidOperationException("Propagate must be called first");
            if (gradients.Length != steps) throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(gradients));

            var errors = new Quad[steps][];
            for (int t = 0; t < steps; t++)
            {
                Utils.GradientUtils.CheckLength(gradients[t], settings.OutputDimension, nameof(gradients));
                errors[t] = (Quad[])gradients[t].Clone();
            }

            Errors = errors;
            Train(errors);
        }

        Quad IDistillationStudent<Quad[][], Quad[][]>.TrainLogits(IReadOnlyList<Quad[][]> samples, LogitLoss<Quad[][]> loss, BatchOptions options)
        {
            trainer ??= new BatchTrainer<RecurrentNetwork>(context => new RecurrentNetwork(this, context));
            return StudentBatches.Train<RecurrentNetwork, Quad[][], Quad[][]>(trainer, samples, loss, options);
        }
    }
}
