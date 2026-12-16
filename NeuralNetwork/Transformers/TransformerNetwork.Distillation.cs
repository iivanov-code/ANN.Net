using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// The logits of a transformer: the output projection of every position, before the soft-max
    /// </summary>
    internal sealed partial class TransformerNetwork : IDistillationStudent<Quad[][], Quad[][]>
    {
        /// <summary>
        /// Whether the output keeps a copy of the logits, which only distillation asks for
        /// </summary>
        [NonSerialized]
        private bool keepLogits;

        [NonSerialized]
        private Quad[][] logits;

        StudentOutput IDistillationStudent<Quad[][], Quad[][]>.OutputKind => this.settings.OutputApplySoftMax ? StudentOutput.SoftMax : StudentOutput.Linear;

        int IDistillationStudent<Quad[][], Quad[][]>.LogitCount => this.settings.OutputDimension;

        bool IDistillationStudent<Quad[][], Quad[][]>.CanTrainBatches => true;

        Quad[][] IDistillationStudent<Quad[][], Quad[][]>.PropagateLogits(Quad[][] sample)
        {
            this.keepLogits = true;
            try
            {
                this.Propagate(sample);
                return this.logits;
            }
            finally
            {
                this.keepLogits = false;
                this.logits = null;
            }
        }

        void IDistillationStudent<Quad[][], Quad[][]>.BackpropagateLogits(Quad[][] gradients)
        {
            ArgumentNullException.ThrowIfNull(gradients);
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called first");
            if (gradients.Length != this.Values.Length) throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(gradients));

            var errors = new Quad[gradients.Length][];
            for (int t = 0; t < errors.Length; t++)
            {
                Utils.GradientUtils.CheckLength(gradients[t], this.settings.OutputDimension, nameof(gradients));
                errors[t] = (Quad[])gradients[t].Clone();
            }

            this.Errors = errors;
            this.BackpropagateLayers(errors);
        }

        Quad IDistillationStudent<Quad[][], Quad[][]>.TrainLogits(IReadOnlyList<Quad[][]> samples, LogitLoss<Quad[][]> loss, BatchOptions options)
        {
            this.trainer ??= new BatchTrainer<TransformerNetwork>(context => new TransformerNetwork(this, context));
            return StudentBatches.Train<TransformerNetwork, Quad[][], Quad[][]>(this.trainer, samples, loss, options);
        }
    }
}
