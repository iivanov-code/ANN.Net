using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Distillation
{
    /// <summary>
    /// What a network does to the values of its last layer before giving them out
    /// </summary>
    internal enum StudentOutput
    {
        /// <summary>
        /// Nothing: the outputs are the values
        /// </summary>
        Linear,

        /// <summary>
        /// Nothing, but the outputs are in the normalized scale of the network's min-max values
        /// </summary>
        NormalizedLinear,

        /// <summary>
        /// The exponential soft-max: the values are logits
        /// </summary>
        SoftMax,

        /// <summary>
        /// Every value divided by the sum of all values
        /// </summary>
        DivideBySum
    }

    /// <summary>
    /// The loss of sample <paramref name="sample"/> of a batch from the logits of the student (its values before the
    /// soft-max, or its outputs without one); writes the gradient with respect to them to <paramref name="gradients"/>.
    /// Called from several threads at once, for different samples
    /// </summary>
    internal delegate Quad LogitLoss<TOutput>(int sample, TOutput logits, out TOutput gradients);

    /// <summary>
    /// The hook through which a loss computed outside the network trains it: the logits of a propagation, and the
    /// network's own backward pass from a gradient with respect to them. Distillation uses it to put the gradient of
    /// its loss at the logits, where the network's own loss would put (output − target)
    /// </summary>
    internal interface IDistillationStudent<TSample, TOutput>
    {
        StudentOutput OutputKind { get; }

        /// <summary>
        /// Values per output vector
        /// </summary>
        int LogitCount { get; }

        /// <summary>
        /// Whether <see cref="TrainLogits"/> trains in mini-batches on several threads
        /// </summary>
        bool CanTrainBatches { get; }

        /// <summary>
        /// Propagates the sample and returns a copy of its logits
        /// </summary>
        TOutput PropagateLogits(TSample sample);

        /// <summary>
        /// Trains on the gradient of the loss with respect to the logits of the last propagation
        /// </summary>
        void BackpropagateLogits(TOutput gradients);

        /// <summary>
        /// One step of mini-batch gradient descent, as <c>TrainBatch</c> takes it, on the loss <paramref name="loss"/>
        /// gives: the gradients of all samples are computed with the weights before the step and averaged. Returns the
        /// mean loss
        /// </summary>
        Quad TrainLogits(IReadOnlyList<TSample> samples, LogitLoss<TOutput> loss, BatchOptions options);
    }

    /// <summary>
    /// <see cref="IDistillationStudent{TSample, TOutput}.TrainLogits"/> on the replicas of a batch trainer
    /// </summary>
    internal static class StudentBatches
    {
        public static Quad Train<TReplica, TSample, TOutput>(BatchTrainer<TReplica> trainer, IReadOnlyList<TSample> samples, LogitLoss<TOutput> loss, BatchOptions options)
            where TReplica : IDistillationStudent<TSample, TOutput>
        {
            ArgumentNullException.ThrowIfNull(samples);
            ArgumentNullException.ThrowIfNull(loss);
            return trainer.Train(samples.Count, options, (replica, i) =>
            {
                Quad value = loss(i, replica.PropagateLogits(samples[i]), out TOutput gradients);
                replica.BackpropagateLogits(gradients);
                return value;
            });
        }
    }
}
