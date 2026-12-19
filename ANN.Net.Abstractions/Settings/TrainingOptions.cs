using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// How <c>NetworkTrainer.Fit</c> trains: epochs, mini-batches, shuffling, validation and early stopping
    /// </summary>
    public sealed class TrainingOptions
    {
        /// <summary>
        /// Most passes over the training data
        /// </summary>
        public int Epochs { get; set; } = 100;

        /// <summary>
        /// Samples per weight update. 1 (the default) trains sample by sample with Propagate and Backpropagate; more
        /// trains with <c>TrainBatch</c> on several threads and needs a matrix or convolutional network
        /// </summary>
        public int BatchSize { get; set; } = 1;

        /// <summary>
        /// Threads of <c>TrainBatch</c>
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// Gradient accumulation: the gradients of this many consecutive batches of <see cref="BatchSize"/> are added up
        /// and the weights are updated once with their mean, as with one batch this many times larger, in the memory of one
        /// batch. Gradient clipping applies to the accumulated mean, and the learning rate schedule advances once per
        /// update. The last group of an epoch may hold fewer batches; it is applied at the end of the epoch with the mean
        /// of the samples it has, as a smaller batch would be, so no gradient carries over into the next epoch. More than 1
        /// trains through <c>TrainBatch</c> also with a batch size of 1. 1 (the default) updates after every batch
        /// </summary>
        public int GradientAccumulationSteps { get; set; } = 1;

        /// <summary>
        /// Visits the training samples in a new random order every epoch
        /// </summary>
        public bool Shuffle { get; set; } = true;

        /// <summary>
        /// Seed of the shuffling; the same seed visits the samples in the same orders. Null draws a seed
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Inputs measured after every epoch without training; with <see cref="ValidationTargets"/>
        /// </summary>
        public IReadOnlyList<Quad[]> ValidationInputs { get; set; }

        public IReadOnlyList<Quad[]> ValidationTargets { get; set; }

        /// <summary>
        /// Without validation data: the fraction of the samples, taken from the end before any shuffling, kept apart
        /// for validation. In [0, 1); 0 (the default) keeps none
        /// </summary>
        public float ValidationSplit { get; set; }

        /// <summary>
        /// Epochs without improvement of the monitored loss (the validation loss, or the training loss without
        /// validation data) before training stops. Null (the default) never stops early
        /// </summary>
        public int? Patience { get; set; }

        /// <summary>
        /// Least decrease of the monitored loss that counts as an improvement
        /// </summary>
        public float MinDelta { get; set; }

        /// <summary>
        /// Keeps a copy of the network of the epoch with the lowest monitored loss in
        /// <c>TrainingResult.BestNetwork</c>, saved and loaded with <c>NetworkSerializer</c>
        /// </summary>
        public bool KeepBestNetwork { get; set; } = true;

        /// <summary>
        /// Writes checkpoints to disk during training, from which an interrupted training continues with
        /// <see cref="ResumeFrom"/>. Null (the default) writes none
        /// </summary>
        public CheckpointOptions Checkpoints { get; set; }

        /// <summary>
        /// Continues an interrupted training from a checkpoint of <see cref="Checkpoints"/>: a checkpoint file (its
        /// <c>.json</c> file or its network file) or a checkpoint directory, whose latest checkpoint is taken; a directory
        /// without checkpoints starts afresh. The network passed to training must be built like the one that was
        /// trained: its weights, optimizer state and dropout positions are replaced by those of the checkpoint, and the
        /// epochs, the history, early stopping, the learning rate schedule and the shuffling continue where they were, so
        /// the result is the same as that of a training that was not interrupted. Null (the default) starts afresh
        /// </summary>
        public string ResumeFrom { get; set; }

        /// <summary>
        /// Also measures the fraction of correct samples: the largest output must be the largest target, or for a single
        /// output both must be on the same side of 0.5
        /// </summary>
        public bool Accuracy { get; set; }

        /// <summary>
        /// Metrics measured on the validation data after every epoch and recorded in <c>EpochResult.ValidationMetrics</c>
        /// (see <c>ClassificationReport</c> and <c>RegressionReport</c>). Null (the default) measures none
        /// </summary>
        public IReadOnlyList<Metric> Metrics { get; set; }

        /// <summary>
        /// The validation metric early stopping and the best network watch instead of the monitored loss, in its own
        /// direction (higher is better except for the log loss and the errors); it is measured even when
        /// <see cref="Metrics"/> does not name it. Needs validation data. An epoch whose value is NaN does not improve.
        /// Null (the default) watches the loss
        /// </summary>
        public Metric? MonitorMetric { get; set; }

        /// <summary>
        /// Least score of class 1 that predicts it, for networks with a single output, in the classification metrics
        /// </summary>
        public float MetricThreshold { get; set; } = 0.5f;

        /// <summary>
        /// The k of <see cref="Metric.TopKAccuracy"/>
        /// </summary>
        public int TopK { get; set; } = 5;

        /// <summary>
        /// How the learning rate of every optimizer changes, advanced once per weight update (per sample, or per batch).
        /// The learning rates the optimizers had before training are the starting ones, and they are put back afterwards.
        /// Null keeps them as they are
        /// </summary>
        public LearningRateSchedule Schedule { get; set; }

        /// <summary>
        /// Data augmentation of every training mini-batch (for example an <c>AugmentationPipeline</c>), with new random
        /// draws every epoch; validation data is never augmented. Supported by <c>Fit</c> and <c>FitSequences</c>. Its random
        /// numbers come from their own generator, seeded by its seed or else from <see cref="Seed"/>, so the shuffling
        /// is the same with and without augmentation. Null (the default) trains on the samples as they are
        /// </summary>
        public ITrainingAugmentation Augmentation { get; set; }

        /// <summary>
        /// Called after every epoch; returning false stops training
        /// </summary>
        public Func<EpochResult, bool> EpochCompleted { get; set; }
    }
}
