using System;
using System.Collections.Generic;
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
        /// Also measures the fraction of correct samples: the largest output must be the largest target, or for a single
        /// output both must be on the same side of 0.5
        /// </summary>
        public bool Accuracy { get; set; }

        /// <summary>
        /// How the learning rate of every optimizer changes, advanced once per weight update (per sample, or per batch).
        /// The learning rates the optimizers had before training are the starting ones, and they are put back afterwards.
        /// Null keeps them as they are
        /// </summary>
        public LearningRateSchedule Schedule { get; set; }

        /// <summary>
        /// Called after every epoch; returning false stops training
        /// </summary>
        public Func<EpochResult, bool> EpochCompleted { get; set; }
    }
}
