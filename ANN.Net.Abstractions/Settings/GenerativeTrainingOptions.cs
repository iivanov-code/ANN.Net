using System;
using ANN.Net.Abstractions.Models;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Epochs and mini-batches of the training of a generative model
    /// </summary>
    public abstract class GenerativeTrainingOptions
    {
        /// <summary>
        /// Passes over the training data
        /// </summary>
        public int Epochs { get; set; } = 10;

        /// <summary>
        /// Samples per step; the last batch of an epoch may be smaller
        /// </summary>
        public int BatchSize { get; set; } = 32;

        /// <summary>
        /// Visits the samples in a new random order every epoch
        /// </summary>
        public bool Shuffle { get; set; } = true;

        /// <summary>
        /// Seed of the shuffling; the model's own random numbers when null
        /// </summary>
        public int? Seed { get; set; }
    }

    /// <summary>
    /// How <c>IGenerativeAdversarialNetwork.Fit</c> trains
    /// </summary>
    public sealed class GanTrainingOptions : GenerativeTrainingOptions
    {
        /// <summary>
        /// Called after every epoch with its losses; return false to stop training
        /// </summary>
        public Func<GanEpochResult, bool> EpochCompleted { get; set; }
    }

    /// <summary>
    /// How <c>IDiffusionModel.Fit</c> trains
    /// </summary>
    public sealed class DiffusionTrainingOptions : GenerativeTrainingOptions
    {
        /// <summary>
        /// Called after every epoch with its loss; return false to stop training
        /// </summary>
        public Func<DiffusionEpochResult, bool> EpochCompleted { get; set; }
    }
}
