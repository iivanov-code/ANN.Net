using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Models
{
    /// <summary>
    /// Losses after one epoch of <c>NetworkTrainer.Fit</c>
    /// </summary>
    public sealed class EpochResult
    {
        /// <summary>
        /// 1 for the first epoch
        /// </summary>
        public int Epoch { get; init; }

        /// <summary>
        /// Mean loss of the training samples while they trained, with dropout in effect
        /// </summary>
        public Quad TrainingLoss { get; init; }

        /// <summary>
        /// Mean loss of the validation samples after the epoch, outside training mode; null without validation data
        /// </summary>
        public Quad? ValidationLoss { get; init; }

        /// <summary>
        /// Fraction of correct training samples while they trained, when accuracy is measured
        /// </summary>
        public Quad? TrainingAccuracy { get; init; }

        /// <summary>
        /// Fraction of correct validation samples, when accuracy is measured and there is validation data
        /// </summary>
        public Quad? ValidationAccuracy { get; init; }

        /// <summary>
        /// Value of every metric of <c>TrainingOptions.Metrics</c> and <c>TrainingOptions.MonitorMetric</c> on the
        /// validation data after the epoch; null when none is measured or there is no validation data
        /// </summary>
        public IReadOnlyDictionary<Metric, Quad> ValidationMetrics { get; init; }

        /// <summary>
        /// The loss early stopping watches: the validation loss, or the training loss without validation data
        /// </summary>
        public Quad MonitoredLoss => ValidationLoss ?? TrainingLoss;

        /// <summary>
        /// Whether this epoch has the lowest monitored loss so far, or the best value of <c>TrainingOptions.MonitorMetric</c>
        /// </summary>
        public bool Improved { get; init; }

        /// <summary>
        /// Factor of the learning rate schedule at the end of the epoch, when there is a schedule
        /// </summary>
        public double? LearningRateFactor { get; init; }
    }
}
