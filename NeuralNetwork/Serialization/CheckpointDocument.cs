using System.Collections.Generic;
using System.Text.Json.Serialization;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// The JSON file of a training checkpoint: the state of the training loop at the end of an epoch. The network with
    /// its optimizer state is in <see cref="Network"/>, a file of <c>NetworkSerializer</c> or <c>ModelSerializer</c> in the
    /// same directory
    /// </summary>
    internal sealed class CheckpointDocument
    {
        public string Format { get; set; }

        public int Version { get; set; }

        /// <summary>
        /// Epochs done
        /// </summary>
        public int Epoch { get; set; }

        /// <summary>
        /// Name of the network file in the directory of this file
        /// </summary>
        public string Network { get; set; }

        /// <summary>
        /// The order of the training samples the last epoch visited, which the next shuffle starts from
        /// </summary>
        public List<int> Order { get; set; }

        /// <summary>
        /// The random numbers of the shuffling
        /// </summary>
        public RandomDocument Random { get; set; }

        /// <summary>
        /// Every dropout of the network with the positions of its masks, in the order the network lists its tensors
        /// </summary>
        public List<DropoutPositionDocument> Dropouts { get; set; }

        /// <summary>
        /// The best monitored value (the loss, or the value of the monitored metric) so far
        /// </summary>
        public float? Best { get; set; }

        public float? BestLoss { get; set; }

        public int BestEpoch { get; set; }

        /// <summary>
        /// Epochs since the best one
        /// </summary>
        public int SinceBest { get; set; }

        /// <summary>
        /// SHA-256 of the best network's file as written at <see cref="BestEpoch"/>, to recognize it when resuming
        /// </summary>
        public string BestHash { get; set; }

        /// <summary>
        /// Updates done by the learning rate schedule
        /// </summary>
        public int? ScheduleStep { get; set; }

        /// <summary>
        /// The starting learning rates of the schedule, in the order of the optimizers
        /// </summary>
        public List<float> BaseLearningRates { get; set; }

        /// <summary>
        /// The state of the random numbers of the data augmentation (xoshiro256**, four numbers), or null without
        /// augmentation
        /// </summary>
        public List<ulong> Augmentation { get; set; }

        public List<EpochDocument> History { get; set; }
    }

    internal sealed class EpochDocument
    {
        public int Epoch { get; set; }

        public float TrainingLoss { get; set; }

        public float? ValidationLoss { get; set; }

        public float? TrainingAccuracy { get; set; }

        public float? ValidationAccuracy { get; set; }

        public Dictionary<Metric, float> ValidationMetrics { get; set; }

        public bool Improved { get; set; }

        public double? LearningRateFactor { get; set; }
    }

    /// <summary>
    /// JSON code for the checkpoint files, generated when the library is compiled, as <see cref="NetworkJsonContext"/>
    /// </summary>
    [JsonSourceGenerationOptions(
        WriteIndented = true,
        PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        UseStringEnumConverter = true)]
    [JsonSerializable(typeof(CheckpointDocument))]
    internal sealed partial class CheckpointJsonContext : JsonSerializerContext
    {
    }
}
