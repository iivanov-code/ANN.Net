using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Optimizers;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// A weight matrix that a LoRA adapter can adapt: inputs x outputs, row-major
    /// </summary>
    internal interface ILoraTarget
    {
        int InputsCount { get; }

        int OutputsCount { get; }

        Span<Quad> WeightSpan { get; }

        ArrayOptimizer WeightOptimizer { get; }

        LoraAdapter Lora { get; set; }
    }

    /// <summary>
    /// Adding, merging and removing the LoRA adapters of a network's weight matrices
    /// </summary>
    internal static class LoraOperations
    {
        public static void Validate(LoraSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Rank < 1) throw new ArgumentOutOfRangeException(nameof(settings), settings.Rank, "The rank must be at least 1");
            if (!float.IsFinite(settings.Alpha)) throw new ArgumentOutOfRangeException(nameof(settings), settings.Alpha, "Alpha must be finite");
            if (!(settings.Dropout >= 0 && settings.Dropout < 1)) throw new ArgumentOutOfRangeException(nameof(settings), settings.Dropout, "The dropout rate must be in [0, 1)");
            if (!Enum.IsDefined(settings.Initialization)) throw new ArgumentOutOfRangeException(nameof(settings), settings.Initialization, "Unknown initialization");
            if ((settings.Targets & ~LoraTargets.All) != 0 || settings.Targets == LoraTargets.None)
                throw new ArgumentOutOfRangeException(nameof(settings), settings.Targets, "Choose the matrices to adapt");
            if (settings.LearningRate is float rate && !(rate >= 0 && float.IsFinite(rate)))
                throw new ArgumentOutOfRangeException(nameof(settings), rate, "The learning rate must be finite and not negative");
        }

        /// <summary>
        /// Freezes every tensor of <paramref name="network"/> and gives every target an adapter
        /// </summary>
        public static void Apply(IFreezableNetwork network, LoraSettings current, LoraSettings settings, IReadOnlyList<ILoraTarget> targets, NetworkMode mode,
                                 ICollection<LearningRateOptimizer> optimizers)
        {
            if (current != null) throw new InvalidOperationException("The network already has LoRA adapters; merge or remove them first");
            Validate(settings);
            if (targets.Count == 0) throw new ArgumentException($"The network has no weight matrix of the targets {settings.Targets}", nameof(settings));

            foreach (ILoraTarget target in targets)
            {
                if (target.WeightOptimizer.Quantization != QuantizationFormat.None)
                    throw new InvalidOperationException("End quantization-aware training before adding LoRA adapters");
            }

            FreezeBase(network);
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);
            foreach (ILoraTarget target in targets)
            {
                target.Lora = new LoraAdapter(target.InputsCount, target.OutputsCount, settings, target.WeightOptimizer, mode, optimizers);
            }
        }

        /// <summary>
        /// Adds every adapter's update to its matrix (when <paramref name="merge"/>) and removes the adapters
        /// </summary>
        public static void Remove(IEnumerable<ILoraTarget> targets, ICollection<LearningRateOptimizer> optimizers, bool merge)
        {
            List<ILoraTarget> adapted = targets.Where(x => x.Lora != null).ToList();
            if (adapted.Count == 0) throw new InvalidOperationException("The network has no LoRA adapters");
            if (merge && adapted.Any(x => x.WeightOptimizer.Quantization != QuantizationFormat.None))
                throw new InvalidOperationException("End quantization-aware training before merging the adapters");

            foreach (ILoraTarget target in adapted)
            {
                if (merge) target.Lora.MergeInto(target.WeightSpan);
                foreach (LearningRateOptimizer optimizer in target.Lora.Optimizers) optimizers.Remove(optimizer);
                target.Lora = null;
            }
        }

        /// <summary>
        /// Freezes every tensor of <paramref name="network"/> but the LoRA and bottleneck adapter tensors, so that adding
        /// one kind of adapter keeps the other trainable
        /// </summary>
        public static void FreezeBase(IFreezableNetwork network)
        {
            foreach (INetworkTensor tensor in network.Tensors)
            {
                if (!AdapterSerializer.IsAdapter(tensor.Name)) tensor.Trainable = false;
            }
        }
    }
}
