using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Freezing, LoRA and bottleneck adapters. The tensors are named "embedding", "blocks.i.attentionNorm",
    /// "blocks.i.attention.(query|key|value|latent|rotaryQuery|rotaryKey|output|positionBias)",
    /// "blocks.i.feedForwardNorm", "blocks.i.feedForward.(expansion|contraction|gate|up|down|router|experts.e...)",
    /// "finalNorm" and "head", projections ending in ".weights" and ".biases" and normalizations in ".gains" and
    /// ".offsets"
    /// </summary>
    internal sealed partial class TransformerNetwork : ILoraNetwork, IAdapterNetwork
    {
        private LoraSettings lora;
        private AdapterSettings adapters;

        public IReadOnlyList<INetworkTensor> Tensors => NetworkTensor.From(this.EnumerateTensors());

        public LoraSettings Lora => this.lora?.Clone();

        public AdapterSettings Adapters => this.adapters?.Clone();

        internal IEnumerable<ILoraTarget> LoraTargetsOf(LoraTargets targets)
        {
            if ((targets & LoraTargets.Embedding) != 0) yield return this.inputProjection;
            foreach (ILoraTarget target in this.blocks.SelectMany(x => TransformerFineTuning.Encoder(x, targets))) yield return target;
            if ((targets & LoraTargets.Head) != 0) yield return this.outputProjection;
        }

        public void ApplyLora(LoraSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            LoraOperations.Apply(this, this.lora, settings, this.LoraTargetsOf(settings.Targets).ToList(), this.mode, this.Optimizers);
            this.lora = settings.Clone();
            this.trainer = null;
        }

        public void MergeLora() => this.RemoveLora(merge: true);

        public void RemoveLora() => this.RemoveLora(merge: false);

        private void RemoveLora(bool merge)
        {
            LoraOperations.Remove(this.LoraTargetsOf(LoraTargets.All), this.Optimizers, merge);
            this.lora = null;
            this.trainer = null;
        }

        public void AddAdapters(AdapterSettings settings)
        {
            BottleneckAdapter.Validate(settings);
            if (this.adapters != null) throw new InvalidOperationException("The network already has bottleneck adapters; remove them first");

            LoraOperations.FreezeBase(this);
            float rate = settings.LearningRate ?? this.outputProjection.WeightOptimizer.LearningRate;
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);
            foreach (TransformerEncoderBlock block in this.blocks)
            {
                TransformerFineTuning.AddAdapters(block, this.settings.ModelDimension, settings, this.settings.OptimizerType, rate, this.Optimizers);
            }

            this.adapters = settings.Clone();
            this.trainer = null;
        }

        public void RemoveAdapters()
        {
            if (this.adapters == null) throw new InvalidOperationException("The network has no bottleneck adapters");

            foreach (TransformerEncoderBlock block in this.blocks) TransformerFineTuning.RemoveAdapters(block, this.Optimizers);
            this.adapters = null;
            this.trainer = null;
        }
    }
}
