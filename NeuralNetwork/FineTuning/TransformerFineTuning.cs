using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Transformers;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// The matrices of transformer blocks that LoRA adapts, and their bottleneck adapters
    /// </summary>
    internal static class TransformerFineTuning
    {
        /// <summary>
        /// The projections of an attention that <paramref name="targets"/> selects. In latent attention the latent
        /// down-projection and the decoupled rotary projections are not adapted
        /// </summary>
        public static IEnumerable<ILoraTarget> Attention(MultiHeadAttention attention, LoraTargets targets)
        {
            if ((targets & LoraTargets.Query) != 0) yield return attention.QueryProjection;
            if ((targets & LoraTargets.Key) != 0) yield return attention.KeyProjection;
            if ((targets & LoraTargets.Value) != 0) yield return attention.ValueProjection;
            if ((targets & LoraTargets.AttentionOutput) != 0) yield return attention.OutputProjection;
        }

        /// <summary>
        /// The matrices of a feed-forward sub-layer, when <paramref name="targets"/> selects them; the router of a mixture
        /// of experts is not adapted
        /// </summary>
        public static IEnumerable<ILoraTarget> FeedForward(IFeedForwardNetwork feedForward, LoraTargets targets)
        {
            if ((targets & LoraTargets.FeedForward) == 0) return Enumerable.Empty<ILoraTarget>();

            return feedForward switch
            {
                FeedForwardNetwork plain => new ILoraTarget[] { plain.Expansion, plain.Contraction },
                GatedFeedForwardNetwork gated => new ILoraTarget[] { gated.Gate, gated.Up, gated.Down },
                Experts.MixtureOfExpertsFeedForward mixture => mixture.Experts.SelectMany(x => new ILoraTarget[] { x.Expansion, x.Contraction }),
                _ => throw new NotSupportedException("Neuron-graph feed-forward networks cannot get LoRA adapters; use FeedForwardType.Matrix or Gated, or leave out LoraTargets.FeedForward")
            };
        }

        public static IEnumerable<ILoraTarget> Encoder(TransformerEncoderBlock block, LoraTargets targets) =>
            Attention(block.Attention, targets).Concat(FeedForward(block.FeedForward, targets));

        public static IEnumerable<ILoraTarget> Decoder(TransformerDecoderBlock block, LoraTargets targets) =>
            Attention(block.SelfAttention, targets).Concat(Attention(block.CrossAttention, targets)).Concat(FeedForward(block.FeedForward, targets));

        /// <summary>
        /// The adapters of an encoder block, whose optimizers are added to <paramref name="optimizers"/>
        /// </summary>
        public static void AddAdapters(TransformerEncoderBlock block, int dimension, AdapterSettings settings, OptimizerTypes type, float rate,
                                       ICollection<LearningRateOptimizer> optimizers)
        {
            block.AttentionAdapter = BottleneckAdapter.Create(settings.AfterAttention, dimension, settings, type, rate, optimizers);
            block.FeedForwardAdapter = BottleneckAdapter.Create(settings.AfterFeedForward, dimension, settings, type, rate, optimizers);
        }

        public static void AddAdapters(TransformerDecoderBlock block, int dimension, AdapterSettings settings, OptimizerTypes type, float rate,
                                       ICollection<LearningRateOptimizer> optimizers)
        {
            block.Adapters = (BottleneckAdapter.Create(settings.AfterAttention, dimension, settings, type, rate, optimizers),
                              BottleneckAdapter.Create(settings.AfterAttention, dimension, settings, type, rate, optimizers),
                              BottleneckAdapter.Create(settings.AfterFeedForward, dimension, settings, type, rate, optimizers));
        }

        public static void RemoveAdapters(TransformerEncoderBlock block, ICollection<LearningRateOptimizer> optimizers)
        {
            Forget(block.AttentionAdapter, optimizers);
            Forget(block.FeedForwardAdapter, optimizers);
            block.AttentionAdapter = null;
            block.FeedForwardAdapter = null;
        }

        public static void RemoveAdapters(TransformerDecoderBlock block, ICollection<LearningRateOptimizer> optimizers)
        {
            var (self, cross, feedForward) = block.Adapters;
            Forget(self, optimizers);
            Forget(cross, optimizers);
            Forget(feedForward, optimizers);
            block.Adapters = (null, null, null);
        }

        private static void Forget(BottleneckAdapter adapter, ICollection<LearningRateOptimizer> optimizers)
        {
            if (adapter == null) return;
            foreach (LearningRateOptimizer optimizer in adapter.Optimizers) optimizers.Remove(optimizer);
        }
    }
}
