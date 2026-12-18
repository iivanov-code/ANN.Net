using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// One decoder block of an encoder-decoder transformer in the pre-normalization layout:
    /// x + SelfAttention(Norm(x)) with a causal mask, h + CrossAttention(Norm(h), memory) over the encoder output,
    /// then g + FeedForward(Norm(g))
    /// </summary>
    [Serializable]
    internal sealed class TransformerDecoderBlock
    {
        private readonly INormalization selfAttentionNormalization;
        private readonly MultiHeadAttention selfAttention;
        private readonly INormalization crossAttentionNormalization;
        private readonly MultiHeadAttention crossAttention;
        private readonly INormalization feedForwardNormalization;
        private readonly IFeedForwardNetwork feedForward;
        private readonly Convolutional.NetworkMode mode;
        private readonly Utils.Dropout selfAttentionDropout;
        private readonly Utils.Dropout crossAttentionDropout;
        private readonly Utils.Dropout feedForwardDropout;
        private FineTuning.BottleneckAdapter selfAttentionAdapter;
        private FineTuning.BottleneckAdapter crossAttentionAdapter;
        private FineTuning.BottleneckAdapter feedForwardAdapter;

        public TransformerDecoderBlock(int modelDimension,
                                       int headsCount,
                                       int feedForwardDimension,
                                       ActivationTypes feedForwardActivationType,
                                       FeedForwardType feedForwardType,
                                       OptimizerTypes optimizerType,
                                       WeightInitType initializationType,
                                       ICollection<LearningRateOptimizer> optimizers,
                                       int expertsCount,
                                       int expertsPerToken,
                                       float loadBalancingWeight,
                                       float dropout,
                                       Convolutional.NetworkMode mode,
                                       AttentionSettings attentionSettings = null,
                                       NormalizationType normalization = NormalizationType.LayerNorm,
                                       int index = 0)
        {
            this.mode = mode ?? new Convolutional.NetworkMode();
            this.selfAttentionNormalization = Normalization.Create(normalization, modelDimension, optimizerType, optimizers);
            this.selfAttention = new MultiHeadAttention(modelDimension, headsCount, useCausalMask: true, optimizerType, initializationType, optimizers,
                                                        attentionSettings, crossAttention: false, this.mode, featureSeed: (index * 3) + 1);
            this.crossAttentionNormalization = Normalization.Create(normalization, modelDimension, optimizerType, optimizers);
            this.crossAttention = new MultiHeadAttention(modelDimension, headsCount, useCausalMask: false, optimizerType, initializationType, optimizers,
                                                         attentionSettings, crossAttention: true, this.mode, featureSeed: (index * 3) + 2);
            this.feedForwardNormalization = Normalization.Create(normalization, modelDimension, optimizerType, optimizers);
            this.feedForward = TransformerEncoderBlock.CreateFeedForward(feedForwardType, modelDimension, feedForwardDimension, feedForwardActivationType,
                                                                         optimizerType, initializationType, optimizers, expertsCount, expertsPerToken,
                                                                         loadBalancingWeight);

            this.selfAttentionDropout = Utils.Dropout.Create(dropout);
            this.crossAttentionDropout = Utils.Dropout.Create(dropout);
            this.feedForwardDropout = Utils.Dropout.Create(dropout);
        }

        private TransformerDecoderBlock(TransformerDecoderBlock master, ReplicaContext context)
        {
            this.selfAttentionNormalization = context.Named("selfAttentionNorm", () => master.selfAttentionNormalization.Replicate(context));
            this.selfAttention = context.Named("selfAttention", () => master.selfAttention.Replicate(context));
            this.crossAttentionNormalization = context.Named("crossAttentionNorm", () => master.crossAttentionNormalization.Replicate(context));
            this.crossAttention = context.Named("crossAttention", () => master.crossAttention.Replicate(context));
            this.feedForwardNormalization = context.Named("feedForwardNorm", () => master.feedForwardNormalization.Replicate(context));
            this.feedForward = context.Named("feedForward", () => master.feedForward.Replicate(context));
            this.mode = master.mode;
            this.selfAttentionDropout = master.selfAttentionDropout?.Replicate(context);
            this.crossAttentionDropout = master.crossAttentionDropout?.Replicate(context);
            this.feedForwardDropout = master.feedForwardDropout?.Replicate(context);
            this.selfAttentionAdapter = context.Named("attentionAdapter", () => master.selfAttentionAdapter?.Replicate(context));
            this.crossAttentionAdapter = context.Named("crossAttentionAdapter", () => master.crossAttentionAdapter?.Replicate(context));
            this.feedForwardAdapter = context.Named("feedForwardAdapter", () => master.feedForwardAdapter?.Replicate(context));
        }

        /// <summary>
        /// Bottleneck adapters on the outputs of the self-attention, the cross-attention and the feed-forward network,
        /// each null when there is none
        /// </summary>
        internal (FineTuning.BottleneckAdapter SelfAttention, FineTuning.BottleneckAdapter CrossAttention, FineTuning.BottleneckAdapter FeedForward) Adapters
        {
            get => (this.selfAttentionAdapter, this.crossAttentionAdapter, this.feedForwardAdapter);
            set => (this.selfAttentionAdapter, this.crossAttentionAdapter, this.feedForwardAdapter) = value;
        }

        public TransformerDecoderBlock Replicate(ReplicaContext context) => new TransformerDecoderBlock(this, context);

        public MultiHeadAttention SelfAttention => this.selfAttention;

        public MultiHeadAttention CrossAttention => this.crossAttention;

        internal INormalization SelfAttentionNormalization => this.selfAttentionNormalization;

        internal INormalization CrossAttentionNormalization => this.crossAttentionNormalization;

        internal INormalization FeedForwardNormalization => this.feedForwardNormalization;

        internal IFeedForwardNetwork FeedForward => this.feedForward;

        public Quad[][] Propagate(Quad[][] inputs, Quad[][] memory)
        {
            Quad[][] attended = this.selfAttention.Propagate(this.selfAttentionNormalization.Propagate(inputs));
            if (this.selfAttentionAdapter != null) attended = this.selfAttentionAdapter.Propagate(attended);
            if (this.selfAttentionDropout != null) attended = this.selfAttentionDropout.Apply(attended, this.mode.Training);
            Quad[][] residual = TransformerUtils.SequenceSum(inputs, attended);

            Quad[][] crossed = this.crossAttention.Propagate(this.crossAttentionNormalization.Propagate(residual), memory);
            if (this.crossAttentionAdapter != null) crossed = this.crossAttentionAdapter.Propagate(crossed);
            if (this.crossAttentionDropout != null) crossed = this.crossAttentionDropout.Apply(crossed, this.mode.Training);
            Quad[][] crossResidual = TransformerUtils.SequenceSum(residual, crossed);

            Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(crossResidual));
            if (this.feedForwardAdapter != null) transformed = this.feedForwardAdapter.Propagate(transformed);
            if (this.feedForwardDropout != null) transformed = this.feedForwardDropout.Apply(transformed, this.mode.Training);
            return TransformerUtils.SequenceSum(crossResidual, transformed);
        }

        /// <summary>
        /// Propagates the gradient of the outputs back and updates every sub-layer; returns the gradient with respect to
        /// the inputs, and <paramref name="memoryGradients"/> with respect to the memory
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients, out Quad[][] memoryGradients)
        {
            Quad[][] transformedGradients = this.feedForwardDropout?.Backpropagate(outputGradients) ?? outputGradients;
            if (this.feedForwardAdapter != null) transformedGradients = this.feedForwardAdapter.Backpropagate(transformedGradients);
            Quad[][] feedForwardGradients = this.feedForwardNormalization.Backpropagate(this.feedForward.Backpropagate(transformedGradients));
            Quad[][] crossResidualGradients = TransformerUtils.SequenceSum(outputGradients, feedForwardGradients);

            Quad[][] crossedGradients = this.crossAttentionDropout?.Backpropagate(crossResidualGradients) ?? crossResidualGradients;
            if (this.crossAttentionAdapter != null) crossedGradients = this.crossAttentionAdapter.Backpropagate(crossedGradients);
            Quad[][] queryGradients = this.crossAttention.Backpropagate(crossedGradients, out memoryGradients);
            Quad[][] residualGradients = TransformerUtils.SequenceSum(crossResidualGradients, this.crossAttentionNormalization.Backpropagate(queryGradients));

            Quad[][] attendedGradients = this.selfAttentionDropout?.Backpropagate(residualGradients) ?? residualGradients;
            if (this.selfAttentionAdapter != null) attendedGradients = this.selfAttentionAdapter.Backpropagate(attendedGradients);
            Quad[][] attentionGradients = this.selfAttentionNormalization.Backpropagate(this.selfAttention.Backpropagate(attendedGradients));
            return TransformerUtils.SequenceSum(residualGradients, attentionGradients);
        }

        /// <summary>
        /// Output of one new position without dropout: <paramref name="selfCache"/> gains its key and value,
        /// <paramref name="memoryCache"/> holds those of the encoder output; see <see cref="MultiHeadAttention.Step"/>
        /// </summary>
        public Quad[] Step(Quad[] input, AttentionCache selfCache, AttentionCache memoryCache)
        {
            // nothing is dropped, also not on the path of a LoRA adapter
            bool training = this.mode.Training;
            this.mode.Training = false;
            try
            {
                Quad[] attended = this.selfAttention.Step(this.selfAttentionNormalization.Propagate(new[] { input })[0], selfCache, selfAttention: true);
                if (this.selfAttentionAdapter != null) attended = this.selfAttentionAdapter.Propagate(new[] { attended })[0];
                Quad[][] residual = TransformerUtils.SequenceSum(new[] { input }, new[] { attended });

                Quad[] crossed = this.crossAttention.Step(this.crossAttentionNormalization.Propagate(residual)[0], memoryCache, selfAttention: false);
                if (this.crossAttentionAdapter != null) crossed = this.crossAttentionAdapter.Propagate(new[] { crossed })[0];
                Quad[][] crossResidual = TransformerUtils.SequenceSum(residual, new[] { crossed });

                Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(crossResidual));
                if (this.feedForwardAdapter != null) transformed = this.feedForwardAdapter.Propagate(transformed);
                return TransformerUtils.SequenceSum(crossResidual, transformed)[0];
            }
            finally
            {
                this.mode.Training = training;
            }
        }
    }
}
