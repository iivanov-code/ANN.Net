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
            this.selfAttentionNormalization = master.selfAttentionNormalization.Replicate(context);
            this.selfAttention = master.selfAttention.Replicate(context);
            this.crossAttentionNormalization = master.crossAttentionNormalization.Replicate(context);
            this.crossAttention = master.crossAttention.Replicate(context);
            this.feedForwardNormalization = master.feedForwardNormalization.Replicate(context);
            this.feedForward = master.feedForward.Replicate(context);
            this.mode = master.mode;
            this.selfAttentionDropout = master.selfAttentionDropout?.Replicate(context);
            this.crossAttentionDropout = master.crossAttentionDropout?.Replicate(context);
            this.feedForwardDropout = master.feedForwardDropout?.Replicate(context);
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
            if (this.selfAttentionDropout != null) attended = this.selfAttentionDropout.Apply(attended, this.mode.Training);
            Quad[][] residual = TransformerUtils.SequenceSum(inputs, attended);

            Quad[][] crossed = this.crossAttention.Propagate(this.crossAttentionNormalization.Propagate(residual), memory);
            if (this.crossAttentionDropout != null) crossed = this.crossAttentionDropout.Apply(crossed, this.mode.Training);
            Quad[][] crossResidual = TransformerUtils.SequenceSum(residual, crossed);

            Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(crossResidual));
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
            Quad[][] feedForwardGradients = this.feedForwardNormalization.Backpropagate(this.feedForward.Backpropagate(transformedGradients));
            Quad[][] crossResidualGradients = TransformerUtils.SequenceSum(outputGradients, feedForwardGradients);

            Quad[][] crossedGradients = this.crossAttentionDropout?.Backpropagate(crossResidualGradients) ?? crossResidualGradients;
            Quad[][] queryGradients = this.crossAttention.Backpropagate(crossedGradients, out memoryGradients);
            Quad[][] residualGradients = TransformerUtils.SequenceSum(crossResidualGradients, this.crossAttentionNormalization.Backpropagate(queryGradients));

            Quad[][] attendedGradients = this.selfAttentionDropout?.Backpropagate(residualGradients) ?? residualGradients;
            Quad[][] attentionGradients = this.selfAttentionNormalization.Backpropagate(this.selfAttention.Backpropagate(attendedGradients));
            return TransformerUtils.SequenceSum(residualGradients, attentionGradients);
        }

        /// <summary>
        /// Output of one new position without dropout: <paramref name="selfCache"/> gains its key and value,
        /// <paramref name="memoryCache"/> holds those of the encoder output; see <see cref="MultiHeadAttention.Step"/>
        /// </summary>
        public Quad[] Step(Quad[] input, AttentionCache selfCache, AttentionCache memoryCache)
        {
            Quad[] attended = this.selfAttention.Step(this.selfAttentionNormalization.Propagate(new[] { input })[0], selfCache, selfAttention: true);
            Quad[][] residual = TransformerUtils.SequenceSum(new[] { input }, new[] { attended });

            Quad[] crossed = this.crossAttention.Step(this.crossAttentionNormalization.Propagate(residual)[0], memoryCache, selfAttention: false);
            Quad[][] crossResidual = TransformerUtils.SequenceSum(residual, new[] { crossed });

            Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(crossResidual));
            return TransformerUtils.SequenceSum(crossResidual, transformed)[0];
        }
    }
}
