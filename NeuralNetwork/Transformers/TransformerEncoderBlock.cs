using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// One encoder block in the pre-normalization layout:
    /// x + Attention(Norm(x)) followed by h + FeedForward(Norm(h))
    /// </summary>
    [Serializable]
    internal class TransformerEncoderBlock
    {
        private readonly LayerNormalization attentionNormalization;
        private readonly MultiHeadAttention attention;
        private readonly LayerNormalization feedForwardNormalization;
        private readonly IFeedForwardNetwork feedForward;

        public TransformerEncoderBlock(int modelDimension,
                                       int headsCount,
                                       int feedForwardDimension,
                                       bool useCausalMask,
                                       ActivationTypes feedForwardActivationType,
                                       FeedForwardType feedForwardType,
                                       OptimizerTypes optimizerType,
                                       WeightInitType initializationType,
                                       ICollection<LearningRateOptimizer> optimizers,
                                       int expertsCount = 8,
                                       int expertsPerToken = 2,
                                       float loadBalancingWeight = 0.01f)
        {
            this.attentionNormalization = new LayerNormalization(modelDimension, optimizerType, optimizers);
            this.attention = new MultiHeadAttention(modelDimension, headsCount, useCausalMask, optimizerType, initializationType, optimizers);
            this.feedForwardNormalization = new LayerNormalization(modelDimension, optimizerType, optimizers);
            this.feedForward = feedForwardType == FeedForwardType.MixtureOfExperts
                ? new Experts.MixtureOfExpertsFeedForward(modelDimension, feedForwardDimension, expertsCount, expertsPerToken, loadBalancingWeight,
                                                          feedForwardActivationType, optimizerType, initializationType, optimizers)
                : CreateFeedForward(feedForwardType, modelDimension, feedForwardDimension, feedForwardActivationType, optimizerType, initializationType, optimizers);
        }

        private TransformerEncoderBlock(TransformerEncoderBlock master, ReplicaContext context)
        {
            this.attentionNormalization = master.attentionNormalization.Replicate(context);
            this.attention = master.attention.Replicate(context);
            this.feedForwardNormalization = master.feedForwardNormalization.Replicate(context);
            this.feedForward = master.feedForward.Replicate(context);
        }

        public TransformerEncoderBlock Replicate(ReplicaContext context) => new TransformerEncoderBlock(this, context);

        public MultiHeadAttention Attention => this.attention;

        internal LayerNormalization AttentionNormalization => this.attentionNormalization;

        internal LayerNormalization FeedForwardNormalization => this.feedForwardNormalization;

        public IFeedForwardNetwork FeedForward => this.feedForward;

        public Quad[][] Propagate(Quad[][] inputs)
        {
            Quad[][] attended = this.attention.Propagate(this.attentionNormalization.Propagate(inputs));
            Quad[][] residual = TransformerUtils.SequenceSum(inputs, attended);

            Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(residual));
            return TransformerUtils.SequenceSum(residual, transformed);
        }

        /// <summary>
        /// Propagates the gradient of the outputs back to the inputs and updates every sub-layer
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            Quad[][] feedForwardGradients = this.feedForwardNormalization.Backpropagate(this.feedForward.Backpropagate(outputGradients));
            Quad[][] residualGradients = TransformerUtils.SequenceSum(outputGradients, feedForwardGradients);

            Quad[][] attentionGradients = this.attentionNormalization.Backpropagate(this.attention.Backpropagate(residualGradients));
            return TransformerUtils.SequenceSum(residualGradients, attentionGradients);
        }

        private static IFeedForwardNetwork CreateFeedForward(FeedForwardType feedForwardType,
                                                             int modelDimension,
                                                             int feedForwardDimension,
                                                             ActivationTypes activationType,
                                                             OptimizerTypes optimizerType,
                                                             WeightInitType initializationType,
                                                             ICollection<LearningRateOptimizer> optimizers)
        {
            switch (feedForwardType)
            {
                case FeedForwardType.Matrix:
                    return new FeedForwardNetwork(modelDimension, feedForwardDimension, activationType, optimizerType, initializationType, optimizers);

                case FeedForwardType.NeuronGraph:
                    return new NeuronFeedForwardNetwork(modelDimension, feedForwardDimension, activationType, optimizerType, initializationType, optimizers);

                default:
                    throw new ArgumentException("Invalid value", nameof(feedForwardType));
            }
        }
    }
}
