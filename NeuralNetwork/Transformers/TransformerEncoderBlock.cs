using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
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
        private readonly INormalization attentionNormalization;
        private readonly MultiHeadAttention attention;
        private readonly INormalization feedForwardNormalization;
        private readonly IFeedForwardNetwork feedForward;
        private readonly Convolutional.NetworkMode mode;
        private readonly Utils.Dropout attentionDropout;
        private readonly Utils.Dropout feedForwardDropout;
        private FineTuning.BottleneckAdapter attentionAdapter;
        private FineTuning.BottleneckAdapter feedForwardAdapter;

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
                                       float loadBalancingWeight = 0.01f,
                                       float dropout = 0,
                                       Convolutional.NetworkMode mode = null,
                                       AttentionSettings attentionSettings = null,
                                       NormalizationType normalization = NormalizationType.LayerNorm,
                                       int index = 0)
        {
            this.mode = mode ?? new Convolutional.NetworkMode();
            this.attentionNormalization = Normalization.Create(normalization, modelDimension, optimizerType, optimizers);
            this.attention = new MultiHeadAttention(modelDimension, headsCount, useCausalMask, optimizerType, initializationType, optimizers,
                                                    attentionSettings, crossAttention: false, this.mode, featureSeed: index * 3);
            this.feedForwardNormalization = Normalization.Create(normalization, modelDimension, optimizerType, optimizers);
            this.feedForward = CreateFeedForward(feedForwardType, modelDimension, feedForwardDimension, feedForwardActivationType, optimizerType,
                                                 initializationType, optimizers, expertsCount, expertsPerToken, loadBalancingWeight);

            // after the weights, and nothing is drawn without dropout, so such a network keeps its weights
            this.attentionDropout = Utils.Dropout.Create(dropout);
            this.feedForwardDropout = Utils.Dropout.Create(dropout);
        }

        private TransformerEncoderBlock(TransformerEncoderBlock master, ReplicaContext context)
        {
            this.attentionNormalization = context.Named("attentionNorm", () => master.attentionNormalization.Replicate(context));
            this.attention = context.Named("attention", () => master.attention.Replicate(context));
            this.feedForwardNormalization = context.Named("feedForwardNorm", () => master.feedForwardNormalization.Replicate(context));
            this.feedForward = context.Named("feedForward", () => master.feedForward.Replicate(context));
            this.mode = master.mode;
            this.attentionDropout = master.attentionDropout?.Replicate(context);
            this.feedForwardDropout = master.feedForwardDropout?.Replicate(context);
            this.attentionAdapter = context.Named("attentionAdapter", () => master.attentionAdapter?.Replicate(context));
            this.feedForwardAdapter = context.Named("feedForwardAdapter", () => master.feedForwardAdapter?.Replicate(context));
        }

        /// <summary>
        /// Bottleneck adapter on the output of the attention, or null
        /// </summary>
        internal FineTuning.BottleneckAdapter AttentionAdapter
        {
            get => this.attentionAdapter;
            set => this.attentionAdapter = value;
        }

        /// <summary>
        /// Bottleneck adapter on the output of the feed-forward network, or null
        /// </summary>
        internal FineTuning.BottleneckAdapter FeedForwardAdapter
        {
            get => this.feedForwardAdapter;
            set => this.feedForwardAdapter = value;
        }

        public TransformerEncoderBlock Replicate(ReplicaContext context) => new TransformerEncoderBlock(this, context);

        public MultiHeadAttention Attention => this.attention;

        internal INormalization AttentionNormalization => this.attentionNormalization;

        internal INormalization FeedForwardNormalization => this.feedForwardNormalization;

        public IFeedForwardNetwork FeedForward => this.feedForward;

        public Quad[][] Propagate(Quad[][] inputs) => this.Propagate(inputs, null);

        public Quad[][] Propagate(Quad[][] inputs, AttentionMask mask)
        {
            Quad[][] attended = this.attention.Propagate(this.attentionNormalization.Propagate(inputs), mask);
            if (this.attentionAdapter != null) attended = this.attentionAdapter.Propagate(attended);
            if (this.attentionDropout != null) attended = this.attentionDropout.Apply(attended, this.mode.Training);
            Quad[][] residual = TransformerUtils.SequenceSum(inputs, attended);

            Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(residual));
            if (this.feedForwardAdapter != null) transformed = this.feedForwardAdapter.Propagate(transformed);
            if (this.feedForwardDropout != null) transformed = this.feedForwardDropout.Apply(transformed, this.mode.Training);
            return TransformerUtils.SequenceSum(residual, transformed);
        }

        /// <summary>
        /// Propagates the gradient of the outputs back to the inputs and updates every sub-layer
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            Quad[][] transformedGradients = this.feedForwardDropout?.Backpropagate(outputGradients) ?? outputGradients;
            if (this.feedForwardAdapter != null) transformedGradients = this.feedForwardAdapter.Backpropagate(transformedGradients);
            Quad[][] feedForwardGradients = this.feedForwardNormalization.Backpropagate(this.feedForward.Backpropagate(transformedGradients));
            Quad[][] residualGradients = TransformerUtils.SequenceSum(outputGradients, feedForwardGradients);

            Quad[][] attendedGradients = this.attentionDropout?.Backpropagate(residualGradients) ?? residualGradients;
            if (this.attentionAdapter != null) attendedGradients = this.attentionAdapter.Backpropagate(attendedGradients);
            Quad[][] attentionGradients = this.attentionNormalization.Backpropagate(this.attention.Backpropagate(attendedGradients));
            return TransformerUtils.SequenceSum(residualGradients, attentionGradients);
        }

        /// <summary>
        /// Output of one new position of a causal block without dropout; see <see cref="MultiHeadAttention.Step"/>
        /// </summary>
        public Quad[] Step(Quad[] input, AttentionCache cache)
        {
            // nothing is dropped, also not on the path of a LoRA adapter
            bool training = this.mode.Training;
            this.mode.Training = false;
            try
            {
                Quad[] attended = this.attention.Step(this.attentionNormalization.Propagate(new[] { input })[0], cache, selfAttention: true);
                if (this.attentionAdapter != null) attended = this.attentionAdapter.Propagate(new[] { attended })[0];
                Quad[][] residual = TransformerUtils.SequenceSum(new[] { input }, new[] { attended });

                Quad[][] transformed = this.feedForward.Propagate(this.feedForwardNormalization.Propagate(residual));
                if (this.feedForwardAdapter != null) transformed = this.feedForwardAdapter.Propagate(transformed);
                return TransformerUtils.SequenceSum(residual, transformed)[0];
            }
            finally
            {
                this.mode.Training = training;
            }
        }

        internal static IFeedForwardNetwork CreateFeedForward(FeedForwardType feedForwardType,
                                                              int modelDimension,
                                                              int feedForwardDimension,
                                                              ActivationTypes activationType,
                                                              OptimizerTypes optimizerType,
                                                              WeightInitType initializationType,
                                                              ICollection<LearningRateOptimizer> optimizers,
                                                              int expertsCount,
                                                              int expertsPerToken,
                                                              float loadBalancingWeight)
        {
            switch (feedForwardType)
            {
                case FeedForwardType.MixtureOfExperts:
                    return new Experts.MixtureOfExpertsFeedForward(modelDimension, feedForwardDimension, expertsCount, expertsPerToken, loadBalancingWeight,
                                                                   activationType, optimizerType, initializationType, optimizers);

                case FeedForwardType.Matrix:
                    return new FeedForwardNetwork(modelDimension, feedForwardDimension, activationType, optimizerType, initializationType, optimizers);

                case FeedForwardType.Gated:
                    return new GatedFeedForwardNetwork(modelDimension, feedForwardDimension, activationType, optimizerType, initializationType, optimizers);

                case FeedForwardType.NeuronGraph:
                    return new NeuronFeedForwardNetwork(modelDimension, feedForwardDimension, activationType, optimizerType, initializationType, optimizers);

                default:
                    throw new ArgumentException("Invalid value", nameof(feedForwardType));
            }
        }
    }
}
