using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    public class TransformerSettings
    {
        /// <summary>
        /// Size of every vector in the input sequence (features or token embedding)
        /// </summary>
        public ushort InputDimension { get; set; }

        /// <summary>
        /// Size of the vectors flowing through the encoder blocks (d_model)
        /// </summary>
        public ushort ModelDimension { get; set; }

        /// <summary>
        /// Number of attention heads. ModelDimension must be divisible by it
        /// </summary>
        public ushort HeadsCount { get; set; }

        /// <summary>
        /// Size of the hidden layer inside the position-wise feed forward network
        /// </summary>
        public ushort FeedForwardDimension { get; set; }

        /// <summary>
        /// Number of stacked encoder blocks
        /// </summary>
        public ushort LayersCount { get; set; }

        /// <summary>
        /// Size of every vector in the output sequence
        /// </summary>
        public ushort OutputDimension { get; set; }

        /// <summary>
        /// Longest sequence the network accepts; defines the positional encoding table
        /// </summary>
        public ushort MaxSequenceLength { get; set; }

        /// <summary>
        /// When true every position attends only to itself and the positions before it
        /// </summary>
        public bool UseCausalMask { get; set; }

        public bool OutputApplySoftMax { get; set; }

        [DefaultValue(ActivationTypes.RELU)]
        public ActivationTypes FeedForwardActivationType { get; set; } = ActivationTypes.RELU;

        /// <summary>
        /// Implementation of the feed forward sub-layer: dense weight matrices, or a graph of neuron objects
        /// </summary>
        [DefaultValue(FeedForwardType.Matrix)]
        public FeedForwardType FeedForwardType { get; set; }

        /// <summary>
        /// Experts of every feed-forward sub-layer with <see cref="FeedForwardType.MixtureOfExperts"/>
        /// </summary>
        [DefaultValue(8)]
        public ushort ExpertsCount { get; set; } = 8;

        /// <summary>
        /// Experts that process every token (top-k): 1 as in Switch Transformer, 2 as in Mixtral. With 1 the token's
        /// output is the expert's output times its probability; with more, the chosen probabilities are scaled to add up to 1
        /// </summary>
        [DefaultValue(2)]
        public ushort ExpertsPerToken { get; set; } = 2;

        /// <summary>
        /// Weight α of the load balancing loss α · E · Σᵢ fᵢ Pᵢ over the tokens of a sequence (Switch Transformer), with
        /// fᵢ the share of the tokens' routings that went to expert i and Pᵢ its mean probability; 0 turns it off. It
        /// adds to the gradients but not to the loss <see cref="Interfaces.ISequenceNetwork.Backpropagate"/> returns
        /// </summary>
        [DefaultValue(0.01f)]
        public float LoadBalancingWeight { get; set; } = 0.01f;

        [DefaultValue(OptimizerTypes.Normal)]
        public OptimizerTypes OptimizerType { get; set; }

        [DefaultValue(WeightInitType.Xavier)]
        public WeightInitType InitializationType { get; set; }

        /// <summary>
        /// Seed of the initial weights; the same seed builds the same network. Null draws them from a shared random source
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Inverted dropout of the attention and feed-forward outputs of every block before they are added to the
        /// residual stream, while the network trains: every value is set to 0 with this probability, in [0, 1), and the
        /// others are scaled by 1 / (1 - rate). 0 (the default) turns it off. The network is an
        /// <see cref="Interfaces.ITrainingMode"/>; set <c>Training</c> to false for inference
        /// </summary>
        public float Dropout { get; set; }

        /// <summary>
        /// Heads, positions, masks and algorithm of the attention; null uses the defaults of <see cref="AttentionSettings"/>
        /// </summary>
        public AttentionSettings Attention { get; set; }

        [DefaultValue(NormalizationType.LayerNorm)]
        public NormalizationType Normalization { get; set; }

        /// <summary>
        /// Label smoothing ε of a soft-max output (Szegedy et al.): the targets become (1 - ε) · target + ε / outputs, so
        /// the network is not pushed toward certainty; 0 (the default) turns it off
        /// </summary>
        public float LabelSmoothing { get; set; }
    }
}
