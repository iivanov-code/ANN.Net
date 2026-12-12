using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Settings of an encoder-decoder transformer; see <see cref="Interfaces.IEncoderDecoderNetwork"/>. The fields shared
    /// with <see cref="TransformerSettings"/> mean the same and apply to both the encoder and the decoder
    /// </summary>
    public class EncoderDecoderSettings
    {
        /// <summary>
        /// Size of every vector of the source sequence
        /// </summary>
        public ushort SourceDimension { get; set; }

        /// <summary>
        /// Size of every vector the decoder reads (the shifted targets)
        /// </summary>
        public ushort DecoderInputDimension { get; set; }

        public ushort ModelDimension { get; set; }

        public ushort HeadsCount { get; set; }

        public ushort FeedForwardDimension { get; set; }

        public ushort EncoderLayersCount { get; set; }

        public ushort DecoderLayersCount { get; set; }

        public ushort OutputDimension { get; set; }

        /// <summary>
        /// Longest source sequence
        /// </summary>
        public ushort MaxSourceLength { get; set; }

        /// <summary>
        /// Longest decoded sequence
        /// </summary>
        public ushort MaxTargetLength { get; set; }

        public bool OutputApplySoftMax { get; set; }

        [DefaultValue(ActivationTypes.RELU)]
        public ActivationTypes FeedForwardActivationType { get; set; } = ActivationTypes.RELU;

        /// <summary>
        /// <see cref="FeedForwardType.Matrix"/> or <see cref="FeedForwardType.MixtureOfExperts"/>
        /// </summary>
        [DefaultValue(FeedForwardType.Matrix)]
        public FeedForwardType FeedForwardType { get; set; }

        [DefaultValue(8)]
        public ushort ExpertsCount { get; set; } = 8;

        [DefaultValue(2)]
        public ushort ExpertsPerToken { get; set; } = 2;

        [DefaultValue(0.01f)]
        public float LoadBalancingWeight { get; set; } = 0.01f;

        [DefaultValue(OptimizerTypes.Normal)]
        public OptimizerTypes OptimizerType { get; set; }

        [DefaultValue(WeightInitType.Xavier)]
        public WeightInitType InitializationType { get; set; }

        public int? Seed { get; set; }

        /// <summary>
        /// Dropout of the outputs of every attention and feed-forward sub-layer while the network trains; see
        /// <see cref="TransformerSettings.Dropout"/>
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
