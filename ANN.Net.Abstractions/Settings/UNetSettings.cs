using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A U-Net (Ronneberger et al. 2015) as an ordinary convolutional network: an encoder of <see cref="Depth"/> + 1
    /// levels of <see cref="ConvolutionsPerLevel"/> convolutions, each followed by the normalization and activation, that
    /// halves the resolution from level to level and multiplies the filters by <see cref="FilterMultiplier"/>, and a
    /// decoder that doubles the resolution back and merges the saved output of the encoder level of the same resolution
    /// (skip connections), ending with a 1 x 1 convolution to <see cref="OutputChannels"/>. The output has the positions
    /// of the input (segmentation masks, denoised images): the network has no dense output layer. The convolutions are
    /// padded, so every size of the input must be a multiple of 2^<see cref="Depth"/>. Inputs one row high build a 1-D
    /// U-Net over sequences, inputs more than one frame deep a 3-D one over volumes
    /// </summary>
    public class UNetSettings
    {
        public int InputChannels { get; set; } = 1;

        /// <summary>
        /// Frames of a volume; more than 1 builds a 3-D U-Net
        /// </summary>
        public int InputDepth { get; set; } = 1;

        /// <summary>
        /// Rows of the images; 1 builds a 1-D U-Net over sequences of <see cref="InputWidth"/>
        /// </summary>
        public int InputHeight { get; set; }

        public int InputWidth { get; set; }

        /// <summary>
        /// The last channels of the input that hold conditioning values constant over the positions, such as the step and
        /// label embeddings of a diffusion denoiser. The network keeps its input, and every deeper level (and every level
        /// of the decoder) concatenates their averages over its blocks of positions, which are these values again, before
        /// its convolutions, so that the conditioning reaches every resolution. 0 (the default) for none
        /// </summary>
        public int ConditioningChannels { get; set; }

        /// <summary>
        /// Channels of the output: classes of a segmentation, or the channels of a denoised image
        /// </summary>
        public int OutputChannels { get; set; } = 1;

        /// <summary>
        /// Activation of the final 1 x 1 convolution: Identity for logits, regressions and diffusion predictions,
        /// Sigmoid for a mask
        /// </summary>
        public ActivationTypes OutputActivationType { get; set; } = ActivationTypes.Identity;

        /// <summary>
        /// Filters of the convolutions of the first level
        /// </summary>
        public int BaseFilters { get; set; } = 32;

        /// <summary>
        /// Number of times the resolution is halved: the U-Net has <see cref="Depth"/> + 1 levels, the last being the
        /// bottleneck
        /// </summary>
        public int Depth { get; set; } = 3;

        /// <summary>
        /// Factor of the filters from one level to the next
        /// </summary>
        public int FilterMultiplier { get; set; } = 2;

        public int ConvolutionsPerLevel { get; set; } = 2;

        /// <summary>
        /// Odd size of the kernels of the convolutions of every level, padded to keep the resolution
        /// </summary>
        public int KernelSize { get; set; } = 3;

        public UNetNormalization Normalization { get; set; } = UNetNormalization.Batch;

        /// <summary>
        /// Groups of <see cref="UNetNormalization.Group"/>: the largest number up to this value that divides the
        /// channels of the level
        /// </summary>
        public int NormalizationGroups { get; set; } = 8;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        public UNetDownsampling Downsampling { get; set; } = UNetDownsampling.MaxPooling;

        public UNetUpsampling Upsampling { get; set; } = UNetUpsampling.TransposedConvolution;

        /// <summary>
        /// Mode of <see cref="UNetUpsampling.UpsampleConvolution"/>; bilinear and trilinear choose the one of the
        /// dimensions of the network
        /// </summary>
        public UpsamplingMode UpsamplingMode { get; set; } = UpsamplingMode.Nearest;

        public UNetSkipMerge SkipMerge { get; set; } = UNetSkipMerge.Concatenate;

        /// <summary>
        /// Number of the lowest levels with a self-attention layer after their convolutions: 1 for the bottleneck only, 2
        /// also for the level above it on both ways, and so on; 0 (the default) for none
        /// </summary>
        public int AttentionLevels { get; set; }

        /// <summary>
        /// Heads of the self-attention layers; must divide the channels of their levels
        /// </summary>
        public int AttentionHeads { get; set; } = 1;

        /// <summary>
        /// Rate of a dropout layer after the convolutions of the bottleneck; 0 (the default) for none
        /// </summary>
        public float DropoutRate { get; set; }

        public OptimizerTypes OptimizerType { get; set; } = OptimizerTypes.Adam;

        public WeightInitType InitializationType { get; set; } = WeightInitType.He;

        /// <summary>
        /// Seed of the initial weights; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
