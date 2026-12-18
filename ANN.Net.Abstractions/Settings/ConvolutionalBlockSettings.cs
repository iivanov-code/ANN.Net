using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Group normalization (Wu and He, 2018) of a <see cref="ConvolutionalNetworkSettings"/>: the channels are split into
    /// <see cref="Groups"/> groups of neighbouring channels, every group of a sample is normalized with its own mean and
    /// variance over its channels and all their positions (frames, rows, columns), then every channel is scaled by a
    /// learned gamma and shifted by a learned beta, and the activation follows. Unlike batch normalization it uses no
    /// statistics of other samples and no running averages, so training and inference compute the same. One group
    /// normalizes every sample over channels x depth x height x width (a layer normalization with one scale and shift
    /// per channel); as many groups as channels normalize every channel on its own, which is instance normalization
    /// (see <see cref="InstanceNormalizationLayerSettings"/>). It works on 1-D, 2-D and 3-D inputs alike
    /// </summary>
    public class GroupNormalizationLayerSettings : ConvolutionalLayerSettings
    {
        /// <summary>
        /// Number of groups; must divide the channels. 32 is the usual choice for wide layers
        /// </summary>
        public int Groups { get; set; } = 32;

        /// <summary>
        /// Added to the variance before its square root
        /// </summary>
        public float Epsilon { get; set; } = 1e-5f;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.Identity;
    }

    /// <summary>
    /// Instance normalization (as PyTorch's InstanceNorm with affine=True and ONNX's InstanceNormalization): every channel
    /// of a sample is normalized over its positions with its own mean and variance, then scaled and shifted per channel.
    /// It is <see cref="GroupNormalizationLayerSettings"/> with one group per channel, and saves as such
    /// </summary>
    public class InstanceNormalizationLayerSettings : ConvolutionalLayerSettings
    {
        public float Epsilon { get; set; } = 1e-5f;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.Identity;
    }

    /// <summary>
    /// Layer normalization of feature maps. With <see cref="LayerNormalizationMode.Channels"/> (the default, as in
    /// ConvNeXt) every position is normalized over its channels, with one scale and shift per channel; with
    /// <see cref="LayerNormalizationMode.AllFeatures"/> every sample is normalized over all its values, with one scale and
    /// shift per value, as PyTorch's <c>nn.LayerNorm([C, H, W])</c>. Neither uses statistics of other samples, so training
    /// and inference compute the same
    /// </summary>
    public class LayerNormalizationLayerSettings : ConvolutionalLayerSettings
    {
        public LayerNormalizationMode Mode { get; set; } = LayerNormalizationMode.Channels;

        /// <summary>
        /// Added to the variance before its square root; ConvNeXt uses 1e-6
        /// </summary>
        public float Epsilon { get; set; } = 1e-5f;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.Identity;
    }

    /// <summary>
    /// Squeeze-and-excitation block (Hu et al., 2018): every channel is averaged over its positions ("squeeze"), a fully
    /// connected layer reduces the channels to <see cref="HiddenChannels"/> (channels / <see cref="Reduction"/> unless
    /// set) with <see cref="ActivationType"/>, a second one gives one value per channel again, and its sigmoid scales the
    /// channel ("excitation"). The output has the shape of the input. Residual blocks take one before their addition
    /// with <see cref="ResidualBlockSettings.SqueezeExcitationReduction"/>
    /// </summary>
    public class SqueezeExcitationLayerSettings : ConvolutionalLayerSettings
    {
        /// <summary>
        /// The hidden layer has channels / reduction neurons (at least 1)
        /// </summary>
        public int Reduction { get; set; } = 16;

        /// <summary>
        /// Neurons of the hidden layer; 0 (the default) derives them from <see cref="Reduction"/>
        /// </summary>
        public int HiddenChannels { get; set; }

        /// <summary>
        /// Activation of the hidden layer; ReLU in the original block, SiLU (swish) in EfficientNet
        /// </summary>
        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;
    }

    /// <summary>
    /// Self-attention over the positions of a feature map, as the non-local block, SAGAN and the attention blocks of
    /// diffusion U-Nets: 1x1 convolutions project every position to a query and a key of <see cref="KeyChannels"/> values
    /// and a value of as many values as channels, every position attends to all positions (soft-max over positions of the
    /// scaled dot products of its query with their keys), an output 1x1 convolution projects the mixed values, and the
    /// input is added. With several <see cref="Heads"/> the queries, keys and values are split into that many parts that
    /// attend separately. The positions are all frames, rows and columns, so it works on 1-D, 2-D and 3-D feature maps;
    /// its cost grows with the square of the positions
    /// </summary>
    public class SelfAttentionLayerSettings : ConvolutionalLayerSettings
    {
        /// <summary>
        /// Attention heads; must divide <see cref="KeyChannels"/> and the channels
        /// </summary>
        public int Heads { get; set; } = 1;

        /// <summary>
        /// Values of every query and key; 0 (the default) means as many as channels. SAGAN uses channels / 8
        /// </summary>
        public int KeyChannels { get; set; }

        /// <summary>
        /// Groups of a group normalization of the input before the projections, as diffusion U-Nets have; 0 (the
        /// default) for none. The input added at the end is the one before the normalization
        /// </summary>
        public int NormalizationGroups { get; set; }

        /// <summary>
        /// Whether the input is added to the output (the default); without it the block gives only the attention
        /// </summary>
        public bool Residual { get; set; } = true;
    }

    /// <summary>
    /// Convolutional block attention module (CBAM, Woo et al., 2018): channel attention, then spatial attention. The
    /// channel attention scales every channel by the sigmoid of a shared two-layer perceptron (hidden ReLU layer of
    /// channels / <see cref="Reduction"/> neurons) applied to the average and to the maximum of the channel, summed; the
    /// spatial attention scales every position by the sigmoid of a <see cref="KernelSize"/> convolution (zero padded to
    /// keep the size) of the average and the maximum over the channels at that position. Axes one value long get a
    /// kernel of 1 along them, so a 1-D input gets a 1-D kernel and a 3-D input a 3-D one
    /// </summary>
    public class ConvolutionalBlockAttentionLayerSettings : ConvolutionalLayerSettings
    {
        public int Reduction { get; set; } = 16;

        /// <summary>
        /// Neurons of the hidden layer; 0 (the default) derives them from <see cref="Reduction"/>
        /// </summary>
        public int HiddenChannels { get; set; }

        /// <summary>
        /// Odd size of the spatial attention's kernel along every axis longer than one value
        /// </summary>
        public int KernelSize { get; set; } = 7;
    }

    /// <summary>
    /// The basic residual block of <see cref="ResidualBlockSettings"/> on volumes, as in 3-D ResNets for video (R3D) and
    /// medical scans: 3x3x3 convolution with the strides, batch normalization and activation, 3x3x3 convolution and batch
    /// normalization, added to the input and activated. When a stride or the number of channels changes, the input goes
    /// through a 1x1x1 convolution with the strides and batch normalization first. The convolutions have no bias. It also
    /// takes a volume one frame deep
    /// </summary>
    public class ResidualBlock3DSettings : ConvolutionalLayerSettings
    {
        public int Filters { get; set; }

        public int StrideDepth { get; set; } = 1;

        public int StrideHeight { get; set; } = 1;

        public int StrideWidth { get; set; } = 1;

        /// <summary>
        /// Sets <see cref="StrideDepth"/>, <see cref="StrideHeight"/> and <see cref="StrideWidth"/> to the same value
        /// </summary>
        public int Stride
        {
            set
            {
                StrideDepth = value;
                StrideHeight = value;
                StrideWidth = value;
            }
        }

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        /// <summary>
        /// See <see cref="ResidualBlockSettings.SqueezeExcitationReduction"/>
        /// </summary>
        public int SqueezeExcitationReduction { get; set; }
    }
}
