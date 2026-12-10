using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Convolutional network for images of <see cref="InputChannels"/> x <see cref="InputHeight"/> x <see cref="InputWidth"/>
    /// values. Inputs are flat arrays in channel, row, column order (channel-major, as in NCHW). The layers run in order;
    /// after a dense layer only dense layers may follow, unless a <see cref="ReshapeLayerSettings"/> turns the values into
    /// an image again. A dense output layer with <see cref="OutputDimension"/> neurons comes last; with
    /// <see cref="OutputDimension"/> 0 there is none and the values of the last layer are the outputs, for example the
    /// image of a decoder made of <see cref="TransposedConvolutionLayerSettings"/>
    /// </summary>
    public class ConvolutionalNetworkSettings
    {
        public int InputChannels { get; set; } = 1;

        public int InputHeight { get; set; }

        public int InputWidth { get; set; }

        public IList<ConvolutionalLayerSettings> Layers { get; set; } = new List<ConvolutionalLayerSettings>();

        /// <summary>
        /// Neurons of the dense output layer; 0 for no output layer, so that the last layer gives the outputs
        /// </summary>
        public int OutputDimension { get; set; }

        /// <summary>
        /// Activation of the output layer; ignored when <see cref="OutputApplySoftMax"/> is set, and without an output
        /// layer, where the activation of the last layer applies
        /// </summary>
        public ActivationTypes OutputActivationType { get; set; } = ActivationTypes.Identity;

        /// <summary>
        /// Soft-max over the outputs, trained with cross entropy; otherwise the squared error is used
        /// </summary>
        public bool OutputApplySoftMax { get; set; }

        public OptimizerTypes OptimizerType { get; set; } = OptimizerTypes.Normal;

        public WeightInitType InitializationType { get; set; } = WeightInitType.Xavier;

        /// <summary>
        /// Seed of the initial weights; the same seed builds the same network. Null draws them from a shared random source
        /// </summary>
        public int? Seed { get; set; }
    }

    /// <summary>
    /// One layer of a <see cref="ConvolutionalNetworkSettings"/>
    /// </summary>
    public abstract class ConvolutionalLayerSettings
    {
    }

    /// <summary>
    /// 2-D convolution: <see cref="Filters"/> kernels of <see cref="KernelHeight"/> x <see cref="KernelWidth"/> over all
    /// input channels (of their group), moved by <see cref="Stride"/>, over the input surrounded by <see cref="Padding"/>
    /// zeros. The output is (input + 2 · padding - dilation · (kernel - 1) - 1) / stride + 1 high and wide
    /// </summary>
    public class ConvolutionLayerSettings : ConvolutionalLayerSettings
    {
        public int Filters { get; set; } = 1;

        public int KernelHeight { get; set; } = 3;

        public int KernelWidth { get; set; } = 3;

        /// <summary>
        /// Sets <see cref="KernelHeight"/> and <see cref="KernelWidth"/> to the same value
        /// </summary>
        public int KernelSize
        {
            set
            {
                KernelHeight = value;
                KernelWidth = value;
            }
        }

        public int Stride { get; set; } = 1;

        public int Padding { get; set; }

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        /// <summary>
        /// Whether every filter has a bias; convolutions followed by batch normalization usually have none
        /// </summary>
        public bool UseBias { get; set; } = true;

        /// <summary>
        /// Rows and columns between the input values a kernel reads (1 for neighbours); a 3x3 kernel with dilation 2
        /// covers 5x5 values, so stacked dilated ("atrous") convolutions see far without pooling
        /// </summary>
        public int Dilation { get; set; } = 1;

        /// <summary>
        /// The input channels and the filters are split into this many groups, and every filter reads only the channels
        /// of its group, which divides the weights and the work by the groups. It must divide both. As many groups as
        /// input channels make a depthwise convolution (one kernel per channel), which with a 1x1 convolution after it is
        /// the depthwise separable convolution of MobileNet
        /// </summary>
        public int Groups { get; set; } = 1;
    }

    /// <summary>
    /// 1-D convolution along the columns of an input one row high, as for time series and token sequences: give the
    /// network <c>InputHeight = 1</c>, the features as channels and the steps as columns. <see cref="Filters"/> kernels of
    /// <see cref="KernelSize"/> steps move by <see cref="Stride"/> over the sequence with <see cref="Padding"/> zeros at
    /// both ends
    /// </summary>
    public class Convolution1DLayerSettings : ConvolutionalLayerSettings
    {
        public int Filters { get; set; } = 1;

        public int KernelSize { get; set; } = 3;

        public int Stride { get; set; } = 1;

        public int Padding { get; set; }

        /// <summary>
        /// Steps between the values a kernel reads; see <see cref="ConvolutionLayerSettings.Dilation"/>
        /// </summary>
        public int Dilation { get; set; } = 1;

        /// <summary>
        /// See <see cref="ConvolutionLayerSettings.Groups"/>
        /// </summary>
        public int Groups { get; set; } = 1;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        public bool UseBias { get; set; } = true;
    }

    /// <summary>
    /// Max or average over windows of <see cref="Size"/> steps of an input one row high; see
    /// <see cref="Convolution1DLayerSettings"/>
    /// </summary>
    public class Pooling1DLayerSettings : ConvolutionalLayerSettings
    {
        public PoolingType Type { get; set; } = PoolingType.Max;

        public int Size { get; set; } = 2;

        /// <summary>
        /// Step between windows; 0 means <see cref="Size"/>
        /// </summary>
        public int Stride { get; set; }

        /// <summary>
        /// Steps added at both ends that windows may cover but that never count; smaller than <see cref="Size"/>
        /// </summary>
        public int Padding { get; set; }
    }

    /// <summary>
    /// Enlarges every channel <see cref="ScaleHeight"/> times in height and <see cref="ScaleWidth"/> times in width,
    /// without weights, as in U-Nets and decoders; a convolution after it learns what a transposed convolution would,
    /// without its checkerboard patterns
    /// </summary>
    public class UpsamplingLayerSettings : ConvolutionalLayerSettings
    {
        public int ScaleHeight { get; set; } = 2;

        public int ScaleWidth { get; set; } = 2;

        /// <summary>
        /// Sets <see cref="ScaleHeight"/> and <see cref="ScaleWidth"/> to the same value
        /// </summary>
        public int Scale
        {
            set
            {
                ScaleHeight = value;
                ScaleWidth = value;
            }
        }

        public UpsamplingMode Mode { get; set; } = UpsamplingMode.Nearest;
    }

    /// <summary>
    /// 2-D transposed convolution ("deconvolution"), which enlarges an image, as in the decoders of autoencoders and the
    /// generators of GANs: every input value adds its kernel, scaled by the value, to the output, at positions
    /// <see cref="Stride"/> apart. The output is (input - 1) · stride - 2 · padding + kernel + output padding high and
    /// wide, as in PyTorch's ConvTranspose2d; for example kernel 4, stride 2 and padding 1 double the size. Its weights
    /// are in input channel, filter, kernel row, kernel column order, so it computes the input gradient of a
    /// convolution with the same weights, kernel, stride and padding
    /// </summary>
    public class TransposedConvolutionLayerSettings : ConvolutionalLayerSettings
    {
        /// <summary>
        /// Channels of the output
        /// </summary>
        public int Filters { get; set; } = 1;

        public int KernelHeight { get; set; } = 3;

        public int KernelWidth { get; set; } = 3;

        /// <summary>
        /// Sets <see cref="KernelHeight"/> and <see cref="KernelWidth"/> to the same value
        /// </summary>
        public int KernelSize
        {
            set
            {
                KernelHeight = value;
                KernelWidth = value;
            }
        }

        public int Stride { get; set; } = 1;

        /// <summary>
        /// Rows and columns removed from every border of the output; smaller than the kernel
        /// </summary>
        public int Padding { get; set; }

        /// <summary>
        /// Rows and columns added at the bottom and right of the output, to reach sizes a stride above 1 skips; smaller
        /// than the stride
        /// </summary>
        public int OutputPadding { get; set; }

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        public bool UseBias { get; set; } = true;
    }

    /// <summary>
    /// Gives the values of the previous layer the shape <see cref="Channels"/> x <see cref="Height"/> x <see cref="Width"/>
    /// without changing them, for example to turn the output of a dense layer into an image for convolutions and
    /// transposed convolutions. The previous layer must give exactly that many values
    /// </summary>
    public class ReshapeLayerSettings : ConvolutionalLayerSettings
    {
        public ReshapeLayerSettings()
        {
        }

        public ReshapeLayerSettings(int channels, int height, int width)
        {
            Channels = channels;
            Height = height;
            Width = width;
        }

        public int Channels { get; set; }

        public int Height { get; set; }

        public int Width { get; set; }
    }

    /// <summary>
    /// Max or average over windows of <see cref="Size"/> x <see cref="Size"/> of every channel
    /// </summary>
    public class PoolingLayerSettings : ConvolutionalLayerSettings
    {
        public PoolingType Type { get; set; } = PoolingType.Max;

        public int Size { get; set; } = 2;

        /// <summary>
        /// Step between windows; 0 means <see cref="Size"/> (windows side by side)
        /// </summary>
        public int Stride { get; set; }

        /// <summary>
        /// Positions added around the input that windows may cover but that never count: max pooling ignores them and
        /// average pooling divides by the real positions only. Must be smaller than <see cref="Size"/>
        /// </summary>
        public int Padding { get; set; }
    }

    /// <summary>
    /// Batch normalization of every channel followed by an activation: values are normalized with the mean and variance
    /// of the channel, then scaled and shifted by a learned gamma and beta. While the network is training the statistics
    /// of the current image are used and running averages are updated; otherwise the running averages are used
    /// </summary>
    public class BatchNormalizationLayerSettings : ConvolutionalLayerSettings
    {
        public ActivationTypes ActivationType { get; set; } = ActivationTypes.Identity;

        /// <summary>
        /// Weight of the newest statistics in the running averages
        /// </summary>
        public float Momentum { get; set; } = 0.1f;

        public float Epsilon { get; set; } = 1e-5f;
    }

    /// <summary>
    /// Average of every channel: channels x height x width become channels x 1 x 1
    /// </summary>
    public class GlobalAveragePoolingLayerSettings : ConvolutionalLayerSettings
    {
    }

    /// <summary>
    /// Residual block of ResNet-18/34 ("basic block"): 3x3 convolution with <see cref="Stride"/>, batch normalization
    /// and activation, 3x3 convolution and batch normalization, added to the input and activated. When the stride or the
    /// number of channels changes, the input goes through a 1x1 convolution with batch normalization first. The
    /// convolutions have no bias
    /// </summary>
    public class ResidualBlockSettings : ConvolutionalLayerSettings
    {
        public int Filters { get; set; }

        public int Stride { get; set; } = 1;

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;
    }

    /// <summary>
    /// Fully connected layer over all values of the previous layer
    /// </summary>
    public class DenseLayerSettings : ConvolutionalLayerSettings
    {
        public int NeuronsCount { get; set; }

        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;
    }

    /// <summary>
    /// Inverted dropout: in training every value is set to 0 with probability <see cref="Rate"/> and the others are
    /// scaled by 1 / (1 - rate); outside training (<c>IConvolutionalNetwork.Training</c> false) the values pass unchanged.
    /// It may follow any layer, after convolutions as well as between dense layers
    /// </summary>
    public class DropoutLayerSettings : ConvolutionalLayerSettings
    {
        public DropoutLayerSettings()
        {
        }

        public DropoutLayerSettings(float rate)
        {
            Rate = rate;
        }

        /// <summary>
        /// Probability of dropping a value, in [0, 1)
        /// </summary>
        public float Rate { get; set; } = 0.5f;
    }
}
