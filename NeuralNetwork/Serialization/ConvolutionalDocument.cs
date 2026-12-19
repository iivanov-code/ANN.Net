using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Serialization
{
    internal sealed class ConvolutionalDocument
    {
        public int InputChannels { get; set; }

        /// <summary>
        /// Frames of a volume; null for images (one frame)
        /// </summary>
        public int? InputDepth { get; set; }

        public int InputHeight { get; set; }

        public int InputWidth { get; set; }

        public int OutputDimension { get; set; }

        public bool OutputApplySoftMax { get; set; }

        public ActivationTypes OutputActivationType { get; set; }

        public OptimizerTypes OptimizerType { get; set; }

        /// <summary>
        /// Whether batch normalization uses the statistics of the current image (training) or its running averages
        /// </summary>
        public bool Training { get; set; } = true;

        /// <summary>
        /// Every layer in order; the last one is the dense output layer unless <see cref="OutputDimension"/> is 0
        /// </summary>
        public List<ConvolutionalLayerDocument> Layers { get; set; } = new List<ConvolutionalLayerDocument>();

        /// <summary>
        /// Names of the frozen tensors; null when every tensor trains
        /// </summary>
        public List<string> FrozenTensors { get; set; }

        /// <summary>
        /// The LoRA adapters of the dense layers, or null
        /// </summary>
        public ANN.Net.Abstractions.Settings.LoraSettings Lora { get; set; }

        /// <summary>
        /// A and B of every adapted dense layer, in layer order
        /// </summary>
        public List<ParametersDocument> LoraTensors { get; set; }

        /// <summary>
        /// Name under which the input is kept for skip merges, or null
        /// </summary>
        public string SaveInputAs { get; set; }
    }

    internal enum ConvolutionalLayerType
    {
        Convolution = 0,
        Pooling = 1,
        Dense = 2,
        BatchNormalization = 3,
        GlobalAveragePooling = 4,
        Residual = 5,
        TransposedConvolution = 6,
        Reshape = 7,
        Dropout = 8,
        Convolution1D = 9,
        Pooling1D = 10,
        Upsampling = 11,
        Convolution3D = 12,
        Pooling3D = 13,
        TransposedConvolution3D = 14,
        Upsampling3D = 15,
        GroupNormalization = 16,
        LayerNormalization = 17,
        SqueezeExcitation = 18,
        SelfAttention = 19,
        ConvolutionalBlockAttention = 20,
        Residual3D = 21,
        ConcatenateSkip = 22,
        AddSkip = 23
    }

    internal sealed class ConvolutionalLayerDocument
    {
        public ConvolutionalLayerType Type { get; set; }

        public ActivationTypes? Activation { get; set; }

        /// <summary>
        /// Name under which the output of the layer is kept for skip merges, or null
        /// </summary>
        public string SaveAs { get; set; }

        // skip merges
        /// <summary>
        /// Name of the saved values a skip merge reads
        /// </summary>
        public string From { get; set; }

        public SkipAlignment? Alignment { get; set; }

        /// <summary>
        /// First merged channel of the saved values; the number of merged channels is <see cref="Channels"/>
        /// </summary>
        public int? FirstChannel { get; set; }

        /// <summary>
        /// Whether a concatenation puts the saved channels first
        /// </summary>
        public bool? SkipFirst { get; set; }

        // convolution
        public int? Filters { get; set; }

        public int? KernelHeight { get; set; }

        public int? KernelWidth { get; set; }

        public int? Padding { get; set; }

        public bool? UseBias { get; set; }

        public int? Dilation { get; set; }

        public int? Groups { get; set; }

        // upsampling
        public int? ScaleHeight { get; set; }

        public int? ScaleWidth { get; set; }

        public UpsamplingMode? Mode { get; set; }

        // transposed convolution
        public int? OutputPadding { get; set; }

        // 3-D layers: one value per axis in depth, height, width order
        /// <summary>
        /// Kernel of a 3-D convolution or transposed convolution; window of 3-D pooling
        /// </summary>
        public int[] Kernel { get; set; }

        public int[] Strides { get; set; }

        public int[] Pads { get; set; }

        public int[] Dilations { get; set; }

        public int[] OutputPaddings { get; set; }

        public int[] Scales { get; set; }

        // reshape
        public int? Channels { get; set; }

        /// <summary>
        /// Frames of a reshape to a volume; null for an image
        /// </summary>
        public int? Depth { get; set; }

        public int? Height { get; set; }

        public int? Width { get; set; }

        // convolution and pooling
        public int? Stride { get; set; }

        // pooling
        public PoolingType? Pooling { get; set; }

        public int? Size { get; set; }

        // dense
        public int? NeuronsCount { get; set; }

        // dropout
        public float? Rate { get; set; }

        /// <summary>
        /// Seed of the dropout masks
        /// </summary>
        public ulong? Seed { get; set; }

        /// <summary>
        /// Training propagations of the dropout so far, which pick the next mask; null for none
        /// </summary>
        public ulong? Position { get; set; }

        /// <summary>
        /// Positions of the dropout's training replicas of mini-batches, by replica; null before the first batch
        /// </summary>
        public List<ulong> Replicas { get; set; }

        /// <summary>
        /// Convolution and dense weights; the gamma of batch normalization
        /// </summary>
        public ParametersDocument Weights { get; set; }

        /// <summary>
        /// Convolution and dense biases (none for a convolution without bias); the beta of batch normalization
        /// </summary>
        public ParametersDocument Biases { get; set; }

        // batch normalization
        public float? Momentum { get; set; }

        public float? Epsilon { get; set; }

        public float[] RunningMean { get; set; }

        public float[] RunningVariance { get; set; }

        // residual block
        public List<ConvolutionalLayerDocument> Main { get; set; }

        public List<ConvolutionalLayerDocument> Shortcut { get; set; }

        // normalization, attention and squeeze-and-excitation blocks
        /// <summary>
        /// What a layer normalization normalizes over
        /// </summary>
        public LayerNormalizationMode? Normalization { get; set; }

        /// <summary>
        /// Reduction of the squeeze-and-excitation layer of a residual block
        /// </summary>
        public int? Reduction { get; set; }

        /// <summary>
        /// Attention heads of a self-attention layer
        /// </summary>
        public int? Heads { get; set; }

        /// <summary>
        /// Whether a self-attention layer adds its input
        /// </summary>
        public bool? Residual { get; set; }

        /// <summary>
        /// Further weight arrays of a layer with more than weights and biases, in the layer's order
        /// </summary>
        public List<ParametersDocument> Tensors { get; set; }
    }

    internal sealed class ParametersDocument
    {
        public float[] Values { get; set; }

        /// <summary>
        /// Learning rate of the layer's optimizer
        /// </summary>
        public float? LearningRate { get; set; }

        /// <summary>
        /// Decoupled weight decay of the layer's optimizer, when it is not the default of its type
        /// </summary>
        public float? WeightDecay { get; set; }

        /// <summary>
        /// Lookahead of the layer's optimizer, when it has it
        /// </summary>
        public LookaheadDocument Lookahead { get; set; }

        /// <summary>
        /// What the layer's optimizer remembers between steps, when the file is a checkpoint
        /// </summary>
        public Optimizers.OptimizerState State { get; set; }

        /// <summary>
        /// One rate per value, written by versions that had one optimizer per value; read only, and all must be equal
        /// </summary>
        public float[] LearningRates { get; set; }
    }
}
