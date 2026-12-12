using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX graph of a convolutional network: the flat input is reshaped to [batch, channels, height, width], then
    /// Conv, ConvTranspose, BatchNormalization, MaxPool / AveragePool / GlobalAveragePool, Resize, residual Add, Reshape, Flatten
    /// and MatMul + Add with their activations follow, and Softmax for soft-max outputs. Batch normalization uses its running averages, so the
    /// model computes what the network computes when it is not training
    /// </summary>
    internal sealed class ConvolutionalOnnxBuilder
    {
        private readonly ConvolutionalNetwork network;
        private readonly OnnxExportOptions options;
        private readonly OnnxGraph graph;

        public ConvolutionalOnnxBuilder(ConvolutionalNetwork network, OnnxExportOptions options)
            : this(network, options, new OnnxGraph())
        {
        }

        /// <summary>
        /// A builder that adds the operators of the network to <paramref name="graph"/>, for a network inside another one
        /// </summary>
        public ConvolutionalOnnxBuilder(ConvolutionalNetwork network, OnnxExportOptions options, OnnxGraph graph)
        {
            this.network = network;
            this.options = options;
            this.graph = graph;
        }

        public byte[] Build()
        {
            int inputSize = network.InputChannels * network.InputHeight * network.InputWidth;
            graph.Node("Identity", new[] { Emit(options.InputName) }, output: options.OutputName);
            return graph.ToModel(options.GraphName, options.InputName, inputSize, options.OutputName, network.OutputDimension,
                                 "Exported from an ANN.Net convolutional network");
        }

        /// <summary>
        /// Adds the operators that compute the network's [batch, outputs] from <paramref name="value"/>, its flat
        /// [batch, inputs]; returns the outputs
        /// </summary>
        public string Emit(string value)
        {
            bool flat = true;

            foreach (IConvolutionalLayer layer in network.Layers)
            {
                value = Emit(layer, value, ref flat);
            }

            if (!flat)
            {
                // a network without a dense output layer gives the values of its last layer
                value = graph.Node("Flatten", new[] { value }, OnnxGraph.IntAttribute("axis", 1));
            }

            if (network.OutputApplySoftMax)
            {
                value = graph.Node("Softmax", new[] { value }, OnnxGraph.IntAttribute("axis", 1));
            }

            return value;
        }

        /// <summary>
        /// Operators of one layer; <paramref name="flat"/> tells whether the value is [batch, values] or [batch, c, h, w]
        /// </summary>
        private string Emit(IConvolutionalLayer layer, string value, ref bool flat)
        {
            switch (layer)
            {
                case ConvolutionLayer convolution:
                    value = Spatial(value, layer.InputShape, ref flat);
                    string weights = graph.WeightTensor("conv_weights", Floats(convolution.Weights), options.WeightPrecision, 0,
                                                       convolution.OutputShape.Channels, convolution.ChannelsPerGroup, convolution.KernelHeight, convolution.KernelWidth);
                    string[] inputs = convolution.Biases == null
                        ? new[] { value, weights }
                        : new[] { value, weights, graph.FloatTensor("conv_biases", Floats(convolution.Biases), convolution.OutputShape.Channels) };
                    value = graph.Node("Conv", inputs, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", convolution.KernelHeight, convolution.KernelWidth)(w);
                        OnnxGraph.IntsAttribute("strides", convolution.Stride.Height, convolution.Stride.Width)(w);
                        OnnxGraph.IntsAttribute("pads", convolution.Padding.Height, convolution.Padding.Width, convolution.Padding.Height, convolution.Padding.Width)(w);
                        OnnxGraph.IntsAttribute("dilations", convolution.Dilation.Height, convolution.Dilation.Width)(w);
                        OnnxGraph.IntAttribute("group", convolution.Groups)(w);
                    });
                    return OnnxActivations.Apply(graph, value, convolution.ActivationType);

                case TransposedConvolutionLayer transposed:
                    value = Spatial(value, layer.InputShape, ref flat);
                    string transposedWeights = graph.WeightTensor("convt_weights", Floats(transposed.Weights), options.WeightPrecision, 0,
                                                                  transposed.InputShape.Channels, transposed.OutputShape.Channels, transposed.KernelHeight, transposed.KernelWidth);
                    string[] transposedInputs = transposed.Biases == null
                        ? new[] { value, transposedWeights }
                        : new[] { value, transposedWeights, graph.FloatTensor("convt_biases", Floats(transposed.Biases), transposed.OutputShape.Channels) };
                    value = graph.Node("ConvTranspose", transposedInputs, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", transposed.KernelHeight, transposed.KernelWidth)(w);
                        OnnxGraph.IntsAttribute("strides", transposed.Stride, transposed.Stride)(w);
                        OnnxGraph.IntsAttribute("pads", transposed.Padding, transposed.Padding, transposed.Padding, transposed.Padding)(w);
                        OnnxGraph.IntsAttribute("output_padding", transposed.OutputPadding, transposed.OutputPadding)(w);
                    });
                    return OnnxActivations.Apply(graph, value, transposed.ActivationType);

                case DropoutLayer:
                    // inference passes every value unchanged
                    return value;

                case ReshapeLayer reshape:
                    flat = false;
                    return Reshape(value, reshape.OutputShape);

                case PoolingLayer pooling:
                    value = Spatial(value, layer.InputShape, ref flat);
                    return graph.Node(pooling.Type == PoolingType.Max ? "MaxPool" : "AveragePool", new[] { value }, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", pooling.Size.Height, pooling.Size.Width)(w);
                        OnnxGraph.IntsAttribute("strides", pooling.Stride.Height, pooling.Stride.Width)(w);
                        OnnxGraph.IntsAttribute("pads", pooling.Padding.Height, pooling.Padding.Width, pooling.Padding.Height, pooling.Padding.Width)(w);
                    });

                case UpsamplingLayer upsampling:
                    value = Spatial(value, layer.InputShape, ref flat);
                    string scales = graph.FloatTensor("resize_scales", new float[] { 1, 1, upsampling.Scale.Height, upsampling.Scale.Width }, 4);
                    return graph.Node("Resize", new[] { value, string.Empty, scales }, upsampling.Mode == UpsamplingMode.Nearest
                        ? OnnxGraph.Attributes(OnnxGraph.StringAttribute("mode", "nearest"),
                                               OnnxGraph.StringAttribute("coordinate_transformation_mode", "asymmetric"),
                                               OnnxGraph.StringAttribute("nearest_mode", "floor"))
                        : OnnxGraph.Attributes(OnnxGraph.StringAttribute("mode", "linear"),
                                               OnnxGraph.StringAttribute("coordinate_transformation_mode", "pytorch_half_pixel")));

                case BatchNormalizationLayer normalization:
                    value = Spatial(value, layer.InputShape, ref flat);
                    int channels = normalization.InputShape.Channels;
                    value = graph.Node("BatchNormalization", new[]
                    {
                        value,
                        graph.FloatTensor("bn_scale", Floats(normalization.Gamma), channels),
                        graph.FloatTensor("bn_bias", Floats(normalization.Beta), channels),
                        graph.FloatTensor("bn_mean", normalization.RunningMean.Select(x => (float)x).ToArray(), channels),
                        graph.FloatTensor("bn_variance", normalization.RunningVariance.Select(x => (float)x).ToArray(), channels)
                    }, OnnxGraph.FloatAttribute("epsilon", normalization.Epsilon));
                    return OnnxActivations.Apply(graph, value, normalization.ActivationType);

                case GlobalAveragePoolingLayer:
                    value = Spatial(value, layer.InputShape, ref flat);
                    return graph.Node("GlobalAveragePool", new[] { value });

                case ResidualBlockLayer residual:
                    value = Spatial(value, layer.InputShape, ref flat);
                    string main = value, shortcut = value;
                    foreach (IConvolutionalLayer inner in residual.Main) main = Emit(inner, main, ref flat);
                    foreach (IConvolutionalLayer inner in residual.Shortcut) shortcut = Emit(inner, shortcut, ref flat);
                    return OnnxActivations.Apply(graph, graph.Node("Add", new[] { main, shortcut }), residual.ActivationType);

                case DenseLayer dense:
                    if (!flat)
                    {
                        value = graph.Node("Flatten", new[] { value }, OnnxGraph.IntAttribute("axis", 1));
                        flat = true;
                    }

                    string denseWeights = graph.WeightTensor("dense_weights", Floats(dense.Weights), options.WeightPrecision, 1, dense.InputShape.Size, dense.OutputShape.Size);
                    value = graph.Node("MatMul", new[] { value, denseWeights });
                    value = graph.Node("Add", new[] { value, graph.FloatTensor("dense_biases", Floats(dense.Biases), dense.OutputShape.Size) });
                    return OnnxActivations.Apply(graph, value, dense.ActivationType);

                default:
                    throw new NotSupportedException($"A {layer.GetType().Name} cannot be exported to ONNX");
            }
        }

        /// <summary>
        /// Turns the flat input into [batch, channels, height, width] the first time a spatial layer needs it
        /// </summary>
        private string Spatial(string value, Shape shape, ref bool flat)
        {
            if (!flat) return value;

            flat = false;
            return Reshape(value, shape);
        }

        private string Reshape(string value, Shape shape)
        {
            string dims = graph.Int64Tensor("image_shape", new long[] { 0, shape.Channels, shape.Height, shape.Width }, 4);
            return graph.Node("Reshape", new[] { value, dims });
        }

        private static float[] Floats(Parameters parameters) => parameters.Values.Select(x => (float)x).ToArray();
    }
}
