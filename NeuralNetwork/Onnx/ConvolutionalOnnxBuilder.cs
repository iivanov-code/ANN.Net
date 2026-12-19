using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX graph of a convolutional network: the flat input is reshaped to [batch, channels, height, width] (or [batch,
    /// channels, depth, height, width] for 3-D layers), then
    /// Conv, ConvTranspose, BatchNormalization, MaxPool / AveragePool / GlobalAveragePool, Resize, residual Add, Reshape, Flatten
    /// and MatMul + Add with their activations follow, and Softmax for soft-max outputs. Skip merges read the value of the
    /// layer that saved it with Concat or Add (see <see cref="EmitMerge"/>). Group, instance and layer
    /// normalization, squeeze-and-excitation and the attention layers become the operators of opset 13 that compute them
    /// (see <see cref="EmitBlock"/>). Batch normalization uses its running averages, so the
    /// model computes what the network computes when it is not training
    /// </summary>
    internal sealed partial class ConvolutionalOnnxBuilder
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
            int inputSize = network.InputSize;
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
            int rank = Flat;
            SkipPlan skips = network.Skips;
            var saved = new (string Value, int Rank)[skips.SlotCount];
            if (skips.InputSlot >= 0) saved[skips.InputSlot] = (value, rank);

            for (int l = 0; l < network.Layers.Count; l++)
            {
                IConvolutionalLayer layer = network.Layers[l];
                value = layer is SkipMergeLayer merge ? EmitMerge(merge, value, saved[merge.Slot], ref rank) : Emit(layer, value, ref rank);
                if (skips.SlotOf(l) is int slot and >= 0) saved[slot] = (value, rank);
            }

            if (rank != Flat)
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
        /// Rank of [batch, values]; images are [batch, c, h, w] (rank 4) and volumes [batch, c, d, h, w] (rank 5)
        /// </summary>
        private const int Flat = 2;

        private const int Image = 4;

        private const int Volume = 5;

        /// <summary>
        /// The values of a kernel, stride or similar along the spatial axes of a 2-D or 3-D layer
        /// </summary>
        private static long[] Axes(Triple value, bool threeDimensional) =>
            threeDimensional ? new long[] { value.Depth, value.Height, value.Width } : new long[] { value.Height, value.Width };

        /// <summary>
        /// ONNX pads: the start of every spatial axis, then the end of every one
        /// </summary>
        private static long[] Pads(Triple value, bool threeDimensional) => Axes(value, threeDimensional).Concat(Axes(value, threeDimensional)).ToArray();

        /// <summary>
        /// Operators of one layer; <paramref name="rank"/> tells whether the value is [batch, values], [batch, c, h, w] or
        /// [batch, c, d, h, w]
        /// </summary>
        private string Emit(IConvolutionalLayer layer, string value, ref int rank)
        {
            switch (layer)
            {
                case ConvolutionLayer convolution:
                    bool volume = convolution.IsThreeDimensional;
                    value = Spatial(value, layer.InputShape, volume ? Volume : Image, ref rank);
                    long[] weightShape = new long[] { convolution.OutputShape.Channels, convolution.ChannelsPerGroup }.Concat(Axes(convolution.Kernel, volume)).ToArray();
                    string weights = graph.WeightTensor("conv_weights", Floats(convolution.Weights), options.WeightPrecision, 0, weightShape);
                    string[] inputs = convolution.Biases == null
                        ? new[] { value, weights }
                        : new[] { value, weights, graph.FloatTensor("conv_biases", Floats(convolution.Biases), convolution.OutputShape.Channels) };
                    value = graph.Node("Conv", inputs, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", Axes(convolution.Kernel, volume))(w);
                        OnnxGraph.IntsAttribute("strides", Axes(convolution.Stride, volume))(w);
                        OnnxGraph.IntsAttribute("pads", Pads(convolution.Padding, volume))(w);
                        OnnxGraph.IntsAttribute("dilations", Axes(convolution.Dilation, volume))(w);
                        OnnxGraph.IntAttribute("group", convolution.Groups)(w);
                    });
                    return OnnxActivations.Apply(graph, value, convolution.ActivationType);

                case TransposedConvolutionLayer transposed:
                    bool transposedVolume = transposed.IsThreeDimensional;
                    value = Spatial(value, layer.InputShape, transposedVolume ? Volume : Image, ref rank);
                    long[] transposedShape = new long[] { transposed.InputShape.Channels, transposed.OutputShape.Channels }.Concat(Axes(transposed.Kernel, transposedVolume)).ToArray();
                    string transposedWeights = graph.WeightTensor("convt_weights", Floats(transposed.Weights), options.WeightPrecision, 0, transposedShape);
                    string[] transposedInputs = transposed.Biases == null
                        ? new[] { value, transposedWeights }
                        : new[] { value, transposedWeights, graph.FloatTensor("convt_biases", Floats(transposed.Biases), transposed.OutputShape.Channels) };
                    value = graph.Node("ConvTranspose", transposedInputs, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", Axes(transposed.Kernel, transposedVolume))(w);
                        OnnxGraph.IntsAttribute("strides", Axes(transposed.Stride, transposedVolume))(w);
                        OnnxGraph.IntsAttribute("pads", Pads(transposed.Padding, transposedVolume))(w);
                        OnnxGraph.IntsAttribute("output_padding", Axes(transposed.OutputPadding, transposedVolume))(w);
                    });
                    return OnnxActivations.Apply(graph, value, transposed.ActivationType);

                case DropoutLayer:
                    // inference passes every value unchanged
                    return value;

                case ReshapeLayer reshape:
                    rank = reshape.OutputShape.Depth > 1 ? Volume : Image;
                    return Reshape(value, reshape.OutputShape, rank);

                case PoolingLayer pooling:
                    bool pooledVolume = pooling.IsThreeDimensional;
                    value = Spatial(value, layer.InputShape, pooledVolume ? Volume : Image, ref rank);
                    return graph.Node(pooling.Type == PoolingType.Max ? "MaxPool" : "AveragePool", new[] { value }, w =>
                    {
                        OnnxGraph.IntsAttribute("kernel_shape", Axes(pooling.Size, pooledVolume))(w);
                        OnnxGraph.IntsAttribute("strides", Axes(pooling.Stride, pooledVolume))(w);
                        OnnxGraph.IntsAttribute("pads", Pads(pooling.Padding, pooledVolume))(w);
                    });

                case UpsamplingLayer upsampling:
                    bool upsampledVolume = upsampling.IsThreeDimensional;
                    value = Spatial(value, layer.InputShape, upsampledVolume ? Volume : Image, ref rank);
                    float[] factors = new float[] { 1, 1 }.Concat(Axes(upsampling.Scale, upsampledVolume).Select(x => (float)x)).ToArray();
                    string scales = graph.FloatTensor("resize_scales", factors, factors.Length);
                    return graph.Node("Resize", new[] { value, string.Empty, scales }, upsampling.Mode == UpsamplingMode.Nearest
                        ? OnnxGraph.Attributes(OnnxGraph.StringAttribute("mode", "nearest"),
                                               OnnxGraph.StringAttribute("coordinate_transformation_mode", "asymmetric"),
                                               OnnxGraph.StringAttribute("nearest_mode", "floor"))
                        : OnnxGraph.Attributes(OnnxGraph.StringAttribute("mode", "linear"),
                                               OnnxGraph.StringAttribute("coordinate_transformation_mode", "pytorch_half_pixel")));

                case BatchNormalizationLayer normalization:
                    value = Spatial(value, layer.InputShape, Natural(layer.InputShape, rank), ref rank);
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
                    value = Spatial(value, layer.InputShape, Natural(layer.InputShape, rank), ref rank);
                    return graph.Node("GlobalAveragePool", new[] { value });

                case ResidualBlockLayer residual:
                    value = Spatial(value, layer.InputShape, residual.IsThreeDimensional ? Volume : Image, ref rank);
                    string main = value, shortcut = value;
                    foreach (IConvolutionalLayer inner in residual.Main) main = Emit(inner, main, ref rank);
                    foreach (IConvolutionalLayer inner in residual.Shortcut) shortcut = Emit(inner, shortcut, ref rank);
                    return OnnxActivations.Apply(graph, graph.Node("Add", new[] { main, shortcut }), residual.ActivationType);

                case DenseLayer dense:
                    if (rank != Flat)
                    {
                        value = graph.Node("Flatten", new[] { value }, OnnxGraph.IntAttribute("axis", 1));
                        rank = Flat;
                    }

                    string denseWeights = graph.WeightTensor("dense_weights", Floats(dense.Weights), options.WeightPrecision, 1, dense.InputShape.Size, dense.OutputShape.Size);
                    value = graph.Node("MatMul", new[] { value, denseWeights });
                    value = graph.Node("Add", new[] { value, graph.FloatTensor("dense_biases", Floats(dense.Biases), dense.OutputShape.Size) });
                    return OnnxActivations.Apply(graph, value, dense.ActivationType);

                default:
                    return EmitBlock(layer, value, ref rank) ?? throw new NotSupportedException($"A {layer.GetType().Name} cannot be exported to ONNX");
            }
        }

        /// <summary>
        /// A skip merge: the saved value, brought to the rank of the current one, a Slice of its channels and of the middle
        /// of a center crop, an AveragePool for pooled alignment, then Concat along the channels or Add, and the activation
        /// </summary>
        private string EmitMerge(SkipMergeLayer merge, string value, (string Value, int Rank) saved, ref int rank)
        {
            Shape input = merge.InputShape, skipShape = merge.SkipShape;
            int needed = rank == Volume || input.Depth > 1 || skipShape.Depth > 1 ? Volume : Image;
            value = Spatial(value, input, needed, ref rank);
            string skip = saved.Rank == needed ? saved.Value : Reshape(saved.Value, skipShape, needed);
            bool volume = needed == Volume;

            var starts = new List<long>();
            var ends = new List<long>();
            var axes = new List<long>();
            if (merge.FirstChannel != 0 || merge.Channels != skipShape.Channels)
            {
                starts.Add(merge.FirstChannel);
                ends.Add(merge.FirstChannel + merge.Channels);
                axes.Add(1);
            }

            if (merge.Alignment == SkipAlignment.CenterCrop)
            {
                long[] offsets = Axes(merge.CropOffset, volume), sizes = Axes(new Triple(input.Depth, input.Height, input.Width), volume);
                long[] whole = Axes(new Triple(skipShape.Depth, skipShape.Height, skipShape.Width), volume);
                for (int a = 0; a < offsets.Length; a++)
                {
                    if (sizes[a] == whole[a]) continue;
                    starts.Add(offsets[a]);
                    ends.Add(offsets[a] + sizes[a]);
                    axes.Add(a + 2);
                }
            }

            if (axes.Count > 0)
            {
                skip = graph.Node("Slice", new[]
                {
                    skip, graph.Int64s("slice_starts", starts.ToArray()), graph.Int64s("slice_ends", ends.ToArray()), graph.Int64s("slice_axes", axes.ToArray())
                });
            }

            if (merge.Alignment == SkipAlignment.AveragePool && merge.PoolSize.Volume > 1)
            {
                skip = graph.Node("AveragePool", new[] { skip }, w =>
                {
                    OnnxGraph.IntsAttribute("kernel_shape", Axes(merge.PoolSize, volume))(w);
                    OnnxGraph.IntsAttribute("strides", Axes(merge.PoolSize, volume))(w);
                });
            }

            value = merge.Concatenate
                ? graph.Node("Concat", merge.SkipFirst ? new[] { skip, value } : new[] { value, skip }, OnnxGraph.IntAttribute("axis", 1))
                : graph.Node("Add", new[] { value, skip });
            return OnnxActivations.Apply(graph, value, merge.ActivationType);
        }

        /// <summary>
        /// The rank a layer that works on images and volumes alike keeps: the current one, or for flat values the rank of
        /// <paramref name="shape"/>
        /// </summary>
        private static int Natural(Shape shape, int rank) => rank != Flat ? rank : shape.Depth > 1 ? Volume : Image;

        /// <summary>
        /// Turns the value into [batch, channels, height, width] or [batch, channels, depth, height, width] when it does
        /// not have that rank yet, for example the flat input the first time a spatial layer needs it
        /// </summary>
        private string Spatial(string value, Shape shape, int needed, ref int rank)
        {
            if (rank == needed) return value;

            rank = needed;
            return Reshape(value, shape, needed);
        }

        private string Reshape(string value, Shape shape, int rank)
        {
            long[] dims = rank == Volume
                ? new long[] { 0, shape.Channels, shape.Depth, shape.Height, shape.Width }
                : new long[] { 0, shape.Channels, shape.Height, shape.Width };
            return graph.Node("Reshape", new[] { value, graph.Int64Tensor(rank == Volume ? "volume_shape" : "image_shape", dims, dims.Length) });
        }

        private static float[] Floats(Parameters parameters) => parameters.Values.Select(x => (float)x).ToArray();
    }
}
