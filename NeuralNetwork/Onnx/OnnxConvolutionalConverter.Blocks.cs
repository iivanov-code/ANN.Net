using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Group, instance and layer normalization and squeeze-and-excitation. InstanceNormalization becomes instance
    /// normalization, or group normalization after a Reshape to [batch, groups, values] (as PyTorch exports GroupNorm
    /// before opset 18 and <see cref="OnnxExporter"/> writes it), or layer normalization of the channels on
    /// channels-last values; LayerNormalization over [channels, height, width] or over the channels of channels-last
    /// values and GroupNormalization (opsets 18 and 21) convert directly. A Mul and an Add with one value per channel
    /// (or per value, for layer normalization) right after a normalization become its scale and shift. A Mul of a value
    /// with the sigmoid of global average pooling through two 1x1 convolutions or fully connected layers is a
    /// squeeze-and-excitation layer
    /// </summary>
    internal sealed partial class OnnxConvolutionalConverter
    {
        private Dictionary<string, int> consumers;

        /// <summary>
        /// A normalization whose scale and shift a following Mul and Add with constants may change
        /// </summary>
        private interface IAffine
        {
            ActivationTypes? Activation { get; }

            /// <summary>
            /// The layer with its scale and shift multiplied by the constant; null when the constant does not fit
            /// </summary>
            LayerSpec Scaled(Constant constant);

            /// <summary>
            /// The layer with the constant added to its shift; null when it does not fit
            /// </summary>
            LayerSpec Shifted(Constant constant);
        }

        /// <summary>
        /// A constant operand of a Mul or Add, with the dimensions (without the batch) of the value it broadcasts to
        /// </summary>
        private sealed record Constant(OnnxTensor Tensor, bool ChannelsLast, int Rank, int[] ValueDims)
        {
            /// <summary>
            /// One value per channel (a single value repeated), or null
            /// </summary>
            public float[] PerChannel(int channels)
            {
                if (!Tensor.IsFloat) return null;
                if (Tensor.Length == 1) return Enumerable.Repeat(Tensor.Data[0], channels).ToArray();
                if (Tensor.Length != channels || Tensor.Rank > Rank) return null;

                // [C, 1, 1] and the like when the channels come first, [C] when they come last
                int axis = ChannelsLast ? Tensor.Rank - 1 : Tensor.Rank - Rank + 1;
                return axis >= 0 && Tensor.Shape[axis] == channels && Tensor.Shape.Count(d => d != 1) <= 1 ? Tensor.Data : null;
            }

            /// <summary>
            /// One value per value of a sample in channel-first order, or null
            /// </summary>
            public float[] PerValue()
            {
                if (!Tensor.IsFloat || ChannelsLast || Tensor.Length != ValueDims.Aggregate(1L, (a, d) => a * d) || Tensor.Rank > ValueDims.Length + 1) return null;
                int[] shape = Tensor.Shape.SkipWhile(d => d == 1).ToArray();
                return ValueDims.SkipWhile(d => d == 1).TakeLast(shape.Length).SequenceEqual(shape) ? Tensor.Data : null;
            }
        }

        private Constant ConstantOperand(OnnxNode node, Tensor x)
        {
            string name = node.Inputs.FirstOrDefault(conversion.IsConstant);
            return name == null ? null : new Constant(conversion.Constants[name], x.Layout == Layout.ChannelsLast, x.Rank, Dims(x).Skip(1).Select(d => (int)d.Value).ToArray());
        }

        /// <summary>
        /// Whether a Mul with a constant follows a normalization directly, so that it becomes the normalization's scale
        /// instead of an elementwise function
        /// </summary>
        private bool ScalesNormalization(OnnxNode node)
        {
            if (node.OpType != "Mul") return false;
            string[] runtime = node.Inputs.Where(x => x.Length > 0 && !conversion.IsConstant(x)).ToArray();
            return runtime.Length == 1 && runtime.Length < node.Inputs.Count && tensors.TryGetValue(runtime[0], out Tensor x)
                   && x.Chain?.Layer is IAffine { Activation: null } && x.Columns == null && OnlyReader(runtime[0]);
        }

        /// <summary>
        /// Whether a single node reads the value and it is no output, so that the node may change the layer that
        /// computes it (as a scale or a shift of a normalization), where an activation such as GELU reads the value
        /// several times
        /// </summary>
        private bool OnlyReader(string name)
        {
            consumers ??= model.RuntimeNodes.SelectMany(n => n.Inputs.Distinct(StringComparer.Ordinal)).Concat(model.Outputs.Select(o => o.Name))
                               .GroupBy(x => x, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
            return consumers.TryGetValue(name, out int count) && count == 1;
        }

        /// <summary>
        /// The scale of a normalization, squeeze-and-excitation, or an elementwise activation
        /// </summary>
        private Tensor Multiply(OnnxNode node, Tensor x, Tensor[] operands)
        {
            if (operands.Length == 2) return SqueezeExcitation(node, operands);

            if (x.Chain?.Layer is IAffine { Activation: null } affine && x.Columns == null && ConstantOperand(node, x) is Constant constant
                && affine.Scaled(constant) is LayerSpec scaled)
            {
                return new Tensor(new Chain(x.Chain.Previous, scaled), x.Layout, x.Rank);
            }

            ActivationTypes activation = OnnxActivations.Import(node, conversion.Constants, out string reason)
                                         ?? throw Unsupported(node, x.Chain?.Layer is IAffine ? "the constant must hold one value per channel (or per value for layer normalization)" : reason);
            return Activate(node, x, activation);
        }

        private static float Uniform(OnnxNode node, OnnxTensor tensor, string what)
        {
            if (tensor == null) return 0;
            if (tensor.Length == 0 || tensor.Data.Any(v => !v.Equals(tensor.Data[0])))
                throw Unsupported(node, $"the {what} must be the same for every position of the channels-last values");
            return tensor.Data[0];
        }

        private Tensor InstanceNormalization(OnnxNode node, Tensor x)
        {
            float epsilon = OnnxConversion.Float(node, "epsilon", 1e-5f);
            if (!(epsilon > 0)) throw Unsupported(node, "epsilon must be positive");
            OnnxTensor scale = conversion.FloatInput(node, 1, "scale") ?? throw Unsupported(node, "it needs a scale");
            OnnxTensor bias = conversion.FloatInput(node, 2, "bias") ?? throw Unsupported(node, "it needs a bias");
            Shape shape = Shape(x);

            if (x.Layout == Layout.ChannelsLast)
            {
                // [batch, positions, channels]: every position normalized over its channels
                if (x.Columns != null || DenseMode(x.Chain)) throw Unsupported(node, "the channels-last values must come from an image");
                float gamma = Uniform(node, scale, "scale"), beta = Uniform(node, bias, "bias");
                var normalization = new LayerNormalizationSpec(node.Name, shape, LayerNormalizationMode.Channels, epsilon,
                                                               Enumerable.Repeat(gamma, shape.Channels).ToArray(), Enumerable.Repeat(beta, shape.Channels).ToArray());
                return new Tensor(new Chain(x.Chain, normalization), Layout.ChannelsLast, x.Rank);
            }

            Spatial(node, x);
            if (scale.Length != shape.Channels || bias.Length != shape.Channels) throw Unsupported(node, $"the scale and bias must have {shape.Channels} values");

            // after a Reshape of [C, ...] to [G, values]: group normalization of the channels before it
            if (x.Chain?.Layer is ReshapeSpec { InputRank: >= 3 } groups && x.Rank == 3 && shape.Height == 1 && groups.Input.Channels % shape.Channels == 0
                && groups.Input.Channels != shape.Channels && !DenseMode(x.Chain.Previous))
            {
                Shape input = groups.Input;
                int perGroup = input.Channels / shape.Channels;
                float[] gamma = Enumerable.Range(0, input.Channels).Select(c => scale.Data[c / perGroup]).ToArray();
                float[] beta = Enumerable.Range(0, input.Channels).Select(c => bias.Data[c / perGroup]).ToArray();
                return new Tensor(new Chain(x.Chain.Previous, new GroupNormalizationSpec(node.Name, input, shape.Channels, epsilon, gamma, beta)), Layout.Spatial, groups.InputRank);
            }

            return Append(x, new GroupNormalizationSpec(node.Name, shape, shape.Channels, epsilon, scale.Data, bias.Data), x.Rank);
        }

        private Tensor GroupNormalization(OnnxNode node, Tensor x)
        {
            Spatial(node, x);
            Shape shape = Shape(x);
            int groups = (int)OnnxConversion.Int(node, "num_groups", 0);
            float epsilon = OnnxConversion.Float(node, "epsilon", 1e-5f);
            if (groups < 1 || shape.Channels % groups != 0) throw Unsupported(node, $"num_groups {groups} must divide the {shape.Channels} channels");
            if (!(epsilon > 0)) throw Unsupported(node, "epsilon must be positive");

            // opset 21 has a scale and bias per channel, opset 18 one per group
            int count = conversion.Opset >= 21 ? shape.Channels : groups, perGroup = shape.Channels / groups;
            OnnxTensor scale = conversion.FloatInput(node, 1, "scale") ?? throw Unsupported(node, "it needs a scale");
            OnnxTensor bias = conversion.FloatInput(node, 2, "bias") ?? throw Unsupported(node, "it needs a bias");
            if (scale.Length != count || bias.Length != count) throw Unsupported(node, $"the scale and bias must have {count} values in opset {conversion.Opset}");

            float[] gamma = Enumerable.Range(0, shape.Channels).Select(c => scale.Data[count == groups ? c / perGroup : c]).ToArray();
            float[] beta = Enumerable.Range(0, shape.Channels).Select(c => bias.Data[count == groups ? c / perGroup : c]).ToArray();
            return Append(x, new GroupNormalizationSpec(node.Name, shape, groups, epsilon, gamma, beta), x.Rank);
        }

        private Tensor LayerNormalization(OnnxNode node, Tensor x)
        {
            if (Enumerable.Range(1, Math.Max(0, node.Outputs.Count - 1)).Any(i => OnnxConversion.HasOutput(node, i)))
                throw Unsupported(node, "the mean and the inverse deviation outputs are not supported");
            float epsilon = OnnxConversion.Float(node, "epsilon", 1e-5f);
            if (!(epsilon > 0)) throw Unsupported(node, "epsilon must be positive");

            Shape shape = Shape(x);
            int axis = OnnxConversion.Axis((int)OnnxConversion.Int(node, "axis", -1), x.Rank, clamp: false);
            OnnxTensor scale = conversion.FloatInput(node, 1, "scale") ?? throw Unsupported(node, "it needs a scale");
            OnnxTensor bias = node.Inputs.Count > 2 && node.Inputs[2].Length > 0 ? conversion.FloatInput(node, 2, "bias") : null;
            var constant = new Constant(scale, x.Layout == Layout.ChannelsLast, x.Rank, Dims(x).Skip(1).Select(d => (int)d.Value).ToArray());
            Constant shift = bias == null ? null : constant with { Tensor = bias };

            if (x.Layout == Layout.ChannelsLast && x.Columns == null && axis == x.Rank - 1)
            {
                float[] gamma = constant.PerChannel(shape.Channels) ?? throw Unsupported(node, $"the scale must have {shape.Channels} values");
                float[] beta = shift == null ? new float[shape.Channels] : shift.PerChannel(shape.Channels) ?? throw Unsupported(node, $"the bias must have {shape.Channels} values");
                var normalization = new LayerNormalizationSpec(node.Name, shape, LayerNormalizationMode.Channels, epsilon, gamma, beta);
                return new Tensor(new Chain(x.Chain, normalization), Layout.ChannelsLast, x.Rank);
            }

            if (x.Layout == Layout.Spatial && axis == 1)
            {
                Spatial(node, x);
                float[] gamma = Expand(constant, shape) ?? throw Unsupported(node, "the scale must have one value per channel or per value");
                float[] beta = shift == null ? new float[shape.Size] : Expand(shift, shape) ?? throw Unsupported(node, "the bias must have one value per channel or per value");
                return Append(x, new LayerNormalizationSpec(node.Name, shape, LayerNormalizationMode.AllFeatures, epsilon, gamma, beta), x.Rank);
            }

            throw Unsupported(node, "only the normalization of all values after the batch (axis 1), or of the channels of channels-last values (the last axis), is supported");
        }

        /// <summary>
        /// The layer normalization of the channels between a Reshape that flattens the positions and the Reshape back
        /// normalizes every position alike either way, so it replaces both; null for anything else
        /// </summary>
        private static Tensor Unflattened(Tensor x, Shape image, int rank)
        {
            if (x.Layout != Layout.Spatial || x.Chain?.Layer is not LayerNormalizationSpec { Mode: LayerNormalizationMode.Channels } normalization
                || x.Chain.Previous?.Layer is not ReshapeSpec flatten || flatten.Input != image || image.Channels != normalization.Input.Channels
                || DenseMode(x.Chain.Previous.Previous))
            {
                return null;
            }

            LayerSpec moved = new LayerNormalizationSpec(normalization.Node, image, LayerNormalizationMode.Channels, normalization.Epsilon, normalization.Gamma, normalization.Beta);
            if (normalization.Activation is ActivationTypes activation) moved = moved.Activated(activation);
            return new Tensor(new Chain(x.Chain.Previous.Previous, moved), Layout.Spatial, rank);
        }

        /// <summary>
        /// One value per value of a sample from a constant with one per value or one per channel
        /// </summary>
        private static float[] Expand(Constant constant, Shape shape)
        {
            if (constant.PerValue() is float[] values) return values;
            float[] channels = constant.PerChannel(shape.Channels);
            return channels == null ? null : Enumerable.Range(0, shape.Size).Select(i => channels[i / shape.Positions]).ToArray();
        }

        /// <summary>
        /// x · sigmoid(f(GlobalAveragePool(x))) with f two 1x1 convolutions or fully connected layers
        /// </summary>
        private Tensor SqueezeExcitation(OnnxNode node, Tensor[] operands)
        {
            const string Expected = "only the product of a value with the sigmoid of its global average pooling through two 1x1 convolutions or fully connected layers "
                                    + "(squeeze-and-excitation) is supported";
            List<Chain> first = Path(operands[0].Chain), second = Path(operands[1].Chain);
            (Tensor x, Tensor gate, List<Chain> path, List<Chain> gatePath) = first.Count <= second.Count
                ? (operands[0], operands[1], first, second)
                : (operands[1], operands[0], second, first);
            if (x.Layout != Layout.Spatial || x.Columns != null || gate.Layout != Layout.Spatial || gate.Rank != x.Rank || x.Rank < 3
                || path.Where((c, i) => !ReferenceEquals(c, gatePath[i])).Any())
                throw Unsupported(node, Expected);

            Shape shape = Shape(x);
            LayerSpec[] layers = gatePath.Skip(path.Count).Select(c => c.Layer).ToArray();
            if (layers.Length == 4 && layers[3] is ReshapeSpec reshape && reshape.Output.Channels == shape.Channels && reshape.Output.Size == shape.Channels) layers = layers[..3];
            if (layers.Length != 3 || layers[0] is not GlobalPoolingSpec || layers[2].Activation != ActivationTypes.Sigmoid)
                throw Unsupported(node, Expected);

            (float[] Weights, float[] Bias)? reduce = Perceptron(layers[1], shape.Channels), expand = Perceptron(layers[2], layers[1].Output.Channels);
            if (reduce == null || expand == null || layers[2].Output.Channels != shape.Channels) throw Unsupported(node, Expected);

            var excitation = new SqueezeExcitationSpec(node.Name, shape, layers[1].Output.Channels, layers[1].Activation ?? ActivationTypes.Identity,
                                                       reduce.Value.Weights, reduce.Value.Bias, expand.Value.Weights, expand.Value.Bias);
            if (DenseMode(x.Chain)) throw Unsupported(node, "the squeeze-and-excitation follows a fully connected layer without a Reshape to an image");
            return new Tensor(new Chain(x.Chain, excitation), Layout.Spatial, x.Rank);
        }

        /// <summary>
        /// The weights, in input, output order, and the bias of a fully connected layer or a 1x1 convolution of a
        /// single position with <paramref name="inputs"/> inputs; null for other layers
        /// </summary>
        private static (float[] Weights, float[] Bias)? Perceptron(LayerSpec layer, int inputs)
        {
            int outputs = layer.Output.Channels;
            if (layer.Input.Size != inputs || layer.Output.Size != outputs) return null;
            switch (layer)
            {
                case DenseSpec dense:
                    return (dense.Weights, dense.Bias ?? new float[outputs]);

                case ConvolutionSpec convolution when convolution.Kernel.Volume == 1 && convolution.Groups == 1:
                {
                    // filter, channel order to channel, filter order
                    var weights = new float[inputs * outputs];
                    for (int j = 0; j < outputs; j++)
                    {
                        for (int c = 0; c < inputs; c++) weights[(c * outputs) + j] = convolution.Weights[(j * inputs) + c];
                    }

                    return (weights, convolution.Bias ?? new float[outputs]);
                }

                default:
                    return null;
            }
        }

        private sealed class GroupNormalizationSpec : LayerSpec, IAffine
        {
            public GroupNormalizationSpec(string node, Shape shape, int groups, float epsilon, float[] gamma, float[] beta)
                : base(node, shape, shape)
            {
                Groups = groups;
                Epsilon = epsilon;
                Gamma = gamma;
                Beta = beta;
            }

            public int Groups { get; }

            public float Epsilon { get; }

            public float[] Gamma { get; private set; }

            public float[] Beta { get; private set; }

            public override bool Activatable => true;

            public LayerSpec Scaled(Constant constant)
            {
                if (constant.PerChannel(Input.Channels) is float[] scale)
                {
                    return With<GroupNormalizationSpec>(x =>
                    {
                        x.Gamma = Gamma.Select((g, c) => g * scale[c]).ToArray();
                        x.Beta = Beta.Select((b, c) => b * scale[c]).ToArray();
                    });
                }

                // one group normalizes the whole sample: a scale per value makes it a layer normalization of all features
                if (Groups != 1 || constant.PerValue() is not float[] values) return null;
                int positions = Input.Positions;
                return new LayerNormalizationSpec(Node, Input, LayerNormalizationMode.AllFeatures, Epsilon,
                                                  values.Select((v, i) => Gamma[i / positions] * v).ToArray(), values.Select((v, i) => Beta[i / positions] * v).ToArray());
            }

            public LayerSpec Shifted(Constant constant)
            {
                if (constant.PerChannel(Input.Channels) is float[] shift) return With<GroupNormalizationSpec>(x => x.Beta = Beta.Select((b, c) => b + shift[c]).ToArray());
                if (Groups != 1 || constant.PerValue() is not float[] values) return null;
                int positions = Input.Positions;
                return new LayerNormalizationSpec(Node, Input, LayerNormalizationMode.AllFeatures, Epsilon,
                                                  values.Select((_, i) => Gamma[i / positions]).ToArray(), values.Select((v, i) => Beta[i / positions] + v).ToArray());
            }

            public override ConvolutionalLayerSettings Settings() => Groups == Input.Channels
                ? new InstanceNormalizationLayerSettings { Epsilon = Epsilon, ActivationType = ActivationType }
                : new GroupNormalizationLayerSettings { Groups = Groups, Epsilon = Epsilon, ActivationType = ActivationType };

            public override void Load(IConvolutionalLayer layer)
            {
                var normalization = (GroupNormalizationLayer)layer;
                Copy(Gamma, normalization.Gamma);
                Copy(Beta, normalization.Beta);
            }
        }

        private sealed class LayerNormalizationSpec : LayerSpec, IAffine
        {
            public LayerNormalizationSpec(string node, Shape shape, LayerNormalizationMode mode, float epsilon, float[] gamma, float[] beta)
                : base(node, shape, shape)
            {
                Mode = mode;
                Epsilon = epsilon;
                Gamma = gamma;
                Beta = beta;
            }

            public LayerNormalizationMode Mode { get; }

            public float Epsilon { get; }

            public float[] Gamma { get; private set; }

            public float[] Beta { get; private set; }

            public override bool Activatable => true;

            private float[] Fit(Constant constant) => Mode == LayerNormalizationMode.Channels ? constant.PerChannel(Input.Channels) : Expand(constant, Input);

            public LayerSpec Scaled(Constant constant)
            {
                if (Fit(constant) is not float[] scale) return null;
                return With<LayerNormalizationSpec>(x =>
                {
                    x.Gamma = Gamma.Select((g, i) => g * scale[i]).ToArray();
                    x.Beta = Beta.Select((b, i) => b * scale[i]).ToArray();
                });
            }

            public LayerSpec Shifted(Constant constant) =>
                Fit(constant) is float[] shift ? With<LayerNormalizationSpec>(x => x.Beta = Beta.Select((b, i) => b + shift[i]).ToArray()) : null;

            public override ConvolutionalLayerSettings Settings() => new LayerNormalizationLayerSettings { Mode = Mode, Epsilon = Epsilon, ActivationType = ActivationType };

            public override void Load(IConvolutionalLayer layer)
            {
                var normalization = (LayerNormalizationLayer)layer;
                Copy(Gamma, normalization.Gamma);
                Copy(Beta, normalization.Beta);
            }
        }

        private sealed class SqueezeExcitationSpec : LayerSpec
        {
            private readonly float[] reduceWeights, reduceBias, expandWeights, expandBias;

            public SqueezeExcitationSpec(string node, Shape shape, int hidden, ActivationTypes activation, float[] reduceWeights, float[] reduceBias, float[] expandWeights,
                                         float[] expandBias)
                : base(node, shape, shape)
            {
                Hidden = hidden;
                HiddenActivation = activation;
                this.reduceWeights = reduceWeights;
                this.reduceBias = reduceBias;
                this.expandWeights = expandWeights;
                this.expandBias = expandBias;
            }

            public int Hidden { get; }

            public ActivationTypes HiddenActivation { get; }

            /// <summary>
            /// The reduction that gives <see cref="Hidden"/> neurons, or null when none does
            /// </summary>
            public int? Reduction
            {
                get
                {
                    if (Input.Channels % Hidden != 0) return null;
                    int reduction = Input.Channels / Hidden;
                    return SqueezeExcitationLayer.Hidden(Input.Channels, reduction, 0) == Hidden ? reduction : null;
                }
            }

            public override ConvolutionalLayerSettings Settings() => new SqueezeExcitationLayerSettings { HiddenChannels = Hidden, ActivationType = HiddenActivation };

            public override void Load(IConvolutionalLayer layer)
            {
                var excitation = (SqueezeExcitationLayer)layer;
                Copy(reduceWeights, excitation.Reduce.Weights);
                Copy(reduceBias, excitation.Reduce.Biases);
                Copy(expandWeights, excitation.Expand.Weights);
                Copy(expandBias, excitation.Expand.Biases);
            }
        }
    }
}
