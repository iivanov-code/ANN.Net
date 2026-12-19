using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Turns an imported convolutional network in NCHW layout (or NCL for 1-D convolutions, NCDHW for 3-D ones) into a trainable
    /// <see cref="ConvolutionalNetwork"/>. Every value of the graph is a chain of layers from the input; a residual Add
    /// joins two chains that share their start, and becomes a residual block when the two branches are what
    /// <see cref="ResidualBlockLayer"/> computes, or a skip merge when one value comes before the other on its chain, as a
    /// Concat of channels does (see <see cref="SkipMerge"/>). The network is built from settings, so it saves and loads like any
    /// other, and the weights are copied in afterwards
    /// </summary>
    internal sealed partial class OnnxConvolutionalConverter
    {
        private const string Target = "a convolutional network";

        /// <summary>
        /// The epsilon of the batch normalizations inside <see cref="ResidualBlockLayer"/>
        /// </summary>
        private const float ResidualEpsilon = 1e-5f;

        private const int BatchSymbol = 1;

        private readonly OnnxModel model;
        private readonly OnnxConversion conversion;
        private readonly Dictionary<string, Tensor> tensors = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        private readonly Dictionary<string, Expression> expressions = new Dictionary<string, Expression>(StringComparer.Ordinal);
        private readonly Dim batch;
        private Shape inputShape;
        private bool inputFixed;

        private OnnxConvolutionalConverter(OnnxModel model)
        {
            this.model = model;
            conversion = new OnnxConversion(model, Unsupported);
            if (model.Inputs.Count != 1 || model.Outputs.Count != 1)
                throw new NotSupportedException("Only models with one input and one output convert to convolutional networks");

            OnnxValueInfo input = model.Inputs[0];
            IReadOnlyList<int> dims = input.Dimensions;
            if (!input.IsFloat || dims == null || dims.Count < 2 || dims.Count > 5 || dims.Skip(1).Any(x => x < 1))
                throw new NotSupportedException("The input must be a float tensor of shape [batch, channels, height, width], [batch, channels, depth, height, width], "
                                              + "[batch, channels, length] or [batch, features] with fixed sizes after the batch");

            batch = dims[0] > 0 ? Dim.Of(dims[0]) : new Dim(-1, BatchSymbol);
            switch (dims.Count)
            {
                case 5:
                    inputShape = new Shape(dims[1], dims[2], dims[3], dims[4]);
                    inputFixed = true;
                    tensors[input.Name] = new Tensor(null, Layout.Spatial, 5);
                    break;
                case 4:
                    inputShape = new Shape(dims[1], dims[2], dims[3]);
                    inputFixed = true;
                    tensors[input.Name] = new Tensor(null, Layout.Spatial, 4);
                    break;
                case 3:
                    inputShape = new Shape(dims[1], 1, dims[2]);
                    inputFixed = true;
                    tensors[input.Name] = new Tensor(null, Layout.Spatial, 3);
                    break;
                default:
                    // a flat input takes its image shape from the first Reshape, as in the models OnnxExporter writes
                    inputShape = new Shape(dims[1], 1, 1);
                    tensors[input.Name] = new Tensor(null, Layout.Flat, 2);
                    break;
            }
        }

        private enum Layout
        {
            /// <summary>
            /// [batch, channels, height, width], or [batch, channels, length] for rank 3 and [batch, channels, depth,
            /// height, width] for rank 5
            /// </summary>
            Spatial,

            /// <summary>
            /// [batch, values] in channel, row, column order, or in the order of <see cref="Tensor.Columns"/>
            /// </summary>
            Flat,

            /// <summary>
            /// [batch, height, width, channels], or [batch, length, channels]: only a flattening may follow
            /// </summary>
            ChannelsLast
        }

        public static ConvolutionalNetwork Convert(OnnxModel model, OptimizerTypes optimizer, LossFunctionTypes? lossType)
        {
            return new OnnxConvolutionalConverter(model).Build(optimizer, lossType);
        }

        private ConvolutionalNetwork Build(OptimizerTypes optimizer, LossFunctionTypes? lossType)
        {
            foreach (OnnxNode node in model.RuntimeNodes)
            {
                if (node.OpType == "Shape")
                {
                    conversion.SetShape(node, Dims(Operand(node, 0)));
                    continue;
                }

                if (conversion.TryRunShapeNode(node) || TryElementwise(node)) continue;

                Tensor[] operands = node.Inputs.Where(x => x.Length > 0 && !conversion.IsConstant(x) && !conversion.IsShape(x)).Select(x => Value(node, x)).ToArray();
                if (operands.Length == 0) throw Unsupported(node, "it reads no value of the network");
                if (operands.Any(x => x.SoftMax) && node.OpType != "Identity") throw Unsupported(node, "nothing but Identity can follow the soft-max");

                tensors[node.Outputs[0]] = Run(node, operands);
            }

            string outputName = model.Outputs[0].Name;
            if (!tensors.ContainsKey(outputName) && !expressions.ContainsKey(outputName))
                throw new NotSupportedException($"The output {outputName} is not computed from the input");
            Tensor output = Value(null, outputName);
            if (output.Layout == Layout.ChannelsLast || output.Columns != null)
                throw new NotSupportedException("The output is in channels-last order; the network gives its values in channel, row, column order");
            if (output.Chain == null) throw new NotSupportedException("The model has no layer");

            List<Chain> path = Path(output.Chain);
            LayerSpec[] specs = path.Select(x => x.Layer).ToArray();
            foreach (LayerSpec spec in specs) spec.Validate();
            (string[] saveAs, string saveInputAs) = SkipNames(path);

            LossFunctionTypes loss = output.SoftMax ? LossFunctionTypes.CrossEntropy : LossFunctionTypes.Squared;
            if (lossType.HasValue && lossType.Value != loss)
            {
                throw new ArgumentException($"Convolutional networks train soft-max outputs with {LossFunctionTypes.CrossEntropy} and other outputs with {LossFunctionTypes.Squared}; "
                                          + $"this model {(output.SoftMax ? "ends" : "does not end")} with a soft-max, so its loss is {loss}, not {lossType.Value}", nameof(lossType));
            }

            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = inputShape.Channels,
                InputDepth = inputShape.Depth,
                InputHeight = inputShape.Height,
                InputWidth = inputShape.Width,
                OutputDimension = 0,
                OutputApplySoftMax = output.SoftMax,
                OptimizerType = optimizer,
                Seed = 0,
                SaveInputAs = saveInputAs
            };
            for (int i = 0; i < specs.Length; i++)
            {
                ConvolutionalLayerSettings layer = specs[i].Settings();
                layer.SaveAs = saveAs[i];
                settings.Layers.Add(layer);
            }

            ConvolutionalNetwork network;
            try
            {
                network = new ConvolutionalNetwork(settings);
            }
            catch (ArgumentException exception)
            {
                throw new NotSupportedException($"The layers of the model do not form a convolutional network: {exception.Message}", exception);
            }

            for (int i = 0; i < specs.Length; i++)
            {
                if (network.Layers[i].OutputShape != specs[i].Output)
                    throw new InvalidOperationException($"The layer of {specs[i].Node} gives {network.Layers[i].OutputShape} instead of {specs[i].Output}");
                specs[i].Load(network.Layers[i]);
            }

            // batch normalization uses its running averages and dropout passes everything, as in the model
            network.Training = false;
            return network;
        }

        private Tensor Value(OnnxNode node, string name)
        {
            if (tensors.TryGetValue(name, out Tensor tensor)) return tensor;
            if (!expressions.TryGetValue(name, out Expression expression)) throw Unsupported(node, $"it reads {name}, which is not computed from the input");

            // the elementwise nodes end here: they become the activation of the layer they started from
            tensor = Materialize(expression);
            tensors[name] = tensor;
            return tensor;
        }

        /// <summary>
        /// Follows an elementwise node as a function of the value its runtime inputs start from, unless it adds a bias
        /// to that value or joins two branches
        /// </summary>
        private bool TryElementwise(OnnxNode node)
        {
            if (!OnnxElementwise.IsElementwise(node.OpType) || Enumerable.Range(1, Math.Max(0, node.Outputs.Count - 1)).Any(i => OnnxConversion.HasOutput(node, i))) return false;
            if (ScalesNormalization(node)) return false;

            Tensor start = null;
            bool composed = false;
            int runtime = 0;
            var functions = new Func<double, double>[node.Inputs.Count];
            for (int i = 0; i < node.Inputs.Count; i++)
            {
                string name = node.Inputs[i];
                if (name.Length == 0 || conversion.IsConstant(name)) continue;

                Tensor from;
                if (expressions.TryGetValue(name, out Expression expression))
                {
                    (from, functions[i]) = (expression.Start, expression.Function);
                    composed = true;
                }
                else if (tensors.TryGetValue(name, out from))
                {
                    functions[i] = v => v;
                }
                else
                {
                    return false;
                }

                if (start != null && !ReferenceEquals(start, from)) return false;
                start = from;
                runtime++;
            }

            if (start == null || start.SoftMax || (node.OpType == "Add" && runtime == 1 && !composed)) return false;
            Func<double, double> function = OnnxElementwise.Compose(node, functions, conversion.Constants, out _);
            if (function == null) return false;

            bool single = runtime == 1 && !composed && functions[0] != null;
            expressions[node.Outputs[0]] = new Expression(start, function, single ? node : null, node);
            return true;
        }

        private Tensor Materialize(Expression expression)
        {
            string reason = null;
            ActivationTypes? activation = expression.Single != null ? OnnxActivations.Import(expression.Single, conversion.Constants, out reason) : null;
            activation ??= OnnxElementwise.Match(expression.Function);
            if (activation == null)
                throw Unsupported(expression.Last, reason ?? "the elementwise function that ends here is no activation of ANN.Net");

            return activation == ActivationTypes.Identity ? expression.Start : Activate(expression.Last, expression.Start, activation.Value);
        }

        /// <summary>
        /// The value of input <paramref name="index"/>, which must be computed from the input of the network
        /// </summary>
        private Tensor Operand(OnnxNode node, int index)
        {
            if (node.Inputs.Count <= index || node.Inputs[index].Length == 0 || conversion.IsConstant(node.Inputs[index]))
                throw Unsupported(node, $"input {index} must be computed from the input of the network");
            return Value(node, node.Inputs[index]);
        }

        private Tensor Run(OnnxNode node, Tensor[] operands)
        {
            Tensor x = node.OpType is "Add" or "Mul" or "Concat" ? operands[0] : Operand(node, 0);
            switch (node.OpType)
            {
                case "Identity":
                    return x;
                case "Dropout":
                    return Dropout(node, x);
                case "Conv":
                    return Convolution(node, Spatial(node, x));
                case "ConvTranspose":
                    return TransposedConvolution(node, Spatial(node, x));
                case "BatchNormalization":
                    return BatchNormalization(node, x);
                case "MaxPool":
                case "AveragePool":
                    return Pooling(node, Spatial(node, x));
                case "GlobalAveragePool":
                    Spatial(node, x);
                    return Append(x, new GlobalPoolingSpec(node.Name, Shape(x)), x.Rank);
                case "GlobalMaxPool":
                    return GlobalMaxPooling(node, Spatial(node, x), x.Rank);
                case "ReduceMean":
                case "ReduceMax":
                    return Reduce(node, Spatial(node, x));
                case "Resize":
                case "Upsample":
                    return Upsampling(node, Spatial(node, x));
                case "Flatten":
                    if (OnnxConversion.Axis((int)OnnxConversion.Int(node, "axis", 1), x.Rank, clamp: false) != 1)
                        throw Unsupported(node, "only Flatten with axis 1 keeps the batch");
                    return Reshape(node, x, new[] { batch, Dim.Of(-1) });
                case "Reshape":
                    return Reshape(node, x, conversion.ReshapeTarget(node, Dims(x)));
                case "Squeeze":
                case "Unsqueeze":
                    return Reshape(node, x, Squeezed(node, x));
                case "Transpose":
                    return Transpose(node, x);
                case "Gemm":
                case "MatMul":
                    return Dense(node, x);
                case "Add":
                    return operands.Length == 1 ? AddBias(node, x) : Residual(node, operands);
                case "Concat":
                    return Concatenate(node, operands);
                case "Mul":
                    return Multiply(node, x, operands);
                case "InstanceNormalization":
                    return InstanceNormalization(node, x);
                case "LayerNormalization":
                    return LayerNormalization(node, x);
                case "GroupNormalization":
                    return GroupNormalization(node, x);
                case "Softmax":
                    return SoftMax(node, x);
                case "LogSoftmax":
                    throw Unsupported(node, "ANN.Net has no log soft-max; export the Softmax or the logits");
                default:
                    if (operands.Length != 1) throw Unsupported(node, "it is not a layer of a convolutional network");
                    ActivationTypes activation = OnnxActivations.Import(node, conversion.Constants, out string reason) ?? throw Unsupported(node, reason);
                    return Activate(node, x, activation);
            }
        }

        private Tensor Spatial(OnnxNode node, Tensor x)
        {
            if (x.Layout != Layout.Spatial) throw Unsupported(node, "it needs a tensor of shape [batch, channels, height, width], [batch, channels, depth, height, width] or [batch, channels, length]");
            if (DenseMode(x.Chain)) throw Unsupported(node, "it follows a fully connected layer without a Reshape to an image");
            return x;
        }

        private Shape Shape(Tensor x) => x.Chain?.Layer.Output ?? inputShape;

        private Tensor Append(Tensor x, LayerSpec layer, int rank) => new Tensor(new Chain(x.Chain, layer), Layout.Spatial, rank);

        /// <summary>
        /// The dimensions of a value, batch first
        /// </summary>
        private Dim[] Dims(Tensor x)
        {
            Shape shape = Shape(x);
            return (x.Layout, x.Rank) switch
            {
                (Layout.Flat, _) => new[] { batch, Dim.Of(shape.Size) },
                (Layout.Spatial, 5) => new[] { batch, Dim.Of(shape.Channels), Dim.Of(shape.Depth), Dim.Of(shape.Height), Dim.Of(shape.Width) },
                (Layout.Spatial, 4) => new[] { batch, Dim.Of(shape.Channels), Dim.Of(shape.Height), Dim.Of(shape.Width) },
                (Layout.Spatial, _) => new[] { batch, Dim.Of(shape.Channels), Dim.Of(shape.Width) },
                (_, 5) => new[] { batch, Dim.Of(shape.Depth), Dim.Of(shape.Height), Dim.Of(shape.Width), Dim.Of(shape.Channels) },
                (_, 4) => new[] { batch, Dim.Of(shape.Height), Dim.Of(shape.Width), Dim.Of(shape.Channels) },
                _ => new[] { batch, Dim.Of(shape.Width), Dim.Of(shape.Channels) }
            };
        }

        private Tensor Dropout(OnnxNode node, Tensor x)
        {
            if (OnnxConversion.HasOutput(node, 1)) throw Unsupported(node, "the dropout mask is not supported");
            float rate = OnnxConversion.Float(node, "ratio", 0.5f);
            if (conversion.Opset >= 12)
            {
                rate = 0.5f;
                if (node.Inputs.Count > 1 && node.Inputs[1].Length > 0)
                {
                    OnnxTensor ratio = conversion.FloatInput(node, 1, "ratio");
                    if (ratio.Length != 1) throw Unsupported(node, "the ratio must be one number");
                    rate = ratio.Data[0];
                }

                if (node.Inputs.Count > 2 && node.Inputs[2].Length > 0
                    && (!conversion.Constants.TryGetValue(node.Inputs[2], out OnnxTensor training) || training.ToLongs().Any(v => v != 0)))
                    throw Unsupported(node, "only dropout outside training mode is supported");
            }

            if (!(rate >= 0 && rate < 1)) throw Unsupported(node, $"the ratio {rate} is not in [0, 1)");
            if (rate == 0) return x;
            return new Tensor(new Chain(x.Chain, new DropoutSpec(node.Name, Shape(x), rate)), x.Layout, x.Rank, x.Columns);
        }

        /// <summary>
        /// The padding at the start that gives the same windows as the ONNX padding: the windows start at the same
        /// positions, and there are as many. Padding at the end that no window reaches does not matter
        /// </summary>
        private (int Padding, int Output) Window(OnnxNode node, int size, int kernel, int stride, int dilation, int axis, int axes, bool ceil)
        {
            int extent = (dilation * (kernel - 1)) + 1;
            long begin, end;
            string autoPad = OnnxConversion.String(node, "auto_pad", "NOTSET");
            switch (autoPad)
            {
                case "NOTSET":
                    long[] pads = OnnxConversion.Ints(node, "pads", new long[2 * axes]);
                    if (pads.Length != 2 * axes) throw Unsupported(node, $"it needs {2 * axes} pads");
                    begin = pads[axis];
                    end = pads[axes + axis];
                    break;
                case "VALID":
                    begin = end = 0;
                    break;
                case "SAME_UPPER":
                case "SAME_LOWER":
                    long total = Math.Max(0, ((((long)size + stride - 1) / stride) - 1) * stride + extent - size);
                    begin = autoPad == "SAME_UPPER" ? total / 2 : total - (total / 2);
                    end = total - begin;
                    break;
                default:
                    throw Unsupported(node, $"auto_pad {autoPad} is not supported");
            }

            if (begin < 0 || end < 0) throw Unsupported(node, "negative pads are not supported");
            long padded = size + begin + end - extent;
            if (padded < 0) throw Unsupported(node, "the window does not fit the input");
            long output = (ceil ? (padded + stride - 1) / stride : padded / stride) + 1;
            if (ceil && padded % stride != 0) throw Unsupported(node, "ceil_mode is only supported where it gives the same windows as without it");
            if (begin >= extent) throw Unsupported(node, $"the padding {begin} must be smaller than the window {extent}");

            long symmetric = size + (2 * begin) - extent;
            if (symmetric < 0 || (symmetric / stride) + 1 != output)
                throw Unsupported(node, $"the pads {begin} and {end} give windows that equal padding cannot give");
            return ((int)begin, (int)output);
        }

        private Tensor Convolution(OnnxNode node, Tensor x)
        {
            Shape shape = Shape(x);
            OnnxTensor weights = conversion.FloatInput(node, 1, "weights") ?? throw Unsupported(node, "it needs weights");
            OnnxTensor bias = conversion.FloatInput(node, 2, "bias");
            int axes = x.Rank - 2;
            if (weights.Rank != x.Rank) throw Unsupported(node, $"the weights must have rank {x.Rank}");

            int groups = (int)OnnxConversion.Int(node, "group", 1);
            int filters = weights.Shape[0], kernelHeight = axes == 2 ? weights.Shape[2] : 1, kernelWidth = weights.Shape[^1];
            if (groups < 1 || weights.Shape[1] * groups != shape.Channels || filters % groups != 0)
                throw Unsupported(node, $"the weights of shape [{string.Join(", ", weights.Shape)}] in {groups} groups do not fit {shape.Channels} input channels");
            if (bias != null && bias.Length != filters) throw Unsupported(node, $"the bias must have {filters} values");
            long[] kernel = OnnxConversion.Ints(node, "kernel_shape", null);
            if (kernel != null && !kernel.SequenceEqual(weights.Shape.Skip(2).Select(v => (long)v))) throw Unsupported(node, "kernel_shape differs from the weights");

            long[] strides = OnnxConversion.Ints(node, "strides", Enumerable.Repeat(1L, axes).ToArray());
            long[] dilations = OnnxConversion.Ints(node, "dilations", Enumerable.Repeat(1L, axes).ToArray());
            if (strides.Length != axes || dilations.Length != axes || strides.Any(v => v < 1) || dilations.Any(v => v < 1))
                throw Unsupported(node, "the strides and dilations must be positive, one per axis");

            if (axes == 3)
            {
                // a 3-D convolution has its own kernel, stride, padding and dilation per axis
                var windows = new (int Padding, int Output)[3];
                for (int a = 0; a < 3; a++)
                {
                    windows[a] = Window(node, a == 0 ? shape.Depth : a == 1 ? shape.Height : shape.Width, weights.Shape[2 + a], (int)strides[a], (int)dilations[a], a, 3, ceil: false);
                }

                return Append(x, new ConvolutionSpec(node.Name, shape, new Shape(filters, windows[0].Output, windows[1].Output, windows[2].Output))
                {
                    Kernel = new Triple(weights.Shape[2], weights.Shape[3], weights.Shape[4]),
                    Stride3 = new Triple((int)strides[0], (int)strides[1], (int)strides[2]),
                    Padding3 = new Triple(windows[0].Padding, windows[1].Padding, windows[2].Padding),
                    Dilation3 = new Triple((int)dilations[0], (int)dilations[1], (int)dilations[2]),
                    Groups = groups,
                    ThreeDimensional = true,
                    Weights = weights.Data,
                    Bias = bias?.Data
                }, x.Rank);
            }

            Pair stride, padding, dilation;
            int height, width;
            if (axes == 1)
            {
                (int pad, int length) = Window(node, shape.Width, kernelWidth, (int)strides[0], (int)dilations[0], 0, 1, ceil: false);
                (stride, padding, dilation, height, width) = (new Pair(1, (int)strides[0]), new Pair(0, pad), new Pair(1, (int)dilations[0]), 1, length);
            }
            else
            {
                (int padHeight, int outHeight) = Window(node, shape.Height, kernelHeight, (int)strides[0], (int)dilations[0], 0, 2, ceil: false);
                (int padWidth, int outWidth) = Window(node, shape.Width, kernelWidth, (int)strides[1], (int)dilations[1], 1, 2, ceil: false);
                (stride, padding, dilation, height, width) = (new Pair((int)strides[0], (int)strides[1]), new Pair(padHeight, padWidth),
                                                             new Pair((int)dilations[0], (int)dilations[1]), outHeight, outWidth);
            }

            bool square = stride.IsSquare && padding.IsSquare && dilation.IsSquare;
            bool oneDimensional = axes == 1 || (!square && shape.Height == 1 && kernelHeight == 1 && padding.Height == 0);
            if (!square && !oneDimensional)
                throw Unsupported(node, $"the stride {stride}, padding {padding} and dilation {dilation} must be the same for rows and columns, except for 1-D convolutions");

            return Append(x, new ConvolutionSpec(node.Name, shape, new Shape(filters, height, width))
            {
                Kernel = new Triple(1, kernelHeight, kernelWidth),
                Stride = stride,
                Padding = padding,
                Dilation = dilation,
                Groups = groups,
                OneDimensional = oneDimensional,
                Weights = weights.Data,
                Bias = bias?.Data
            }, x.Rank);
        }

        private Tensor TransposedConvolution(OnnxNode node, Tensor x)
        {
            Shape shape = Shape(x);
            OnnxTensor weights = conversion.FloatInput(node, 1, "weights") ?? throw Unsupported(node, "it needs weights");
            OnnxTensor bias = conversion.FloatInput(node, 2, "bias");
            int axes = x.Rank - 2;
            if (weights.Rank != x.Rank || weights.Shape[0] != shape.Channels) throw Unsupported(node, $"the weights must have rank {x.Rank} and {shape.Channels} input channels");
            if (OnnxConversion.Int(node, "group", 1) != 1) throw Unsupported(node, "grouped transposed convolutions are not supported");
            if (node.Attributes.ContainsKey("output_shape")) throw Unsupported(node, "output_shape is not supported; give pads and output_padding");
            if (OnnxConversion.String(node, "auto_pad", "NOTSET") != "NOTSET") throw Unsupported(node, "auto_pad is not supported; give pads");
            if (OnnxConversion.Ints(node, "dilations", Array.Empty<long>()).Any(v => v != 1)) throw Unsupported(node, "dilated transposed convolutions are not supported");

            int filters = weights.Shape[1], kernelHeight = axes == 2 ? weights.Shape[2] : 1, kernelWidth = weights.Shape[^1];
            if (bias != null && bias.Length != filters) throw Unsupported(node, $"the bias must have {filters} values");
            long[] strides = OnnxConversion.Ints(node, "strides", Enumerable.Repeat(1L, axes).ToArray());
            long[] pads = OnnxConversion.Ints(node, "pads", new long[2 * axes]);
            long[] outputPadding = OnnxConversion.Ints(node, "output_padding", new long[axes]);
            if (strides.Length != axes || pads.Length != 2 * axes || outputPadding.Length != axes) throw Unsupported(node, "it needs one stride, two pads and one output padding per axis");

            // pads (begin, end) with output padding o give the rows of padding begin and output padding o + begin - end
            long[] extra = Enumerable.Range(0, axes).Select(a => outputPadding[a] + pads[a] - pads[axes + a]).ToArray();
            if (axes == 3) return TransposedConvolution3D(node, x, weights, bias, strides, pads, extra);

            long stride = strides[0], padding = pads[0], added = extra[0];
            if (strides.Any(v => v != stride) || pads.Take(axes).Any(v => v != padding) || extra.Any(v => v != added))
                throw Unsupported(node, "the strides, pads and output padding must be the same for rows and columns");
            if (axes == 1 && (padding != 0 || added != 0)) throw Unsupported(node, "1-D transposed convolutions are only supported without padding");
            if (stride < 1 || padding < 0 || padding >= Math.Min(kernelHeight, kernelWidth) || added < 0 || added >= stride)
                throw Unsupported(node, $"the padding {padding} must be smaller than the kernel and the output padding {added} smaller than the stride {stride}");

            int height = (int)(((shape.Height - 1) * stride) - (2 * padding) + kernelHeight + added);
            int width = (int)(((shape.Width - 1) * stride) - (2 * padding) + kernelWidth + added);
            return Append(x, new TransposedConvolutionSpec(node.Name, shape, new Shape(filters, height, width))
            {
                Kernel = new Triple(1, kernelHeight, kernelWidth),
                Stride = new Triple(1, (int)stride, (int)stride),
                Padding = new Triple(0, (int)padding, (int)padding),
                OutputPadding = new Triple(0, (int)added, (int)added),
                Weights = weights.Data,
                Bias = bias?.Data
            }, x.Rank);
        }

        /// <summary>
        /// A 3-D ConvTranspose, with its own stride, padding and output padding per axis
        /// </summary>
        private Tensor TransposedConvolution3D(OnnxNode node, Tensor x, OnnxTensor weights, OnnxTensor bias, long[] strides, long[] pads, long[] extra)
        {
            Shape shape = Shape(x);
            var kernel = new Triple(weights.Shape[2], weights.Shape[3], weights.Shape[4]);
            int[] sizes = { shape.Depth, shape.Height, shape.Width }, kernels = { kernel.Depth, kernel.Height, kernel.Width }, outputs = new int[3];
            for (int a = 0; a < 3; a++)
            {
                if (strides[a] < 1 || pads[a] < 0 || pads[a] >= kernels[a] || extra[a] < 0 || extra[a] >= strides[a])
                    throw Unsupported(node, $"along axis {a + 2} the padding {pads[a]} must be smaller than the kernel {kernels[a]} and the output padding {extra[a]} "
                                          + $"smaller than the stride {strides[a]}");
                outputs[a] = (int)(((sizes[a] - 1) * strides[a]) - (2 * pads[a]) + kernels[a] + extra[a]);
            }

            return Append(x, new TransposedConvolutionSpec(node.Name, shape, new Shape(weights.Shape[1], outputs[0], outputs[1], outputs[2]))
            {
                Kernel = kernel,
                Stride = new Triple((int)strides[0], (int)strides[1], (int)strides[2]),
                Padding = new Triple((int)pads[0], (int)pads[1], (int)pads[2]),
                OutputPadding = new Triple((int)extra[0], (int)extra[1], (int)extra[2]),
                ThreeDimensional = true,
                Weights = weights.Data,
                Bias = bias?.Data
            }, x.Rank);
        }

        private Tensor BatchNormalization(OnnxNode node, Tensor x)
        {
            if (OnnxConversion.Int(node, "training_mode", 0) != 0 || Enumerable.Range(1, Math.Max(0, node.Outputs.Count - 1)).Any(i => OnnxConversion.HasOutput(node, i)))
                throw Unsupported(node, "only batch normalization outside training mode is supported");
            if (OnnxConversion.Int(node, "spatial", 1) != 1) throw Unsupported(node, "only spatial batch normalization is supported");

            Shape shape = Shape(x);
            int channels = x.Layout == Layout.Flat ? shape.Size : shape.Channels;
            float[][] parameters = new[] { "scale", "bias", "mean", "variance" }.Select((what, i) =>
            {
                OnnxTensor tensor = conversion.FloatInput(node, i + 1, what) ?? throw Unsupported(node, $"it needs the {what}");
                return tensor.Length == channels ? tensor.Data : throw Unsupported(node, $"the {what} must have {channels} values");
            }).ToArray();
            float epsilon = OnnxConversion.Float(node, "epsilon", 1e-5f);
            if (!(epsilon > 0)) throw Unsupported(node, "epsilon must be positive");

            if (x.Layout == Layout.Flat)
            {
                // batch normalization of the outputs of a fully connected layer scales its weights and shifts its bias
                if (x.Columns != null || x.Chain?.Layer is not DenseSpec dense || dense.Activation != null)
                    throw Unsupported(node, "batch normalization of flat values must follow a fully connected layer directly");
                return new Tensor(new Chain(x.Chain.Previous, dense.Normalized(parameters[0], parameters[1], parameters[2], parameters[3], epsilon)), Layout.Flat, 2);
            }

            Spatial(node, x);
            float momentum = 1 - OnnxConversion.Float(node, "momentum", 0.9f);
            return Append(x, new NormalizationSpec(node.Name, shape)
            {
                Parameters = new Normalization(parameters[0], parameters[1], parameters[2], parameters[3]),
                Epsilon = epsilon,
                Momentum = momentum is >= 0 and <= 1 ? momentum : 0.1f
            }, x.Rank);
        }

        private Tensor Pooling(OnnxNode node, Tensor x)
        {
            Shape shape = Shape(x);
            int axes = x.Rank - 2;
            bool max = node.OpType == "MaxPool";
            if (max && OnnxConversion.HasOutput(node, 1)) throw Unsupported(node, "the indices of max pooling are not supported");
            long[] kernel = OnnxConversion.Ints(node, "kernel_shape", null);
            long[] strides = OnnxConversion.Ints(node, "strides", Enumerable.Repeat(1L, axes).ToArray());
            if (kernel == null || kernel.Length != axes || strides.Length != axes || kernel.Any(v => v < 1) || strides.Any(v => v < 1))
                throw Unsupported(node, "it needs a positive kernel_shape and strides, one per axis");
            if (OnnxConversion.Ints(node, "dilations", Array.Empty<long>()).Any(v => v != 1)) throw Unsupported(node, "dilated pooling is not supported");
            bool ceil = OnnxConversion.Int(node, "ceil_mode", 0) != 0;
            bool countPadding = !max && OnnxConversion.Int(node, "count_include_pad", 0) != 0;

            if (axes == 3)
            {
                var windows = new (int Padding, int Output)[3];
                for (int a = 0; a < 3; a++)
                {
                    windows[a] = Window(node, a == 0 ? shape.Depth : a == 1 ? shape.Height : shape.Width, (int)kernel[a], (int)strides[a], 1, a, 3, ceil);
                }

                var pads = new Triple(windows[0].Padding, windows[1].Padding, windows[2].Padding);
                if (countPadding && !pads.All(v => v == 0)) throw Unsupported(node, "average pooling that counts the padding is not supported");
                return Append(x, PoolingSpec.Create3D(node.Name, shape, new Shape(shape.Channels, windows[0].Output, windows[1].Output, windows[2].Output),
                                                      max ? PoolingType.Max : PoolingType.Average, new Triple((int)kernel[0], (int)kernel[1], (int)kernel[2]),
                                                      new Triple((int)strides[0], (int)strides[1], (int)strides[2]), pads), x.Rank);
            }

            Pair size, stride, padding;
            int height, width;
            if (axes == 1)
            {
                (int pad, int length) = Window(node, shape.Width, (int)kernel[0], (int)strides[0], 1, 0, 1, ceil);
                (size, stride, padding, height, width) = (new Pair(1, (int)kernel[0]), new Pair(1, (int)strides[0]), new Pair(0, pad), 1, length);
            }
            else
            {
                (int padHeight, int outHeight) = Window(node, shape.Height, (int)kernel[0], (int)strides[0], 1, 0, 2, ceil);
                (int padWidth, int outWidth) = Window(node, shape.Width, (int)kernel[1], (int)strides[1], 1, 1, 2, ceil);
                (size, stride, padding, height, width) = (new Pair((int)kernel[0], (int)kernel[1]), new Pair((int)strides[0], (int)strides[1]),
                                                         new Pair(padHeight, padWidth), outHeight, outWidth);
            }

            // ANN.Net's average pooling divides by the positions inside the input, as count_include_pad 0 does
            if (countPadding && (padding.Height > 0 || padding.Width > 0))
                throw Unsupported(node, "average pooling that counts the padding is not supported");

            return Append(x, PoolingSpec.Create(node, shape, new Shape(shape.Channels, height, width), max ? PoolingType.Max : PoolingType.Average, size, stride, padding, axes == 1), x.Rank);
        }

        private Tensor GlobalMaxPooling(OnnxNode node, Tensor x, int rank)
        {
            Shape shape = Shape(x);
            if (rank == 5)
            {
                var whole = new Triple(shape.Depth, shape.Height, shape.Width);
                return Append(x, PoolingSpec.Create3D(node.Name, shape, new Shape(shape.Channels, 1, 1, 1), PoolingType.Max, whole, whole, new Triple(0, 0, 0)), rank);
            }

            var size = new Pair(shape.Height, shape.Width);
            if (!size.IsSquare && shape.Height != 1) throw Unsupported(node, "global max pooling is only supported over square images or one row");
            return Append(x, PoolingSpec.Create(node, shape, new Shape(shape.Channels, 1, 1), PoolingType.Max, size, size, new Pair(0, 0), !size.IsSquare), rank);
        }

        /// <summary>
        /// ReduceMean or ReduceMax over all positions of every channel, as Keras exports global pooling
        /// </summary>
        private Tensor Reduce(OnnxNode node, Tensor x)
        {
            long[] axes = conversion.AxesValues(node);
            int[] expected = Enumerable.Range(2, x.Rank - 2).ToArray();
            if (axes == null || !axes.Select(a => OnnxConversion.Axis((int)a, x.Rank, clamp: false)).OrderBy(a => a).SequenceEqual(expected))
                throw Unsupported(node, "only the reduction over all positions of every channel is supported");

            Tensor pooled = node.OpType == "ReduceMean" ? Append(x, new GlobalPoolingSpec(node.Name, Shape(x)), x.Rank) : GlobalMaxPooling(node, x, x.Rank);
            return OnnxConversion.Int(node, "keepdims", 1) != 0 ? pooled : new Tensor(pooled.Chain, Layout.Flat, 2);
        }

        private Tensor Upsampling(OnnxNode node, Tensor x)
        {
            Shape shape = Shape(x);
            string mode = OnnxConversion.String(node, "mode", "nearest");
            string transformation = OnnxConversion.String(node, "coordinate_transformation_mode", "half_pixel");
            string nearest = OnnxConversion.String(node, "nearest_mode", "round_prefer_floor");
            if (OnnxConversion.Int(node, "antialias", 0) != 0 || node.Attributes.ContainsKey("axes")) throw Unsupported(node, "antialias and axes are not supported");

            // Upsample and Resize before opset 11 place pixels as "asymmetric" does
            bool resize11 = node.OpType == "Resize" && conversion.Opset >= 11;
            if (!resize11) transformation = "asymmetric";
            if (!resize11) nearest = "floor";

            float[] scales;
            int scalesInput = resize11 ? 2 : 1;
            OnnxTensor given = node.Inputs.Count > scalesInput && node.Inputs[scalesInput].Length > 0 ? conversion.FloatInput(node, scalesInput, "scales") : null;
            if (given != null && given.Length > 0)
            {
                scales = given.Data;
            }
            else if (node.Attributes.TryGetValue("scales", out OnnxAttribute attribute))
            {
                scales = attribute.Floats.ToArray();
            }
            else
            {
                Dim[] sizes = resize11 && node.Inputs.Count > 3 && node.Inputs[3].Length > 0 ? conversion.Values(node.Inputs[3]) : null;
                Dim[] dims = Dims(x);
                if (sizes == null || sizes.Length != dims.Length || sizes.Skip(1).Any(s => !s.IsKnown)) throw Unsupported(node, "it needs constant scales or sizes");
                scales = sizes.Select((s, i) => i == 0 ? 1f : (float)s.Value / dims[i].Value).ToArray();
            }

            if (scales.Length != x.Rank || scales[0] != 1 || scales[1] != 1 || scales.Skip(2).Any(s => s < 1 || s != MathF.Round(s)))
                throw Unsupported(node, "only whole scales of the depth, rows and columns are supported");

            UpsamplingMode upsampling;
            if (mode == "nearest" && ((transformation == "asymmetric" && nearest == "floor")
                                      || (transformation is "half_pixel" or "pytorch_half_pixel" && nearest is "round_prefer_floor" or "round_prefer_ceil")))
            {
                // with whole scales, the rounded half-pixel centers are the floored ones
                upsampling = UpsamplingMode.Nearest;
            }
            else if (mode is "linear" or "bilinear" or "trilinear" && transformation is "half_pixel" or "pytorch_half_pixel")
            {
                upsampling = x.Rank == 5 ? UpsamplingMode.Trilinear : UpsamplingMode.Bilinear;
            }
            else
            {
                throw Unsupported(node, $"mode {mode} with coordinate_transformation_mode {transformation} has no matching upsampling");
            }

            var scale = new Triple(x.Rank == 5 ? (int)scales[2] : 1, x.Rank >= 4 ? (int)scales[^2] : 1, (int)scales[^1]);
            return Append(x, new UpsamplingSpec(node.Name, shape, new Shape(shape.Channels, shape.Depth * scale.Depth, shape.Height * scale.Height, shape.Width * scale.Width))
            {
                Scale = scale,
                Mode = upsampling,
                ThreeDimensional = x.Rank == 5
            }, x.Rank);
        }

        private Dim[] Squeezed(OnnxNode node, Tensor x)
        {
            List<Dim> dims = Dims(x).ToList();
            if (node.OpType == "Squeeze")
            {
                int[] axes = conversion.AxesOf(node, dims.Count) ?? throw Unsupported(node, "Squeeze needs its axes");
                if (axes.Any(a => a == 0 || !dims[a].IsKnown || dims[a].Value != 1)) throw Unsupported(node, "only axes of size 1 after the batch can be removed");
                foreach (int axis in axes.Reverse()) dims.RemoveAt(axis);
                return dims.ToArray();
            }

            int rank = dims.Count + (conversion.AxesValues(node)?.Length ?? throw Unsupported(node, "Unsqueeze needs its axes"));
            foreach (int axis in conversion.AxesOf(node, rank))
            {
                if (axis == 0) throw Unsupported(node, "the batch must stay the first axis");
                dims.Insert(axis, Dim.Of(1));
            }

            return dims.ToArray();
        }

        /// <summary>
        /// A Flatten, Reshape, Squeeze or Unsqueeze that keeps the batch first: to [batch, values] it flattens, to rank 3
        /// or 4 it gives the values the shape of an image, to rank 5 that of a volume, which needs a reshape layer unless the shape stays the same
        /// </summary>
        private Tensor Reshape(OnnxNode node, Tensor x, Dim[] target)
        {
            Shape shape = Shape(x);
            if (target.Length < 2 || target.Length > 5) throw Unsupported(node, "only shapes of rank 2 to 5 with the batch first are supported");

            // the batch dimension, or -1 for it when the rest is known
            bool inferBatch = target[0].IsKnown && target[0].Value == -1;
            if (!inferBatch && target[0] != batch) throw Unsupported(node, "the batch must stay the first dimension");
            Dim[] rest = target.Skip(1).ToArray();
            if (rest.Any(d => !d.IsKnown) || (inferBatch && rest.Any(d => d.Value == -1))) throw Unsupported(node, "the sizes after the batch must be known");
            long known = rest.Where(d => d.Value != -1).Aggregate(1L, (a, d) => a * d.Value);
            if (known <= 0 || shape.Size % known != 0) throw Unsupported(node, $"the {shape.Size} values of every sample do not fill the target shape");
            int[] sizes = rest.Select(d => d.Value == -1 ? (int)(shape.Size / known) : (int)d.Value).ToArray();
            if (sizes.Aggregate(1L, (a, s) => a * s) != shape.Size) throw Unsupported(node, $"the {shape.Size} values of every sample do not fill the target shape");

            if (x.Layout == Layout.ChannelsLast || x.Columns != null)
            {
                if (sizes.Length != 1) throw Unsupported(node, "values in channels-last order can only be flattened");
                return new Tensor(x.Chain, Layout.Flat, 2, x.Columns ?? ChannelsLastColumns(shape));
            }

            if (sizes.Length == 1) return new Tensor(x.Chain, Layout.Flat, 2);

            Shape image = sizes.Length switch
            {
                4 => new Shape(sizes[0], sizes[1], sizes[2], sizes[3]),
                3 => new Shape(sizes[0], sizes[1], sizes[2]),
                _ => new Shape(sizes[0], 1, sizes[1])
            };
            if (x.Chain == null && !inputFixed)
            {
                inputShape = image;
                inputFixed = true;
                return new Tensor(null, Layout.Spatial, target.Length);
            }

            if (Unflattened(x, image, target.Length) is Tensor normalized) return normalized;
            if (image == shape && !DenseMode(x.Chain)) return new Tensor(x.Chain, Layout.Spatial, target.Length);
            return Append(x, new ReshapeSpec(node.Name, shape, image) { InputRank = x.Rank }, target.Length);
        }

        /// <summary>
        /// For every value of the flattened channels-last tensor, its index in channel, row, column order
        /// </summary>
        private static int[] ChannelsLastColumns(Shape shape)
        {
            var columns = new int[shape.Size];
            int k = 0;
            for (int z = 0; z < shape.Depth; z++)
            {
                for (int y = 0; y < shape.Height; y++)
                {
                    for (int x = 0; x < shape.Width; x++)
                    {
                        for (int c = 0; c < shape.Channels; c++) columns[k++] = shape.Index(c, z, y, x);
                    }
                }
            }

            return columns;
        }

        private Tensor Transpose(OnnxNode node, Tensor x)
        {
            long[] permutation = OnnxConversion.Ints(node, "perm", Enumerable.Range(0, x.Rank).Reverse().Select(v => (long)v).ToArray());
            if (permutation.SequenceEqual(Enumerable.Range(0, x.Rank).Select(v => (long)v))) return x;

            long[] toChannelsLast = Enumerable.Range(2, x.Rank - 2).Append(1).Prepend(0).Select(v => (long)v).ToArray();
            long[] toChannelsFirst = new long[] { 0, x.Rank - 1 }.Concat(Enumerable.Range(1, x.Rank - 2).Select(v => (long)v)).ToArray();
            if (x.Layout == Layout.Spatial && x.Rank > 2 && permutation.SequenceEqual(toChannelsLast)) return new Tensor(x.Chain, Layout.ChannelsLast, x.Rank);
            if (x.Layout == Layout.ChannelsLast && permutation.SequenceEqual(toChannelsFirst)) return new Tensor(x.Chain, Layout.Spatial, x.Rank);
            throw Unsupported(node, "only transposes between channels first and channels last are supported");
        }

        private Tensor Dense(OnnxNode node, Tensor x)
        {
            if (x.Layout != Layout.Flat) throw Unsupported(node, "the values must be flattened to [batch, features] first");
            if (node.Inputs.Count < 2 || !conversion.IsConstant(node.Inputs[1])) throw Unsupported(node, "the weights must be a constant second operand");

            OnnxTensor weights = conversion.Constants[node.Inputs[1]];
            OnnxDenseConverter.PendingLayer layer = node.OpType == "Gemm"
                ? OnnxDenseConverter.Gemm(node, conversion.Constants, Target)
                : OnnxDenseConverter.Dense(OnnxDenseConverter.Matrix(weights, node, Target), transposed: false, alpha: 1f);
            Shape shape = Shape(x);
            if (layer.Inputs != shape.Size) throw Unsupported(node, $"the weights take {layer.Inputs} values but the layer before gives {shape.Size}");

            float[] values = layer.Weights;
            if (x.Columns != null)
            {
                // row r of the model's weights reads value Columns[r] of the layer before
                values = new float[layer.Weights.Length];
                for (int r = 0; r < layer.Inputs; r++) Array.Copy(layer.Weights, r * layer.Outputs, values, x.Columns[r] * layer.Outputs, layer.Outputs);
            }

            return new Tensor(new Chain(x.Chain, new DenseSpec(node.Name, shape, layer.Outputs, values, layer.Bias)), Layout.Flat, 2);
        }

        private Tensor AddBias(OnnxNode node, Tensor x)
        {
            string name = node.Inputs.First(conversion.IsConstant);
            OnnxTensor bias = conversion.Constants[name];
            LayerSpec last = x.Chain?.Layer;
            if (bias.IsFloat && last is IAffine { Activation: null } affine && x.Columns == null && OnlyReader(node.Inputs.First(i => i.Length > 0 && !conversion.IsConstant(i)))
                && affine.Shifted(ConstantOperand(node, x)) is LayerSpec shifted)
                return new Tensor(new Chain(x.Chain.Previous, shifted), x.Layout, x.Rank);
            if (!bias.IsFloat || last == null || last.Activation != null || x.Columns != null) throw Unsupported(node, "only a bias right after a layer with weights can be added");

            int channels = last.Output.Channels;
            if (x.Layout == Layout.Flat && last is DenseSpec dense && dense.Bias == null)
            {
                return new Tensor(new Chain(x.Chain.Previous, dense.Biased(OnnxDenseConverter.Bias(bias, dense.Output.Channels, 1f, node, Target))), Layout.Flat, 2);
            }

            // one value for all, or one per channel: [C, 1, 1], [1, C, 1, 1] and the like (a bias of shape [C] would
            // broadcast along the columns)
            int channelAxis = bias.Rank - x.Rank + 1;
            bool perChannel = bias.Length == 1
                              || (bias.Length == channels && channelAxis >= 0 && bias.Shape[channelAxis] == channels && bias.Shape.Count(d => d != 1) <= 1);
            if (x.Layout == Layout.Spatial && perChannel && last is IBiased { HasBias: false } biased)
            {
                float[] values = Enumerable.Range(0, channels).Select(c => bias.Data[bias.Length == 1 ? 0 : c]).ToArray();
                return Append(new Tensor(x.Chain.Previous, Layout.Spatial, x.Rank), biased.Biased(values), x.Rank);
            }

            throw Unsupported(node, "only one bias per channel or neuron, right after a layer with weights and without a bias, can be added");
        }

        private Tensor SoftMax(OnnxNode node, Tensor x)
        {
            if (x.Layout == Layout.ChannelsLast || x.Columns != null) throw Unsupported(node, "the soft-max must apply to values in channel, row, column order");

            Dim[] dims = Dims(x);
            long axis = OnnxConversion.Int(node, "axis", conversion.Opset >= 13 ? -1 : 1);
            int normalized = OnnxConversion.Axis((int)axis, dims.Length, clamp: false);
            bool all = conversion.Opset < 13
                // before opset 13 the soft-max runs over all dimensions from the axis on
                ? normalized == 1
                : normalized > 0 && dims.Skip(1).Where((_, i) => i + 1 != normalized).All(d => d.Value == 1);
            if (!all) throw Unsupported(node, "the soft-max must run over all values of every sample");

            return new Tensor(x.Chain, x.Layout, x.Rank, null, SoftMax: true);
        }

        /// <summary>
        /// Applies an activation to the layer that gave the values. Through max pooling it applies to the layer
        /// before the pooling when the activation never decreases, since both orders give the same values
        /// </summary>
        private Tensor Activate(OnnxNode node, Tensor x, ActivationTypes activation)
        {
            Chain chain = x.Chain;
            LayerSpec last = chain?.Layer;
            if (last == null) throw Unsupported(node, "an activation must follow a layer");
            if (last.Activatable && last.Activation == null)
            {
                return new Tensor(new Chain(chain.Previous, last.Activated(activation)), x.Layout, x.Rank, x.Columns);
            }

            if (last is PoolingSpec { Type: PoolingType.Max } && OnnxActivations.IsMonotonic(activation) && chain.Previous?.Layer is { Activatable: true, Activation: null } before)
            {
                return new Tensor(new Chain(new Chain(chain.Previous.Previous, before.Activated(activation)), last), x.Layout, x.Rank, x.Columns);
            }

            throw Unsupported(node, last.Activatable ? "the layer already has an activation" : "an activation must follow a layer with weights, batch normalization or a residual block");
        }

        /// <summary>
        /// The residual Add of two branches that start at the same value: the main one conv 3x3 → batch normalization →
        /// activation → conv 3x3 → batch normalization, the shortcut nothing or conv 1x1 → batch normalization, as in
        /// <see cref="ResidualBlockLayer"/>. Convolutions with a bias and no batch normalization, as PyTorch writes them
        /// after folding batch normalization into the weights, are taken as a normalization that only adds the bias
        /// </summary>
        private Tensor Residual(OnnxNode node, Tensor[] operands)
        {
            if (operands.Length != 2 || operands.Any(o => o.Layout != Layout.Spatial || o.Rank < 4) || operands[0].Rank != operands[1].Rank)
                return SkipMerge(node, operands, concatenate: false) ?? throw Unsupported(node, "only the residual Add of two images or two volumes is supported");

            List<Chain> left = Path(operands[0].Chain), right = Path(operands[1].Chain);
            int common = 0;
            while (common < left.Count && common < right.Count && ReferenceEquals(left[common], right[common])) common++;

            Chain start = common == 0 ? null : left[common - 1];
            LayerSpec[] first = left.Skip(common).Select(c => c.Layer).ToArray(), second = right.Skip(common).Select(c => c.Layer).ToArray();
            Shape input = start?.Layer.Output ?? inputShape;
            if (first.Length < second.Length) (first, second) = (second, first);
            ResidualSpec block = ResidualSpec.Match(node.Name, input, first, second, out string reason)
                                 ?? ResidualSpec.Match(node.Name, input, second, first, out _);

            // an Add of a value and one before it on its path that is no residual block of ANN.Net is a skip merge
            if (block == null) return SkipMerge(node, operands, concatenate: false) ?? throw Unsupported(node, $"the two branches are not a residual block of ANN.Net: {reason}");
            if (DenseMode(start)) throw Unsupported(node, "the residual block follows a fully connected layer without a Reshape to an image");
            return new Tensor(new Chain(start, block), Layout.Spatial, operands[0].Rank);
        }

        /// <summary>
        /// Whether the last layer that shapes the values is fully connected, so that image layers need a reshape first
        /// </summary>
        private static bool DenseMode(Chain chain)
        {
            for (Chain c = chain; c != null; c = c.Previous)
            {
                if (c.Layer is DenseSpec) return true;
                if (c.Layer is not DropoutSpec) return false;
            }

            return false;
        }

        private static List<Chain> Path(Chain chain)
        {
            var path = new List<Chain>();
            for (Chain c = chain; c != null; c = c.Previous) path.Add(c);
            path.Reverse();
            return path;
        }

        private static NotSupportedException Unsupported(OnnxNode node, string reason)
        {
            return new NotSupportedException($"The node {node.Name} ({node.OpType}) does not convert to {Target}: {reason}");
        }

        private static void Copy(float[] source, Parameters target)
        {
            if (source.Length != target.Values.Length) throw new InvalidOperationException($"{source.Length} values for {target.Values.Length} parameters");
            for (int i = 0; i < source.Length; i++) target.Values[i] = source[i];
        }

        /// <summary>
        /// An elementwise function of a value, followed over one or more nodes; <see cref="Single"/> is the node when
        /// there is only one
        /// </summary>
        private sealed record Expression(Tensor Start, Func<double, double> Function, OnnxNode Single, OnnxNode Last);

        /// <summary>
        /// A value computed from the input: the layers from the input to it, and the order of its values
        /// </summary>
        private sealed record Tensor(Chain Chain, Layout Layout, int Rank, int[] Columns = null, bool SoftMax = false);

        /// <summary>
        /// The layers from the input to a value, last first; chains share their start, so branches can be compared
        /// </summary>
        private sealed class Chain
        {
            public Chain(Chain previous, LayerSpec layer)
            {
                Previous = previous;
                Layer = layer;
            }

            public Chain Previous { get; }

            public LayerSpec Layer { get; }
        }

        private interface IBiased
        {
            bool HasBias { get; }

            LayerSpec Biased(float[] bias);
        }

        private sealed record Normalization(float[] Gamma, float[] Beta, float[] Mean, float[] Variance)
        {
            public void Load(BatchNormalizationLayer layer)
            {
                Copy(Gamma, layer.Gamma);
                Copy(Beta, layer.Beta);
                for (int c = 0; c < Mean.Length; c++)
                {
                    layer.RunningMean[c] = Mean[c];
                    layer.RunningVariance[c] = Variance[c];
                }
            }
        }

        /// <summary>
        /// A layer of the network to build, with its weights
        /// </summary>
        private abstract class LayerSpec
        {
            protected LayerSpec(string node, Shape input, Shape output)
            {
                Node = node;
                Input = input;
                Output = output;
            }

            public string Node { get; }

            public Shape Input { get; }

            public Shape Output { get; }

            public ActivationTypes? Activation { get; private set; }

            protected ActivationTypes ActivationType => Activation ?? ActivationTypes.Identity;

            public virtual bool Activatable => false;

            public LayerSpec Activated(ActivationTypes activation)
            {
                var copy = (LayerSpec)MemberwiseClone();
                copy.Activation = activation;
                return copy;
            }

            protected T With<T>(Action<T> change)
                where T : LayerSpec
            {
                var copy = (T)MemberwiseClone();
                change(copy);
                return copy;
            }

            /// <summary>
            /// Throws when the layer, now that nothing follows, cannot be built
            /// </summary>
            public virtual void Validate()
            {
            }

            public abstract ConvolutionalLayerSettings Settings();

            public abstract void Load(IConvolutionalLayer layer);
        }

        private sealed class ConvolutionSpec : LayerSpec, IBiased
        {
            public ConvolutionSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            /// <summary>
            /// Frames, rows and columns of the kernel; one frame for 1-D and 2-D convolutions
            /// </summary>
            public Triple Kernel { get; init; }

            public int KernelHeight => Kernel.Height;

            public int KernelWidth => Kernel.Width;

            /// <summary>
            /// Stride, padding and dilation of the rows and columns of a 1-D or 2-D convolution
            /// </summary>
            public Pair Stride { get; init; }

            public Pair Padding { get; init; }

            public Pair Dilation { get; init; }

            /// <summary>
            /// Stride, padding and dilation of all three axes of a 3-D convolution
            /// </summary>
            public Triple Stride3 { get; init; }

            public Triple Padding3 { get; init; }

            public Triple Dilation3 { get; init; }

            public int Groups { get; init; }

            public bool OneDimensional { get; init; }

            public bool ThreeDimensional { get; init; }

            public float[] Weights { get; init; }

            public float[] Bias { get; set; }

            public override bool Activatable => true;

            public bool HasBias => Bias != null;

            public LayerSpec Biased(float[] bias) => With<ConvolutionSpec>(x => x.Bias = bias);

            public override ConvolutionalLayerSettings Settings()
            {
                if (ThreeDimensional)
                {
                    return new Convolution3DLayerSettings
                    {
                        Filters = Output.Channels, KernelDepth = Kernel.Depth, KernelHeight = Kernel.Height, KernelWidth = Kernel.Width,
                        StrideDepth = Stride3.Depth, StrideHeight = Stride3.Height, StrideWidth = Stride3.Width,
                        PaddingDepth = Padding3.Depth, PaddingHeight = Padding3.Height, PaddingWidth = Padding3.Width,
                        DilationDepth = Dilation3.Depth, DilationHeight = Dilation3.Height, DilationWidth = Dilation3.Width,
                        Groups = Groups, ActivationType = ActivationType, UseBias = HasBias
                    };
                }

                if (OneDimensional)
                {
                    return new Convolution1DLayerSettings
                    {
                        Filters = Output.Channels, KernelSize = KernelWidth, Stride = Stride.Width, Padding = Padding.Width, Dilation = Dilation.Width,
                        Groups = Groups, ActivationType = ActivationType, UseBias = HasBias
                    };
                }

                return new ConvolutionLayerSettings
                {
                    Filters = Output.Channels, KernelHeight = KernelHeight, KernelWidth = KernelWidth, Stride = Stride.Height, Padding = Padding.Height,
                    Dilation = Dilation.Height, Groups = Groups, ActivationType = ActivationType, UseBias = HasBias
                };
            }

            public override void Load(IConvolutionalLayer layer)
            {
                var convolution = (ConvolutionLayer)layer;
                Copy(Weights, convolution.Weights);
                if (HasBias) Copy(Bias, convolution.Biases);
            }
        }

        private sealed class TransposedConvolutionSpec : LayerSpec, IBiased
        {
            public TransposedConvolutionSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            public Triple Kernel { get; init; }

            public Triple Stride { get; init; }

            public Triple Padding { get; init; }

            public Triple OutputPadding { get; init; }

            public bool ThreeDimensional { get; init; }

            public float[] Weights { get; init; }

            public float[] Bias { get; set; }

            public override bool Activatable => true;

            public bool HasBias => Bias != null;

            public LayerSpec Biased(float[] bias) => With<TransposedConvolutionSpec>(x => x.Bias = bias);

            public override ConvolutionalLayerSettings Settings()
            {
                if (ThreeDimensional)
                {
                    return new TransposedConvolution3DLayerSettings
                    {
                        Filters = Output.Channels, KernelDepth = Kernel.Depth, KernelHeight = Kernel.Height, KernelWidth = Kernel.Width,
                        StrideDepth = Stride.Depth, StrideHeight = Stride.Height, StrideWidth = Stride.Width,
                        PaddingDepth = Padding.Depth, PaddingHeight = Padding.Height, PaddingWidth = Padding.Width,
                        OutputPaddingDepth = OutputPadding.Depth, OutputPaddingHeight = OutputPadding.Height, OutputPaddingWidth = OutputPadding.Width,
                        ActivationType = ActivationType, UseBias = HasBias
                    };
                }

                return new TransposedConvolutionLayerSettings
                {
                    Filters = Output.Channels, KernelHeight = Kernel.Height, KernelWidth = Kernel.Width, Stride = Stride.Height, Padding = Padding.Height,
                    OutputPadding = OutputPadding.Height, ActivationType = ActivationType, UseBias = HasBias
                };
            }

            public override void Load(IConvolutionalLayer layer)
            {
                var transposed = (TransposedConvolutionLayer)layer;
                Copy(Weights, transposed.Weights);
                if (HasBias) Copy(Bias, transposed.Biases);
            }
        }

        private sealed class NormalizationSpec : LayerSpec
        {
            public NormalizationSpec(string node, Shape shape)
                : base(node, shape, shape)
            {
            }

            public Normalization Parameters { get; init; }

            public float Epsilon { get; init; }

            public float Momentum { get; init; }

            public override bool Activatable => true;

            public override ConvolutionalLayerSettings Settings() => new BatchNormalizationLayerSettings
            {
                ActivationType = ActivationType, Epsilon = Epsilon, Momentum = Momentum
            };

            public override void Load(IConvolutionalLayer layer) => Parameters.Load((BatchNormalizationLayer)layer);
        }

        private sealed class PoolingSpec : LayerSpec
        {
            private PoolingSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            public PoolingType Type { get; private init; }

            public Pair Size { get; private init; }

            public Pair Stride { get; private init; }

            public Pair Padding { get; private init; }

            public bool OneDimensional { get; private init; }

            /// <summary>
            /// Window, stride and padding of all three axes of 3-D pooling, which has no <see cref="Size"/>
            /// </summary>
            public (Triple Size, Triple Stride, Triple Padding)? Volume { get; private init; }

            public static PoolingSpec Create3D(string node, Shape input, Shape output, PoolingType type, Triple size, Triple stride, Triple padding) =>
                new PoolingSpec(node, input, output) { Type = type, Volume = (size, stride, padding) };

            public static PoolingSpec Create(OnnxNode node, Shape input, Shape output, PoolingType type, Pair size, Pair stride, Pair padding, bool oneDimensional)
            {
                bool square = size.IsSquare && stride.IsSquare && padding.IsSquare;
                if (!square && !(input.Height == 1 && size.Height == 1 && padding.Height == 0))
                    throw Unsupported(node, $"the window {size}, stride {stride} and padding {padding} must be the same for rows and columns, except for 1-D pooling");
                if (padding.Height >= size.Height || padding.Width >= size.Width) throw Unsupported(node, "the padding must be smaller than the window");

                return new PoolingSpec(node.Name, input, output)
                {
                    Type = type, Size = size, Stride = stride, Padding = padding, OneDimensional = oneDimensional || !square
                };
            }

            public override ConvolutionalLayerSettings Settings()
            {
                if (Volume is var (size, stride, padding))
                {
                    return new Pooling3DLayerSettings
                    {
                        Type = Type, SizeDepth = size.Depth, SizeHeight = size.Height, SizeWidth = size.Width,
                        StrideDepth = stride.Depth, StrideHeight = stride.Height, StrideWidth = stride.Width,
                        PaddingDepth = padding.Depth, PaddingHeight = padding.Height, PaddingWidth = padding.Width
                    };
                }

                if (OneDimensional) return new Pooling1DLayerSettings { Type = Type, Size = Size.Width, Stride = Stride.Width, Padding = Padding.Width };
                return new PoolingLayerSettings { Type = Type, Size = Size.Height, Stride = Stride.Height, Padding = Padding.Height };
            }

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }

        private sealed class GlobalPoolingSpec : LayerSpec
        {
            public GlobalPoolingSpec(string node, Shape input)
                : base(node, input, new Shape(input.Channels, 1, 1))
            {
            }

            public override ConvolutionalLayerSettings Settings() => new GlobalAveragePoolingLayerSettings();

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }

        private sealed class UpsamplingSpec : LayerSpec
        {
            public UpsamplingSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            public Triple Scale { get; init; }

            public UpsamplingMode Mode { get; init; }

            public bool ThreeDimensional { get; init; }

            public override ConvolutionalLayerSettings Settings() => ThreeDimensional
                ? new Upsampling3DLayerSettings { ScaleDepth = Scale.Depth, ScaleHeight = Scale.Height, ScaleWidth = Scale.Width, Mode = Mode }
                : new UpsamplingLayerSettings { ScaleHeight = Scale.Height, ScaleWidth = Scale.Width, Mode = Mode };

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }

        private sealed class ReshapeSpec : LayerSpec
        {
            public ReshapeSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            /// <summary>
            /// The rank of the value before the reshape, batch included
            /// </summary>
            public int InputRank { get; init; }

            public override ConvolutionalLayerSettings Settings() => new ReshapeLayerSettings(Output.Channels, Output.Depth, Output.Height, Output.Width);

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }

        private sealed class DropoutSpec : LayerSpec
        {
            private readonly float rate;

            public DropoutSpec(string node, Shape shape, float rate)
                : base(node, shape, shape)
            {
                this.rate = rate;
            }

            public override ConvolutionalLayerSettings Settings() => new DropoutLayerSettings(rate);

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }

        private sealed class DenseSpec : LayerSpec
        {
            public DenseSpec(string node, Shape input, int outputs, float[] weights, float[] bias)
                : base(node, input, new Shape(outputs, 1, 1))
            {
                Weights = weights;
                Bias = bias;
            }

            /// <summary>
            /// In input, output order, as <see cref="DenseLayer"/> keeps them
            /// </summary>
            public float[] Weights { get; private set; }

            public float[] Bias { get; private set; }

            public override bool Activatable => true;

            public LayerSpec Biased(float[] bias) => With<DenseSpec>(x => x.Bias = bias);

            /// <summary>
            /// The layer followed by batch normalization with the running averages: every output is scaled by
            /// gamma / √(variance + ε) and shifted
            /// </summary>
            public LayerSpec Normalized(float[] gamma, float[] beta, float[] mean, float[] variance, float epsilon)
            {
                int outputs = Output.Channels;
                double[] scale = Enumerable.Range(0, outputs).Select(j => gamma[j] / Math.Sqrt(variance[j] + (double)epsilon)).ToArray();
                float[] weights = Weights.Select((w, k) => (float)(w * scale[k % outputs])).ToArray();
                float[] bias = Enumerable.Range(0, outputs).Select(j => (float)((((Bias?[j] ?? 0) - (double)mean[j]) * scale[j]) + beta[j])).ToArray();
                return With<DenseSpec>(x =>
                {
                    x.Bias = bias;
                    x.Weights = weights;
                });
            }

            public override ConvolutionalLayerSettings Settings() => new DenseLayerSettings { NeuronsCount = Output.Channels, ActivationType = ActivationType };

            public override void Load(IConvolutionalLayer layer)
            {
                var dense = (DenseLayer)layer;
                Copy(Weights, dense.Weights);
                Copy(Bias ?? new float[Output.Channels], dense.Biases);
            }
        }

        /// <summary>
        /// A <see cref="ResidualBlockLayer"/>: its convolutions and normalizations, and the activation it applies after
        /// the first normalization and after the sum, which must be the same
        /// </summary>
        private sealed class ResidualSpec : LayerSpec
        {
            private ResidualSpec(string node, Shape input, Shape output)
                : base(node, input, output)
            {
            }

            public Triple Stride { get; private init; }

            public bool ThreeDimensional { get; private init; }

            /// <summary>
            /// The squeeze-and-excitation layer at the end of the main branch, and its reduction; null without one
            /// </summary>
            public (SqueezeExcitationSpec Layer, int Reduction)? Excitation { get; private init; }

            public ActivationTypes Inner { get; private init; }

            /// <summary>
            /// Weights and normalization of conv 1, conv 2 and, when there is one, the projection
            /// </summary>
            public (float[] Weights, Normalization Normalization)[] Units { get; private init; }

            public override bool Activatable => true;

            public static ResidualSpec Match(string node, Shape input, LayerSpec[] main, LayerSpec[] shortcut, out string reason)
            {
                reason = null;
                (SqueezeExcitationSpec Layer, int Reduction)? excitation = null;
                if (main.Length > 0 && main[^1] is SqueezeExcitationSpec squeeze)
                {
                    int? reduction = squeeze.Reduction;
                    if (reduction == null || squeeze.HiddenActivation != ActivationTypes.RELU)
                        return Fail("the squeeze-and-excitation layer of a residual block has a ReLU hidden layer of channels / reduction neurons", ref reason);
                    excitation = (squeeze, reduction.Value);
                    main = main[..^1];
                }

                var units = new List<(ConvolutionSpec Convolution, NormalizationSpec Normalization)>();
                if (!SplitUnits(main, units, out reason) || units.Count != 2) return Fail("the main branch must be two convolutions, each with batch normalization or a bias", ref reason);

                (ConvolutionSpec firstConvolution, NormalizationSpec firstNormalization) = units[0];
                (ConvolutionSpec secondConvolution, NormalizationSpec secondNormalization) = units[1];
                bool volume = firstConvolution.ThreeDimensional;
                int filters = firstConvolution.Output.Channels;
                Triple stride = volume ? firstConvolution.Stride3 : new Triple(1, firstConvolution.Stride.Height, firstConvolution.Stride.Height);
                if (!Is3x3(firstConvolution, stride, volume) || !Is3x3(secondConvolution, 1, volume) || secondConvolution.Output.Channels != filters)
                    return Fail(volume ? "the main branch must be 3x3x3 convolutions with padding 1, the second with stride 1"
                                       : "the main branch must be 3x3 convolutions with padding 1, the second with stride 1", ref reason);

                ActivationTypes? inner = firstNormalization != null ? firstNormalization.Activation : firstConvolution.Activation;
                if ((firstNormalization != null && firstConvolution.Activation != null) || secondNormalization?.Activation != null || secondConvolution.Activation != null)
                    return Fail("the main branch may only be activated after its first normalization", ref reason);

                var shortcutUnits = new List<(ConvolutionSpec Convolution, NormalizationSpec Normalization)>();
                if (!SplitUnits(shortcut, shortcutUnits, out reason)) return null;
                bool projects = !stride.All(v => v == 1) || input.Channels != filters;
                if (shortcutUnits.Count != (projects ? 1 : 0))
                    return Fail(projects ? "a block that changes the stride or the channels needs a 1x1 convolution in its shortcut" : "a block that keeps its shape adds its input unchanged", ref reason);

                if (projects)
                {
                    (ConvolutionSpec projection, NormalizationSpec normalization) = shortcutUnits[0];
                    bool fits = volume
                        ? projection.ThreeDimensional && projection.Kernel == new Triple(1, 1, 1) && projection.Stride3 == stride && projection.Padding3 == new Triple(0, 0, 0)
                          && projection.Dilation3 == new Triple(1, 1, 1)
                        : !projection.ThreeDimensional && projection.KernelHeight == 1 && projection.KernelWidth == 1 && projection.Stride == stride.Plane
                          && projection.Padding == new Pair(0, 0) && projection.Dilation == new Pair(1, 1);
                    if (!fits || projection.Groups != 1 || projection.Activation != null || normalization?.Activation != null)
                        return Fail("the shortcut must be a 1x1 convolution with the stride of the block and no activation", ref reason);
                }

                var all = units.Concat(shortcutUnits).ToArray();
                var converted = new (float[] Weights, Normalization Normalization)[all.Length];
                for (int i = 0; i < all.Length; i++)
                {
                    Normalization normalization = Normalize(all[i].Convolution, all[i].Normalization);
                    if (normalization == null) return Fail("a normalization has an epsilon larger than its variance can absorb", ref reason);
                    converted[i] = (all[i].Convolution.Weights, normalization);
                }

                return new ResidualSpec(node, input, secondConvolution.Output)
                {
                    Stride = stride, ThreeDimensional = volume, Excitation = excitation, Inner = inner ?? ActivationTypes.Identity, Units = converted
                };
            }

            private static ResidualSpec Fail(string message, ref string reason)
            {
                reason ??= message;
                return null;
            }

            private static bool Is3x3(ConvolutionSpec convolution, Triple stride, bool volume) => volume
                ? convolution.ThreeDimensional && convolution.Kernel == new Triple(3, 3, 3) && convolution.Stride3 == stride && convolution.Padding3 == new Triple(1, 1, 1)
                  && convolution.Dilation3 == new Triple(1, 1, 1) && convolution.Groups == 1
                : convolution.KernelHeight == 3 && convolution.KernelWidth == 3 && stride.IsSquare && convolution.Stride == stride.Plane && convolution.Padding == new Pair(1, 1)
                  && convolution.Dilation == new Pair(1, 1) && convolution.Groups == 1 && !convolution.OneDimensional && !convolution.ThreeDimensional;

            /// <summary>
            /// Splits a branch into convolutions, each followed by batch normalization or not
            /// </summary>
            private static bool SplitUnits(LayerSpec[] layers, List<(ConvolutionSpec, NormalizationSpec)> units, out string reason)
            {
                reason = null;
                for (int i = 0; i < layers.Length; i++)
                {
                    if (layers[i] is not ConvolutionSpec convolution)
                    {
                        reason = $"{layers[i].Node} is not a convolution or batch normalization of a residual block";
                        return false;
                    }

                    NormalizationSpec normalization = i + 1 < layers.Length ? layers[i + 1] as NormalizationSpec : null;
                    if (normalization != null) i++;
                    if (normalization == null && !convolution.HasBias)
                    {
                        reason = $"the convolution {convolution.Node} has neither a bias nor batch normalization";
                        return false;
                    }

                    units.Add((convolution, normalization));
                }

                return true;
            }

            /// <summary>
            /// The batch normalization with the block's epsilon that computes what the convolution's bias and the
            /// model's normalization compute: the bias moves into the mean, a missing normalization only adds the bias
            /// </summary>
            private static Normalization Normalize(ConvolutionSpec convolution, NormalizationSpec normalization)
            {
                int channels = convolution.Output.Channels;
                float[] bias = convolution.Bias ?? new float[channels];
                if (normalization == null)
                {
                    return new Normalization(Enumerable.Repeat(1f, channels).ToArray(), bias, new float[channels], Enumerable.Repeat(1 - ResidualEpsilon, channels).ToArray());
                }

                Normalization source = normalization.Parameters;
                float[] variance = source.Variance.Select(v => (float)(v + (double)normalization.Epsilon - ResidualEpsilon)).ToArray();
                if (variance.Any(v => v < 0)) return null;
                return new Normalization(source.Gamma, source.Beta, source.Mean.Select((m, c) => m - bias[c]).ToArray(), variance);
            }

            public override void Validate()
            {
                if (ActivationType != Inner)
                    throw new NotSupportedException($"The node {Node} (Add) does not convert to a convolutional network: the residual block applies {Inner} after its first "
                                                  + $"normalization, so the sum must be followed by {Inner} as well, not {ActivationType}");
            }

            public override ConvolutionalLayerSettings Settings() => ThreeDimensional
                ? new ResidualBlock3DSettings
                {
                    Filters = Output.Channels, StrideDepth = Stride.Depth, StrideHeight = Stride.Height, StrideWidth = Stride.Width, ActivationType = Inner,
                    SqueezeExcitationReduction = Excitation?.Reduction ?? 0
                }
                : new ResidualBlockSettings { Filters = Output.Channels, Stride = Stride.Height, ActivationType = Inner, SqueezeExcitationReduction = Excitation?.Reduction ?? 0 };

            public override void Load(IConvolutionalLayer layer)
            {
                var block = (ResidualBlockLayer)layer;
                if (Excitation is var (excitation, _)) excitation.Load(block.Main[^1]);
                IConvolutionalLayer[] layers = block.Main.Where(x => x is not SqueezeExcitationLayer).Concat(block.Shortcut).ToArray();
                if (layers.Length != 2 * Units.Length) throw new InvalidOperationException("The residual block has other layers than expected");
                for (int i = 0; i < Units.Length; i++)
                {
                    Copy(Units[i].Weights, ((ConvolutionLayer)layers[2 * i]).Weights);
                    Units[i].Normalization.Load((BatchNormalizationLayer)layers[(2 * i) + 1]);
                }
            }
        }
    }
}
