using System;
using System.Linq;
using ANN.Net.Utils;

namespace ANN.Net.Onnx
{
    internal static partial class OnnxOperators
    {
        private static OnnxTensor[] RunNeural(OnnxNode node, OnnxTensor[] inputs, long opset)
        {
            switch (node.OpType)
            {
                case "MatMul":
                    return One(MatMul(inputs[0], inputs[1]));
                case "Gemm":
                    return One(Gemm(node, inputs));
                case "Conv":
                    return One(Convolution(node, inputs[0], inputs[1], Optional(inputs, 2)));
                case "ConvTranspose":
                    return One(TransposedConvolution(node, inputs[0], inputs[1], Optional(inputs, 2)));
                case "MaxPool":
                    return One(Pool(node, inputs[0], max: true));
                case "AveragePool":
                    return One(Pool(node, inputs[0], max: false));
                case "GlobalAveragePool":
                    return One(GlobalPool(inputs[0], max: false));
                case "GlobalMaxPool":
                    return One(GlobalPool(inputs[0], max: true));
                case "BatchNormalization":
                    return One(BatchNormalization(node, inputs));
                case "InstanceNormalization":
                    return One(Normalize(inputs[0], 2, inputs[1], inputs[2], Float(node, "epsilon", 1e-5f), perChannel: true));
                case "GroupNormalization":
                    return One(GroupNormalize(node, inputs[0], inputs[1], inputs[2], opset));
                case "LayerNormalization":
                    int axis = Axis(Int(node, "axis", -1), inputs[0].Rank);
                    return One(Normalize(inputs[0], axis, inputs[1], Optional(inputs, 2), Float(node, "epsilon", 1e-5f), perChannel: false));
                case "Softmax":
                case "LogSoftmax":
                    return One(SoftMax(inputs[0], Int(node, "axis", opset < 13 ? 1 : -1), opset < 13, node.OpType == "LogSoftmax"));
                case "ArgMax":
                case "ArgMin":
                    return One(ArgExtreme(node, inputs[0], node.OpType == "ArgMax"));
                case "Resize":
                case "Upsample":
                    return One(Resize(node, inputs, opset));
                case "LSTM":
                case "GRU":
                case "RNN":
                    return Recurrent(node, inputs);
                default:
                    if (node.OpType.StartsWith("Reduce", StringComparison.Ordinal)) return One(Reduce(node, inputs, opset));
                    if (RunIndexed(node, inputs) is OnnxTensor[] indexed) return indexed;
                    throw new NotSupportedException($"The ONNX operator {node.OpType} is not supported");
            }
        }

        /// <summary>
        /// Matrix product with numpy semantics: 1-D operands become a row or a column, leading dimensions broadcast
        /// </summary>
        private static OnnxTensor MatMul(OnnxTensor a, OnnxTensor b)
        {
            int[] aShape = a.Rank == 1 ? new[] { 1, a.Shape[0] } : a.Shape;
            int[] bShape = b.Rank == 1 ? new[] { b.Shape[0], 1 } : b.Shape;
            int m = aShape[^2], k = aShape[^1], n = bShape[^1];
            if (bShape[^2] != k) throw new InvalidOperationException($"MatMul of [{string.Join(", ", a.Shape)}] and [{string.Join(", ", b.Shape)}]");

            int[] batch = BroadcastShape(aShape[..^2], bShape[..^2]);
            int[] mapA = BroadcastMap(batch, aShape[..^2]), mapB = BroadcastMap(batch, bShape[..^2]);
            int batches = OnnxTensor.Size(batch);
            float[] x = a.ToFloats(), y = b.ToFloats();
            var output = new float[batches * m * n];
            for (int t = 0; t < batches; t++)
            {
                int aOffset = (mapA?[t] ?? t) * m * k, bOffset = (mapB?[t] ?? t) * k * n, cOffset = t * m * n;
                for (int i = 0; i < m; i++)
                {
                    Span<float> row = output.AsSpan(cOffset + (i * n), n);
                    for (int p = 0; p < k; p++) VectorMath.Axpy(x[aOffset + (i * k) + p], y.AsSpan(bOffset + (p * n), n), row);
                }
            }

            int[] shape = batch.Concat(a.Rank == 1 ? Array.Empty<int>() : new[] { m }).Concat(b.Rank == 1 ? Array.Empty<int>() : new[] { n }).ToArray();
            return new OnnxTensor(output, shape);
        }

        private static OnnxTensor Gemm(OnnxNode node, OnnxTensor[] inputs)
        {
            OnnxTensor a = Int(node, "transA", 0) != 0 ? Transpose(inputs[0], new[] { 1, 0 }) : inputs[0];
            OnnxTensor b = Int(node, "transB", 0) != 0 ? Transpose(inputs[1], new[] { 1, 0 }) : inputs[1];
            float alpha = Float(node, "alpha", 1), beta = Float(node, "beta", 1);

            OnnxTensor product = MatMul(a, b);
            float[] y = product.Data;
            if (alpha != 1)
            {
                for (int i = 0; i < y.Length; i++) y[i] *= alpha;
            }

            OnnxTensor c = Optional(inputs, 2);
            if (c == null || beta == 0) return product;

            int[] map = BroadcastMap(product.Shape, c.Shape);
            float[] bias = c.ToFloats();
            for (int i = 0; i < y.Length; i++) y[i] += beta * bias[map?[i] ?? i];
            return product;
        }

        /// <summary>
        /// Geometry of a window operator: kernel, strides, dilations and paddings per spatial axis
        /// </summary>
        private sealed class Window
        {
            public int[] Input;
            public int[] Kernel;
            public int[] Strides;
            public int[] Dilations;
            public int[] Begin;
            public int[] End;
            public int[] Output;
        }

        private static Window Geometry(OnnxNode node, int[] input, int[] kernel, bool ceil = false)
        {
            int axes = input.Length;
            int[] Attribute(string name, int fallback) => Ints(node, name)?.Select(x => (int)x).ToArray() ?? Enumerable.Repeat(fallback, axes).ToArray();

            var window = new Window
            {
                Input = input,
                Kernel = kernel,
                Strides = Attribute("strides", 1),
                Dilations = Attribute("dilations", 1),
                Begin = new int[axes],
                End = new int[axes],
                Output = new int[axes]
            };

            int[] pads = Ints(node, "pads")?.Select(x => (int)x).ToArray();
            string autoPad = String(node, "auto_pad", "NOTSET");
            for (int d = 0; d < axes; d++)
            {
                int extent = ((kernel[d] - 1) * window.Dilations[d]) + 1;
                if (autoPad is "SAME_UPPER" or "SAME_LOWER")
                {
                    int output = (input[d] + window.Strides[d] - 1) / window.Strides[d];
                    int total = Math.Max(0, ((output - 1) * window.Strides[d]) + extent - input[d]);
                    window.Begin[d] = autoPad == "SAME_UPPER" ? total / 2 : total - (total / 2);
                    window.End[d] = total - window.Begin[d];
                }
                else if (autoPad == "NOTSET" && pads != null)
                {
                    window.Begin[d] = pads[d];
                    window.End[d] = pads[d + axes];
                }

                int span = input[d] + window.Begin[d] + window.End[d] - extent;
                int count = (ceil ? (span + window.Strides[d] - 1) / window.Strides[d] : span / window.Strides[d]) + 1;

                // with ceil_mode the last window must start inside the input or its leading padding
                if (ceil && (count - 1) * window.Strides[d] >= input[d] + window.Begin[d]) count--;
                window.Output[d] = count;
            }

            return window;
        }

        /// <summary>
        /// Spatial dimensions of an [N, C, ...] tensor of one or two spatial axes; 1-D operators get a height of 1 so the
        /// 2-D loops run them (three and more spatial axes run in <see cref="ConvolutionNd"/>, <see cref="PoolNd"/> and
        /// <see cref="TransposedConvolutionNd"/>)
        /// </summary>
        private static (int Batch, int Channels, int Height, int Width) Spatial(OnnxTensor input)
        {
            if (input.Rank is < 3 or > 4) throw new InvalidOperationException($"Convolutions and pools need an input of shape [N, C, ...], not [{string.Join(", ", input.Shape)}]");
            return input.Rank == 3 ? (input.Shape[0], input.Shape[1], 1, input.Shape[2]) : (input.Shape[0], input.Shape[1], input.Shape[2], input.Shape[3]);
        }

        private static int[] Pad2(int[] values, int fill) => values.Length == 1 ? new[] { fill, values[0] } : values;

        private static OnnxTensor Convolution(OnnxNode node, OnnxTensor x, OnnxTensor w, OnnxTensor b)
        {
            if (x.Rank > 4) return ConvolutionNd(node, x, w, b);
            var (batch, channels, height, width) = Spatial(x);
            int filters = w.Shape[0], groups = (int)Int(node, "group", 1);
            int channelsPerGroup = channels / groups, filtersPerGroup = filters / groups;
            if (w.Shape[1] != channelsPerGroup) throw new InvalidOperationException("The weights of Conv do not match its input channels and groups");

            Window window = Geometry(node, x.Shape[2..], w.Shape[2..]);
            int[] kernel = Pad2(window.Kernel, 1), stride = Pad2(window.Strides, 1), dilation = Pad2(window.Dilations, 1);
            int[] begin = Pad2(window.Begin, 0), output = Pad2(window.Output, 1);
            int kh = kernel[0], kw = kernel[1], oh = output[0], ow = output[1];

            float[] input = x.ToFloats(), weights = w.ToFloats(), biases = b?.ToFloats();
            var result = new float[batch * filters * oh * ow];
            for (int n = 0; n < batch; n++)
            {
                for (int f = 0; f < filters; f++)
                {
                    int group = f / filtersPerGroup;
                    Span<float> plane = result.AsSpan(((n * filters) + f) * oh * ow, oh * ow);
                    if (biases != null) plane.Fill(biases[f]);

                    for (int c = 0; c < channelsPerGroup; c++)
                    {
                        int channel = (group * channelsPerGroup) + c;
                        int inputOffset = ((n * channels) + channel) * height * width;
                        for (int ky = 0; ky < kh; ky++)
                        {
                            for (int kx = 0; kx < kw; kx++)
                            {
                                float weight = weights[((((f * channelsPerGroup) + c) * kh) + ky) * kw + kx];
                                for (int oy = 0; oy < oh; oy++)
                                {
                                    int iy = (oy * stride[0]) - begin[0] + (ky * dilation[0]);
                                    if (iy < 0 || iy >= height) continue;
                                    int row = inputOffset + (iy * width);
                                    for (int ox = 0; ox < ow; ox++)
                                    {
                                        int ix = (ox * stride[1]) - begin[1] + (kx * dilation[1]);
                                        if (ix >= 0 && ix < width) plane[(oy * ow) + ox] += weight * input[row + ix];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return new OnnxTensor(result, new[] { batch, filters }.Concat(window.Output).ToArray());
        }

        private static OnnxTensor TransposedConvolution(OnnxNode node, OnnxTensor x, OnnxTensor w, OnnxTensor b)
        {
            if (x.Rank > 4) return TransposedConvolutionNd(node, x, w, b);
            var (batch, channels, height, width) = Spatial(x);
            int groups = (int)Int(node, "group", 1);
            int channelsPerGroup = channels / groups, filtersPerGroup = w.Shape[1], filters = filtersPerGroup * groups;
            int[] kernel = w.Shape[2..];
            var (strides, dilations, begin, size) = TransposedGeometry(node, x, kernel);

            int[] kernel2 = Pad2(kernel, 1), stride = Pad2(strides, 1), dilation = Pad2(dilations, 1), begin2 = Pad2(begin, 0), size2 = Pad2(size, 1);
            int kh = kernel2[0], kw = kernel2[1], oh = size2[0], ow = size2[1];
            float[] input = x.ToFloats(), weights = w.ToFloats(), biases = b?.ToFloats();
            var result = new float[batch * filters * oh * ow];
            for (int n = 0; n < batch; n++)
            {
                for (int f = 0; f < filters; f++)
                {
                    if (biases != null) result.AsSpan(((n * filters) + f) * oh * ow, oh * ow).Fill(biases[f]);
                }

                for (int c = 0; c < channels; c++)
                {
                    int group = c / channelsPerGroup;
                    for (int fg = 0; fg < filtersPerGroup; fg++)
                    {
                        int f = (group * filtersPerGroup) + fg;
                        int outputOffset = ((n * filters) + f) * oh * ow;
                        for (int ky = 0; ky < kh; ky++)
                        {
                            for (int kx = 0; kx < kw; kx++)
                            {
                                float weight = weights[((((c * filtersPerGroup) + fg) * kh) + ky) * kw + kx];
                                for (int iy = 0; iy < height; iy++)
                                {
                                    int oy = (iy * stride[0]) - begin2[0] + (ky * dilation[0]);
                                    if (oy < 0 || oy >= oh) continue;
                                    int row = ((n * channels) + c) * height * width + (iy * width);
                                    for (int ix = 0; ix < width; ix++)
                                    {
                                        int ox = (ix * stride[1]) - begin2[1] + (kx * dilation[1]);
                                        if (ox >= 0 && ox < ow) result[outputOffset + (oy * ow) + ox] += weight * input[row + ix];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return new OnnxTensor(result, new[] { batch, filters }.Concat(size).ToArray());
        }

        /// <summary>
        /// Strides, dilations, leading padding and output size per spatial axis of a transposed convolution
        /// </summary>
        private static (int[] Strides, int[] Dilations, int[] Begin, int[] Size) TransposedGeometry(OnnxNode node, OnnxTensor x, int[] kernel)
        {
            int axes = x.Rank - 2;
            int[] Attribute(string name, int fallback) => Ints(node, name)?.Select(v => (int)v).ToArray() ?? Enumerable.Repeat(fallback, axes).ToArray();
            int[] strides = Attribute("strides", 1), dilations = Attribute("dilations", 1), outputPadding = Attribute("output_padding", 0);
            int[] pads = Ints(node, "pads")?.Select(v => (int)v).ToArray() ?? new int[2 * axes];
            int[] outputShape = Ints(node, "output_shape")?.Select(v => (int)v).ToArray();
            string autoPad = String(node, "auto_pad", "NOTSET");

            var begin = new int[axes];
            var size = new int[axes];
            for (int d = 0; d < axes; d++)
            {
                int full = (strides[d] * (x.Shape[2 + d] - 1)) + outputPadding[d] + ((kernel[d] - 1) * dilations[d]) + 1;
                if (outputShape != null || autoPad is "SAME_UPPER" or "SAME_LOWER")
                {
                    size[d] = outputShape?[outputShape.Length - axes + d] ?? x.Shape[2 + d] * strides[d];
                    int total = full - size[d];
                    begin[d] = autoPad == "SAME_UPPER" ? total / 2 : total - (total / 2);
                }
                else
                {
                    begin[d] = pads[d];
                    size[d] = full - pads[d] - pads[d + axes];
                }
            }

            return (strides, dilations, begin, size);
        }

        private static OnnxTensor Pool(OnnxNode node, OnnxTensor x, bool max)
        {
            if (x.Rank > 4) return PoolNd(node, x, max);
            var (batch, channels, height, width) = Spatial(x);
            int[] kernelShape = Ints(node, "kernel_shape").Select(v => (int)v).ToArray();
            Window window = Geometry(node, x.Shape[2..], kernelShape, Int(node, "ceil_mode", 0) != 0);
            bool includePadding = Int(node, "count_include_pad", 0) != 0;
            int[] kernel = Pad2(window.Kernel, 1), stride = Pad2(window.Strides, 1), dilation = Pad2(window.Dilations, 1);
            int[] begin = Pad2(window.Begin, 0), end = Pad2(window.End, 0), output = Pad2(window.Output, 1);
            int oh = output[0], ow = output[1];

            float[] input = x.ToFloats();
            var result = new float[batch * channels * oh * ow];
            for (int plane = 0; plane < batch * channels; plane++)
            {
                int inputOffset = plane * height * width;
                for (int oy = 0; oy < oh; oy++)
                {
                    for (int ox = 0; ox < ow; ox++)
                    {
                        float best = float.NegativeInfinity;
                        double sum = 0;
                        int count = 0, padded = 0;
                        for (int ky = 0; ky < kernel[0]; ky++)
                        {
                            int iy = (oy * stride[0]) - begin[0] + (ky * dilation[0]);
                            for (int kx = 0; kx < kernel[1]; kx++)
                            {
                                int ix = (ox * stride[1]) - begin[1] + (kx * dilation[1]);
                                bool inside = iy >= 0 && iy < height && ix >= 0 && ix < width;
                                if (iy >= -begin[0] && iy < height + end[0] && ix >= -begin[1] && ix < width + end[1]) padded++;
                                if (!inside) continue;

                                float value = input[inputOffset + (iy * width) + ix];
                                best = Math.Max(best, value);
                                sum += value;
                                count++;
                            }
                        }

                        result[(((plane * oh) + oy) * ow) + ox] = max ? best : (float)(sum / (includePadding ? padded : Math.Max(count, 1)));
                    }
                }
            }

            return new OnnxTensor(result, new[] { batch, channels }.Concat(window.Output).ToArray());
        }

        private static OnnxTensor GlobalPool(OnnxTensor x, bool max)
        {
            int planes = x.Shape[0] * x.Shape[1];
            int size = x.Length / Math.Max(planes, 1);
            float[] input = x.ToFloats();
            var result = new float[planes];
            for (int p = 0; p < planes; p++)
            {
                ReadOnlySpan<float> plane = input.AsSpan(p * size, size);
                if (max)
                {
                    float best = float.NegativeInfinity;
                    foreach (float value in plane) best = Math.Max(best, value);
                    result[p] = best;
                }
                else
                {
                    double sum = 0;
                    foreach (float value in plane) sum += value;
                    result[p] = (float)(sum / size);
                }
            }

            return new OnnxTensor(result, new[] { x.Shape[0], x.Shape[1] }.Concat(Enumerable.Repeat(1, x.Rank - 2)).ToArray());
        }

        private static OnnxTensor BatchNormalization(OnnxNode node, OnnxTensor[] inputs)
        {
            OnnxTensor x = inputs[0];
            float[] scale = inputs[1].ToFloats(), offset = inputs[2].ToFloats(), mean = inputs[3].ToFloats(), variance = inputs[4].ToFloats();
            float epsilon = Float(node, "epsilon", 1e-5f);
            int channels = x.Rank > 1 ? x.Shape[1] : 1;
            int inner = x.Length / Math.Max(x.Shape[0] * channels, 1);

            float[] input = x.ToFloats();
            var result = new float[x.Length];
            for (int i = 0; i < result.Length; i++)
            {
                int c = i / inner % channels;
                result[i] = (float)(((input[i] - mean[c]) / Math.Sqrt(variance[c] + epsilon) * scale[c]) + offset[c]);
            }

            return new OnnxTensor(result, x.Shape);
        }

        /// <summary>
        /// Normalizes every group of values from <paramref name="axis"/> on (layer normalization, with a scale and
        /// offset per value), or every channel of every sample (instance normalization, with a scale and offset per channel)
        /// </summary>
        private static OnnxTensor Normalize(OnnxTensor x, int axis, OnnxTensor scale, OnnxTensor offset, float epsilon, bool perChannel)
        {
            int size = OnnxTensor.Size(x.Shape[axis..]);
            int groups = x.Length / Math.Max(size, 1);
            float[] input = x.ToFloats(), gains = scale.ToFloats(), offsets = offset?.ToFloats();
            var result = new float[x.Length];
            for (int g = 0; g < groups; g++)
            {
                ReadOnlySpan<float> values = input.AsSpan(g * size, size);
                double mean = 0, variance = 0;
                foreach (float value in values) mean += value;
                mean /= size;
                foreach (float value in values) variance += (value - mean) * (value - mean);
                variance /= size;

                double inverse = 1 / Math.Sqrt(variance + epsilon);
                int channel = perChannel ? g % x.Shape[1] : 0;
                for (int i = 0; i < size; i++)
                {
                    int k = perChannel ? channel : i % gains.Length;
                    result[(g * size) + i] = (float)(((values[i] - mean) * inverse * gains[k]) + (offsets == null ? 0 : offsets[perChannel ? channel : i % offsets.Length]));
                }
            }

            return new OnnxTensor(result, x.Shape);
        }

        /// <summary>
        /// Normalizes every group of consecutive channels of every sample; the scale and bias hold one value per group
        /// before opset 21 and one per channel from then on
        /// </summary>
        private static OnnxTensor GroupNormalize(OnnxNode node, OnnxTensor x, OnnxTensor scale, OnnxTensor bias, long opset)
        {
            int groups = (int)Int(node, "num_groups", 0), channels = x.Rank > 1 ? x.Shape[1] : 0;
            if (groups < 1 || channels % groups != 0) throw new NotSupportedException($"GroupNormalization needs num_groups that divide the {channels} channels, not {groups}");
            int positions = OnnxTensor.Size(x.Shape[2..]), perGroup = channels / groups, size = perGroup * positions;
            float[] input = x.ToFloats(), gains = scale.ToFloats(), offsets = bias.ToFloats();
            int count = opset >= 21 ? channels : groups;
            if (gains.Length != count || offsets.Length != count) throw new NotSupportedException($"GroupNormalization needs {count} scales and biases in opset {opset}");

            float epsilon = Float(node, "epsilon", 1e-5f);
            var result = new float[x.Length];
            for (int start = 0; start < x.Length; start += size)
            {
                ReadOnlySpan<float> values = input.AsSpan(start, size);
                double mean = 0, variance = 0;
                foreach (float value in values) mean += value;
                mean /= size;
                foreach (float value in values) variance += (value - mean) * (value - mean);
                variance /= size;

                double inverse = 1 / Math.Sqrt(variance + epsilon);
                int group = start / size % groups;
                for (int i = 0; i < size; i++)
                {
                    int k = count == groups ? group : (group * perGroup) + (i / positions);
                    result[start + i] = (float)(((values[i] - mean) * inverse * gains[k]) + offsets[k]);
                }
            }

            return new OnnxTensor(result, x.Shape);
        }

        private static OnnxTensor SoftMax(OnnxTensor x, long axisAttribute, bool flatten, bool logarithm)
        {
            int axis = Axis(axisAttribute, x.Rank);
            int outer = OnnxTensor.Size(x.Shape[..axis]);
            int length = flatten ? x.Length / Math.Max(outer, 1) : x.Shape[axis];
            int inner = flatten ? 1 : OnnxTensor.Size(x.Shape[(axis + 1)..]);

            float[] input = x.ToFloats();
            var result = new float[x.Length];
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    int start = (o * length * inner) + i;
                    double max = double.NegativeInfinity, sum = 0;
                    for (int k = 0; k < length; k++) max = Math.Max(max, input[start + (k * inner)]);
                    for (int k = 0; k < length; k++) sum += Math.Exp(input[start + (k * inner)] - max);
                    for (int k = 0; k < length; k++)
                    {
                        double shifted = input[start + (k * inner)] - max;
                        result[start + (k * inner)] = (float)(logarithm ? shifted - Math.Log(sum) : Math.Exp(shifted) / sum);
                    }
                }
            }

            return new OnnxTensor(result, x.Shape);
        }

        private static OnnxTensor Reduce(OnnxNode node, OnnxTensor[] inputs, long opset)
        {
            OnnxTensor x = inputs[0];
            long[] axes = Optional(inputs, 1)?.ToLongs() ?? Ints(node, "axes");
            bool keep = Int(node, "keepdims", 1) != 0;
            if ((axes == null || axes.Length == 0) && Int(node, "noop_with_empty_axes", 0) != 0) return x;

            bool[] reduced = new bool[x.Rank];
            if (axes == null || axes.Length == 0) Array.Fill(reduced, true);
            else foreach (long a in axes) reduced[Axis(a, x.Rank)] = true;

            int[] keptShape = x.Shape.Select((s, i) => reduced[i] ? 1 : s).ToArray();
            int[] map = BroadcastMap(x.Shape, keptShape);
            int outputs = OnnxTensor.Size(keptShape);
            int count = x.Length / Math.Max(outputs, 1);

            string op = node.OpType;
            var accumulator = new double[outputs];
            Array.Fill(accumulator, op switch
            {
                "ReduceMax" => double.NegativeInfinity,
                "ReduceMin" => double.PositiveInfinity,
                "ReduceProd" => 1,
                _ => 0
            });

            for (int i = 0; i < x.Length; i++)
            {
                int target = map?[i] ?? i;
                double value = x[i];
                accumulator[target] = op switch
                {
                    "ReduceMax" => Math.Max(accumulator[target], value),
                    "ReduceMin" => Math.Min(accumulator[target], value),
                    "ReduceProd" => accumulator[target] * value,
                    "ReduceSumSquare" or "ReduceL2" => accumulator[target] + (value * value),
                    "ReduceL1" => accumulator[target] + Math.Abs(value),
                    "ReduceLogSumExp" => accumulator[target] + Math.Exp(value),
                    "ReduceSum" or "ReduceMean" => accumulator[target] + value,
                    _ => throw new NotSupportedException($"The ONNX operator {op} is not supported")
                };
            }

            int[] shape = keep ? keptShape : x.Shape.Where((_, i) => !reduced[i]).ToArray();
            OnnxTensor output = x.Like(shape);
            for (int i = 0; i < outputs; i++)
            {
                output[i] = op switch
                {
                    "ReduceMean" => accumulator[i] / count,
                    "ReduceL2" => Math.Sqrt(accumulator[i]),
                    "ReduceLogSumExp" => Math.Log(accumulator[i]),
                    _ => accumulator[i]
                };
            }

            return output;
        }

        private static OnnxTensor ArgExtreme(OnnxNode node, OnnxTensor x, bool max)
        {
            int axis = Axis(Int(node, "axis", 0), x.Rank);
            bool keep = Int(node, "keepdims", 1) != 0, last = Int(node, "select_last_index", 0) != 0;
            int outer = OnnxTensor.Size(x.Shape[..axis]), length = x.Shape[axis], inner = OnnxTensor.Size(x.Shape[(axis + 1)..]);

            int[] shape = keep ? x.Shape.Select((s, i) => i == axis ? 1 : s).ToArray() : x.Shape.Where((_, i) => i != axis).ToArray();
            OnnxTensor output = OnnxTensor.Integers(shape);
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    int best = 0;
                    double bestValue = x[(o * length * inner) + i];
                    for (int k = 1; k < length; k++)
                    {
                        double value = x[(((o * length) + k) * inner) + i];
                        bool better = max ? value > bestValue || (last && value == bestValue) : value < bestValue || (last && value == bestValue);
                        if (!better) continue;
                        best = k;
                        bestValue = value;
                    }

                    output.Int64Data[(o * inner) + i] = best;
                }
            }

            return output;
        }

        private static OnnxTensor Resize(OnnxNode node, OnnxTensor[] inputs, long opset)
        {
            OnnxTensor x = inputs[0];
            OnnxTensor scalesTensor, sizesTensor;
            if (node.OpType == "Upsample" || opset < 11)
            {
                scalesTensor = Optional(inputs, 1) ?? new OnnxTensor(node.Attributes["scales"].Floats.ToArray(), x.Rank);
                sizesTensor = null;
            }
            else
            {
                scalesTensor = Optional(inputs, 2) is { Length: > 0 } s ? s : null;
                sizesTensor = Optional(inputs, 3) is { Length: > 0 } z ? z : null;
            }

            string mode = String(node, "mode", "nearest");
            bool legacy = node.OpType == "Upsample" || opset < 11;
            string transformation = String(node, "coordinate_transformation_mode", legacy ? "asymmetric" : "half_pixel");
            string nearestMode = String(node, "nearest_mode", legacy ? "floor" : "round_prefer_floor");

            int rank = x.Rank;
            var scales = new double[rank];
            var shape = new int[rank];
            for (int d = 0; d < rank; d++)
            {
                if (sizesTensor != null)
                {
                    shape[d] = (int)sizesTensor[d];
                    scales[d] = (double)shape[d] / x.Shape[d];
                }
                else
                {
                    scales[d] = (float)scalesTensor[d];
                    shape[d] = (int)Math.Floor(x.Shape[d] * scales[d]);
                }
            }

            OnnxTensor output = x.IsFloat ? x : new OnnxTensor(x.ToFloats(), x.Shape);
            for (int d = 0; d < rank; d++)
            {
                if (shape[d] == output.Shape[d] && scales[d] == 1) continue;
                output = ResizeAxis(output, d, shape[d], scales[d], mode, transformation, nearestMode);
            }

            return output;
        }

        /// <summary>
        /// Resizes one axis; resizing the axes one after the other gives the n-linear interpolation of ONNX
        /// </summary>
        private static OnnxTensor ResizeAxis(OnnxTensor x, int axis, int size, double scale, string mode, string transformation, string nearestMode)
        {
            int inputSize = x.Shape[axis];
            int outer = OnnxTensor.Size(x.Shape[..axis]), inner = OnnxTensor.Size(x.Shape[(axis + 1)..]);
            var low = new int[size];
            var high = new int[size];
            var fraction = new double[size];
            for (int o = 0; o < size; o++)
            {
                double source = transformation switch
                {
                    "asymmetric" => o / scale,
                    "align_corners" => size == 1 ? 0 : o * (inputSize - 1.0) / (size - 1),
                    "pytorch_half_pixel" => size > 1 ? ((o + 0.5) / scale) - 0.5 : 0,
                    "tf_half_pixel_for_nn" => (o + 0.5) / scale,
                    "half_pixel" => ((o + 0.5) / scale) - 0.5,
                    _ => throw new NotSupportedException($"Resize with coordinate_transformation_mode {transformation} is not supported")
                };

                if (mode == "nearest")
                {
                    double rounded = nearestMode switch
                    {
                        "floor" => Math.Floor(source),
                        "ceil" => Math.Ceiling(source),
                        "round_prefer_ceil" => Math.Round(source, MidpointRounding.AwayFromZero),
                        _ => source - Math.Floor(source) == 0.5 ? Math.Floor(source) : Math.Round(source)
                    };
                    low[o] = high[o] = Math.Clamp((int)rounded, 0, inputSize - 1);
                }
                else if (mode == "linear")
                {
                    source = Math.Clamp(source, 0, inputSize - 1);
                    low[o] = (int)Math.Floor(source);
                    high[o] = Math.Min(low[o] + 1, inputSize - 1);
                    fraction[o] = source - low[o];
                }
                else
                {
                    throw new NotSupportedException($"Resize with mode {mode} is not supported");
                }
            }

            int[] shape = (int[])x.Shape.Clone();
            shape[axis] = size;
            var result = new float[OnnxTensor.Size(shape)];
            for (int a = 0; a < outer; a++)
            {
                for (int o = 0; o < size; o++)
                {
                    int to = ((a * size) + o) * inner, first = ((a * inputSize) + low[o]) * inner, second = ((a * inputSize) + high[o]) * inner;
                    float weight = (float)fraction[o];
                    for (int i = 0; i < inner; i++)
                    {
                        result[to + i] = weight == 0 ? x.Data[first + i] : (x.Data[first + i] * (1 - weight)) + (x.Data[second + i] * weight);
                    }
                }
            }

            return new OnnxTensor(result, shape);
        }
    }
}
