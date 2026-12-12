using System;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Conv, ConvTranspose, MaxPool and AveragePool over three or more spatial axes, such as volumes [N, C, D, H, W]
    /// (one and two spatial axes keep their own loops)
    /// </summary>
    internal static partial class OnnxOperators
    {
        /// <summary>
        /// For every kernel position and every window position, the position inside one plane of
        /// <paramref name="extent"/> that the window reads (or, for transposed convolutions, writes), or -1 where it
        /// falls outside; and for every window position the number of kernel positions inside the plane widened by
        /// <paramref name="begin"/> and <paramref name="end"/> (the divisor of average pools that count the padding)
        /// </summary>
        private static (int[][] Map, int[] Padded) WindowMap(int[] extent, int[] kernel, int[] strides, int[] dilations, int[] begin, int[] end, int[] windows)
        {
            int axes = extent.Length;
            int kernels = OnnxTensor.Size(kernel), positions = OnnxTensor.Size(windows);
            int[] planeStrides = Strides(extent);
            var map = new int[kernels][];
            var padded = new int[positions];
            var k = new int[axes];
            for (int kernelIndex = 0; kernelIndex < kernels; kernelIndex++)
            {
                int[] row = map[kernelIndex] = new int[positions];
                var o = new int[axes];
                for (int position = 0; position < positions; position++)
                {
                    int offset = 0;
                    bool inside = true, insidePadding = true;
                    for (int d = 0; d < axes; d++)
                    {
                        int i = (o[d] * strides[d]) - begin[d] + (k[d] * dilations[d]);
                        if (i < 0 || i >= extent[d]) inside = false;
                        if (i < -begin[d] || i >= extent[d] + end[d]) insidePadding = false;
                        offset += i * planeStrides[d];
                    }

                    row[position] = inside ? offset : -1;
                    if (insidePadding) padded[position]++;
                    Increment(o, windows);
                }

                Increment(k, kernel);
            }

            return (map, padded);
        }

        /// <summary>
        /// Moves a row-major multi-index one position on
        /// </summary>
        private static void Increment(int[] index, int[] shape)
        {
            for (int d = index.Length - 1; d >= 0; d--)
            {
                if (++index[d] < shape[d]) return;
                index[d] = 0;
            }
        }

        private static OnnxTensor ConvolutionNd(OnnxNode node, OnnxTensor x, OnnxTensor w, OnnxTensor b)
        {
            int batch = x.Shape[0], channels = x.Shape[1], filters = w.Shape[0], groups = (int)Int(node, "group", 1);
            int channelsPerGroup = channels / groups, filtersPerGroup = filters / groups;
            if (w.Rank != x.Rank || w.Shape[1] != channelsPerGroup) throw new InvalidOperationException("The weights of Conv do not match its input channels and groups");

            Window window = Geometry(node, x.Shape[2..], w.Shape[2..]);
            var (map, _) = WindowMap(window.Input, window.Kernel, window.Strides, window.Dilations, window.Begin, window.End, window.Output);
            int planeIn = OnnxTensor.Size(window.Input), planeOut = OnnxTensor.Size(window.Output), kernels = map.Length;

            float[] input = x.ToFloats(), weights = w.ToFloats(), biases = b?.ToFloats();
            var result = new float[batch * filters * planeOut];
            for (int n = 0; n < batch; n++)
            {
                for (int f = 0; f < filters; f++)
                {
                    int group = f / filtersPerGroup;
                    Span<float> plane = result.AsSpan(((n * filters) + f) * planeOut, planeOut);
                    if (biases != null) plane.Fill(biases[f]);

                    for (int c = 0; c < channelsPerGroup; c++)
                    {
                        int inputOffset = ((n * channels) + (group * channelsPerGroup) + c) * planeIn;
                        for (int k = 0; k < kernels; k++)
                        {
                            float weight = weights[(((f * channelsPerGroup) + c) * kernels) + k];
                            int[] positions = map[k];
                            for (int o = 0; o < planeOut; o++)
                            {
                                if (positions[o] >= 0) plane[o] += weight * input[inputOffset + positions[o]];
                            }
                        }
                    }
                }
            }

            return new OnnxTensor(result, new[] { batch, filters }.Concat(window.Output).ToArray());
        }

        private static OnnxTensor TransposedConvolutionNd(OnnxNode node, OnnxTensor x, OnnxTensor w, OnnxTensor b)
        {
            int batch = x.Shape[0], channels = x.Shape[1], groups = (int)Int(node, "group", 1);
            int channelsPerGroup = channels / groups, filtersPerGroup = w.Shape[1], filters = filtersPerGroup * groups;
            if (w.Rank != x.Rank || w.Shape[0] != channels) throw new InvalidOperationException("The weights of ConvTranspose do not match its input channels");

            int[] kernel = w.Shape[2..], spatial = x.Shape[2..];
            var (strides, dilations, begin, size) = TransposedGeometry(node, x, kernel);

            // every input position scatters into the output positions its kernel covers
            var (map, _) = WindowMap(size, kernel, strides, dilations, begin, new int[size.Length], spatial);
            int planeIn = OnnxTensor.Size(spatial), planeOut = OnnxTensor.Size(size), kernels = map.Length;

            float[] input = x.ToFloats(), weights = w.ToFloats(), biases = b?.ToFloats();
            var result = new float[batch * filters * planeOut];
            for (int n = 0; n < batch; n++)
            {
                for (int f = 0; f < filters; f++)
                {
                    if (biases != null) result.AsSpan(((n * filters) + f) * planeOut, planeOut).Fill(biases[f]);
                }

                for (int c = 0; c < channels; c++)
                {
                    int group = c / channelsPerGroup;
                    ReadOnlySpan<float> plane = input.AsSpan(((n * channels) + c) * planeIn, planeIn);
                    for (int fg = 0; fg < filtersPerGroup; fg++)
                    {
                        Span<float> output = result.AsSpan(((n * filters) + (group * filtersPerGroup) + fg) * planeOut, planeOut);
                        for (int k = 0; k < kernels; k++)
                        {
                            float weight = weights[(((c * filtersPerGroup) + fg) * kernels) + k];
                            int[] positions = map[k];
                            for (int i = 0; i < planeIn; i++)
                            {
                                if (positions[i] >= 0) output[positions[i]] += weight * plane[i];
                            }
                        }
                    }
                }
            }

            return new OnnxTensor(result, new[] { batch, filters }.Concat(size).ToArray());
        }

        private static OnnxTensor PoolNd(OnnxNode node, OnnxTensor x, bool max)
        {
            int[] kernelShape = Ints(node, "kernel_shape")?.Select(v => (int)v).ToArray() ?? throw new InvalidOperationException("Pools need kernel_shape");
            Window window = Geometry(node, x.Shape[2..], kernelShape, Int(node, "ceil_mode", 0) != 0);
            bool includePadding = Int(node, "count_include_pad", 0) != 0;
            var (map, padded) = WindowMap(window.Input, window.Kernel, window.Strides, window.Dilations, window.Begin, window.End, window.Output);
            int planes = x.Shape[0] * x.Shape[1], planeIn = OnnxTensor.Size(window.Input), planeOut = OnnxTensor.Size(window.Output);

            float[] input = x.ToFloats();
            var result = new float[planes * planeOut];
            for (int plane = 0; plane < planes; plane++)
            {
                int inputOffset = plane * planeIn;
                for (int o = 0; o < planeOut; o++)
                {
                    float best = float.NegativeInfinity;
                    double sum = 0;
                    int count = 0;
                    foreach (int[] positions in map)
                    {
                        if (positions[o] < 0) continue;
                        float value = input[inputOffset + positions[o]];
                        best = Math.Max(best, value);
                        sum += value;
                        count++;
                    }

                    result[(plane * planeOut) + o] = max ? best : (float)(sum / (includePadding ? padded[o] : Math.Max(count, 1)));
                }
            }

            return new OnnxTensor(result, new[] { x.Shape[0], x.Shape[1] }.Concat(window.Output).ToArray());
        }
    }
}
