using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    internal sealed partial class ConvolutionalOnnxBuilder
    {
        /// <summary>
        /// Operators of the normalization, squeeze-and-excitation and attention layers, all of opset 13; null for other
        /// layers. Group normalization is a Reshape to [batch, groups, values], InstanceNormalization and a Reshape back,
        /// then Mul and Add with the scale and shift per channel (instance normalization is one InstanceNormalization);
        /// layer normalization the same over one group, or over the channels of every position after a Transpose;
        /// squeeze-and-excitation GlobalAveragePool, MatMul + Add, the activation, MatMul + Add, Sigmoid and Mul;
        /// self-attention 1x1 Conv projections, Reshape, Transpose, MatMul, Softmax, MatMul, the output Conv and Add; CBAM
        /// GlobalAveragePool and GlobalMaxPool through shared 1x1 Conv layers, Sigmoid and Mul, then ReduceMean and
        /// ReduceMax over the channels, Concat, Conv, Sigmoid and Mul
        /// </summary>
        private string EmitBlock(IConvolutionalLayer layer, string value, ref int rank)
        {
            switch (layer)
            {
                case GroupNormalizationLayer normalization:
                {
                    value = Spatial(value, layer.InputShape, Natural(layer.InputShape, rank), ref rank);
                    Shape shape = layer.InputShape;
                    if (normalization.Groups == shape.Channels)
                    {
                        value = graph.Node("InstanceNormalization", new[]
                        {
                            value,
                            graph.FloatTensor("in_scale", Floats(normalization.Gamma), shape.Channels),
                            graph.FloatTensor("in_bias", Floats(normalization.Beta), shape.Channels)
                        }, OnnxGraph.FloatAttribute("epsilon", normalization.Epsilon));
                        return OnnxActivations.Apply(graph, value, normalization.ActivationType);
                    }

                    value = Normalize(value, shape, rank, normalization.Groups, normalization.Epsilon);
                    value = Affine(value, Floats(normalization.Gamma), Floats(normalization.Beta), ChannelDims(shape, rank));
                    return OnnxActivations.Apply(graph, value, normalization.ActivationType);
                }

                case LayerNormalizationLayer normalization:
                {
                    value = Spatial(value, layer.InputShape, Natural(layer.InputShape, rank), ref rank);
                    Shape shape = layer.InputShape;
                    if (normalization.Mode == LayerNormalizationMode.AllFeatures)
                    {
                        value = Normalize(value, shape, rank, 1, normalization.Epsilon);
                        long[] dims = ValueDims(shape, rank);
                        value = Affine(value, Floats(normalization.Gamma), Floats(normalization.Beta), dims);
                        return OnnxActivations.Apply(graph, value, normalization.ActivationType);
                    }

                    // [batch, channels, positions] → [batch, positions, channels]: every position is an instance whose
                    // values are its channels
                    long[] perm = { 0, 2, 1 };
                    value = graph.Node("Reshape", new[] { value, graph.Int64s("ln_shape", 0, shape.Channels, shape.Positions) });
                    value = graph.Node("Transpose", new[] { value }, OnnxGraph.IntsAttribute("perm", perm));
                    value = graph.Node("InstanceNormalization", new[]
                    {
                        value,
                        graph.FloatTensor("ln_ones", Enumerable.Repeat(1f, shape.Positions).ToArray(), shape.Positions),
                        graph.FloatTensor("ln_zeros", new float[shape.Positions], shape.Positions)
                    }, OnnxGraph.FloatAttribute("epsilon", normalization.Epsilon));

                    // the scale and shift broadcast along the channels, the last axis now
                    value = Affine(value, Floats(normalization.Gamma), Floats(normalization.Beta), new long[] { shape.Channels });
                    value = graph.Node("Transpose", new[] { value }, OnnxGraph.IntsAttribute("perm", perm));
                    value = Reshape(value, shape, rank);
                    return OnnxActivations.Apply(graph, value, normalization.ActivationType);
                }

                case SqueezeExcitationLayer excitation:
                {
                    value = Spatial(value, layer.InputShape, Natural(layer.InputShape, rank), ref rank);
                    int inner = rank;
                    string scales = graph.Node("GlobalAveragePool", new[] { value });
                    scales = Emit(excitation.Reduce, scales, ref inner);
                    scales = Emit(excitation.Expand, scales, ref inner);
                    long[] dims = new long[] { 0, layer.InputShape.Channels }.Concat(Enumerable.Repeat(1L, rank - 2)).ToArray();
                    scales = graph.Node("Reshape", new[] { scales, graph.Int64Tensor("se_shape", dims, dims.Length) });
                    return graph.Node("Mul", new[] { value, scales });
                }

                case SelfAttentionLayer attention:
                    return Attention(attention, value, ref rank);

                case ConvolutionalBlockAttentionLayer attention:
                    return BlockAttention(attention, value, ref rank);

                default:
                    return null;
            }
        }

        /// <summary>
        /// The dimensions after the batch of a value of <paramref name="rank"/>
        /// </summary>
        private static long[] ValueDims(Shape shape, int rank) => rank == Volume
            ? new long[] { shape.Channels, shape.Depth, shape.Height, shape.Width }
            : new long[] { shape.Channels, shape.Height, shape.Width };

        /// <summary>
        /// [channels, 1, 1] or [channels, 1, 1, 1]: one value per channel that broadcasts over the positions
        /// </summary>
        private static long[] ChannelDims(Shape shape, int rank) => new long[] { shape.Channels }.Concat(Enumerable.Repeat(1L, rank - 2)).ToArray();

        /// <summary>
        /// Normalizes every group of neighbouring channels over its values, without scale and shift: Reshape to [batch,
        /// groups, values], InstanceNormalization and a Reshape back
        /// </summary>
        private string Normalize(string value, Shape shape, int rank, int groups, float epsilon)
        {
            value = graph.Node("Reshape", new[] { value, graph.Int64s("gn_shape", 0, groups, -1) });
            value = graph.Node("InstanceNormalization", new[]
            {
                value,
                graph.FloatTensor("gn_ones", Enumerable.Repeat(1f, groups).ToArray(), groups),
                graph.FloatTensor("gn_zeros", new float[groups], groups)
            }, OnnxGraph.FloatAttribute("epsilon", epsilon));
            return Reshape(value, shape, rank);
        }

        private string Affine(string value, float[] scale, float[] shift, long[] dims)
        {
            value = graph.Node("Mul", new[] { value, graph.FloatTensor("norm_scale", scale, dims) });
            return graph.Node("Add", new[] { value, graph.FloatTensor("norm_shift", shift, dims) });
        }

        private string Attention(SelfAttentionLayer attention, string value, ref int rank)
        {
            Shape shape = attention.InputShape;
            value = Spatial(value, shape, shape.Depth > 1 ? Volume : Image, ref rank);
            int inner = rank;
            string normalized = attention.Normalization == null ? value : Emit(attention.Normalization, value, ref inner);
            string query = Emit(attention.Query, normalized, ref inner);
            string key = Emit(attention.Key, normalized, ref inner);
            string values = Emit(attention.Value, normalized, ref inner);

            int heads = attention.Heads, keys = attention.KeyChannels / heads, channels = shape.Channels / heads, positions = shape.Positions;
            long[] swap = { 0, 1, 3, 2 };

            // queries [batch, heads, positions, keys] times keys [batch, heads, keys, positions]
            query = graph.Node("Reshape", new[] { query, graph.Int64s("attn_q_shape", 0, heads, keys, positions) });
            query = graph.Node("Transpose", new[] { query }, OnnxGraph.IntsAttribute("perm", swap));
            key = graph.Node("Reshape", new[] { key, graph.Int64s("attn_k_shape", 0, heads, keys, positions) });
            string scores = graph.Node("MatMul", new[] { query, key });
            scores = graph.Node("Mul", new[] { scores, graph.Scalar((float)(1 / Math.Sqrt(keys))) });
            string weights = graph.Node("Softmax", new[] { scores }, OnnxGraph.IntAttribute("axis", 3));

            // the weights [batch, heads, positions, positions] mix the values [batch, heads, positions, channels]
            values = graph.Node("Reshape", new[] { values, graph.Int64s("attn_v_shape", 0, heads, channels, positions) });
            values = graph.Node("Transpose", new[] { values }, OnnxGraph.IntsAttribute("perm", swap));
            string mixed = graph.Node("MatMul", new[] { weights, values });
            mixed = graph.Node("Transpose", new[] { mixed }, OnnxGraph.IntsAttribute("perm", swap));
            mixed = Reshape(mixed, shape, rank);

            string output = Emit(attention.Output, mixed, ref inner);
            return attention.Residual ? graph.Node("Add", new[] { output, value }) : output;
        }

        private string BlockAttention(ConvolutionalBlockAttentionLayer attention, string value, ref int rank)
        {
            Shape shape = attention.InputShape;
            value = Spatial(value, shape, shape.Depth > 1 ? Volume : Image, ref rank);
            int hidden = attention.HiddenChannels, channels = shape.Channels;
            long[] ones = Enumerable.Repeat(1L, rank - 2).ToArray();
            string weights1 = graph.FloatTensor("cbam_w1", Floats(attention.Weights1), new long[] { hidden, channels }.Concat(ones).ToArray());
            string biases1 = graph.FloatTensor("cbam_b1", Floats(attention.Biases1), hidden);
            string weights2 = graph.FloatTensor("cbam_w2", Floats(attention.Weights2), new long[] { channels, hidden }.Concat(ones).ToArray());
            string biases2 = graph.FloatTensor("cbam_b2", Floats(attention.Biases2), channels);

            string Perceptron(string pooled)
            {
                string h = graph.Node("Relu", new[] { graph.Node("Conv", new[] { pooled, weights1, biases1 }) });
                return graph.Node("Conv", new[] { h, weights2, biases2 });
            }

            string logits = graph.Node("Add", new[]
            {
                Perceptron(graph.Node("GlobalAveragePool", new[] { value })),
                Perceptron(graph.Node("GlobalMaxPool", new[] { value }))
            });
            string scaled = graph.Node("Mul", new[] { value, graph.Node("Sigmoid", new[] { logits }) });

            Action<ProtoWriter> overChannels = OnnxGraph.Attributes(OnnxGraph.IntsAttribute("axes", 1), OnnxGraph.IntAttribute("keepdims", 1));
            string map = graph.Node("Concat", new[]
            {
                graph.Node("ReduceMean", new[] { scaled }, overChannels),
                graph.Node("ReduceMax", new[] { scaled }, overChannels)
            }, OnnxGraph.IntAttribute("axis", 1));
            int inner = rank;
            string scales = Emit(attention.Spatial, map, ref inner);
            return graph.Node("Mul", new[] { scaled, scales });
        }
    }
}
