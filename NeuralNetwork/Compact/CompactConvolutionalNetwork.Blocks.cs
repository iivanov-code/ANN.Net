using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Convolutional;

namespace ANN.Net.Compact
{
    /// <summary>
    /// Operations of the group and layer normalization, squeeze-and-excitation and attention layers (operations 16 to
    /// 20). They compute what the layers compute; the matrices of their perceptrons and projections are stored with the
    /// precision and pruning of the other weights
    /// </summary>
    internal sealed partial class CompactConvolutionalNetwork
    {
        /// <summary>
        /// The operation of a normalization, squeeze-and-excitation or attention layer; null for other layers
        /// </summary>
        private static IOperation CompileBlock(IConvolutionalLayer layer, CompactOptions options) => layer switch
        {
            GroupNormalizationLayer normalization => new GroupNormalization(normalization.InputShape, normalization.Groups, normalization.Epsilon,
                                                                            Floats(normalization.Gamma), Floats(normalization.Beta), normalization.ActivationType),
            LayerNormalizationLayer normalization => new LayerNormalization(normalization.InputShape, normalization.Mode, normalization.Epsilon,
                                                                            Floats(normalization.Gamma), Floats(normalization.Beta), normalization.ActivationType),
            SqueezeExcitationLayer excitation => new SqueezeExcitation(excitation.InputShape, new Dense(excitation.Reduce), new Dense(excitation.Expand)),
            SelfAttentionLayer attention => new SelfAttention(attention.InputShape, attention.Heads, attention.Residual,
                                                              attention.Normalization == null ? null : CompileBlock(attention.Normalization, options),
                                                              new Convolution(attention.Query), new Convolution(attention.Key), new Convolution(attention.Value),
                                                              new Convolution(attention.Output)),
            ConvolutionalBlockAttentionLayer attention => new BlockAttention(attention.InputShape, Floats(attention.Weights1), Floats(attention.Biases1),
                                                                             Floats(attention.Weights2), Floats(attention.Biases2), new Convolution(attention.Spatial)),
            _ => null
        };

        /// <summary>
        /// Operations 16 to 20
        /// </summary>
        private static IOperation ReadBlock(byte kind, BinaryReader reader, WeightPrecision precision, int depth)
        {
            switch (kind)
            {
                case 16:
                {
                    Shape shape = ReadVolume(reader);
                    int groups = reader.ReadInt32();
                    float epsilon = reader.ReadSingle();
                    float[] gamma = reader.ReadArray<float>(), beta = reader.ReadArray<float>();
                    ActivationTypes activation = reader.ReadActivation();
                    CompactIO.Require(groups > 0 && shape.Channels % groups == 0 && epsilon > 0 && gamma.Length == shape.Channels && beta.Length == shape.Channels,
                                      "Invalid group normalization");
                    return new GroupNormalization(shape, groups, epsilon, gamma, beta, activation);
                }

                case 17:
                {
                    Shape shape = ReadVolume(reader);
                    var mode = (LayerNormalizationMode)reader.ReadInt32();
                    float epsilon = reader.ReadSingle();
                    float[] gamma = reader.ReadArray<float>(), beta = reader.ReadArray<float>();
                    ActivationTypes activation = reader.ReadActivation();
                    int count = mode == LayerNormalizationMode.Channels ? shape.Channels : shape.Size;
                    CompactIO.Require(Enum.IsDefined(mode) && epsilon > 0 && gamma.Length == count && beta.Length == count, "Invalid layer normalization");
                    return new LayerNormalization(shape, mode, epsilon, gamma, beta, activation);
                }

                case 18:
                {
                    Shape shape = ReadVolume(reader);
                    var reduce = ReadOperation(reader, precision, shape.Channels, depth + 1) as Dense;
                    CompactIO.Require(reduce?.InputSize == shape.Channels, "The squeeze-and-excitation block needs a dense layer from its channels");
                    var expand = ReadOperation(reader, precision, reduce.OutputSize, depth + 1) as Dense;
                    CompactIO.Require(expand?.InputSize == reduce.OutputSize && expand.OutputSize == shape.Channels,
                                      "The squeeze-and-excitation block needs a dense layer back to its channels");
                    return new SqueezeExcitation(shape, reduce, expand);
                }

                case 19:
                {
                    Shape shape = ReadVolume(reader);
                    int heads = reader.ReadInt32();
                    bool residual = reader.ReadBoolean(), normalized = reader.ReadBoolean();
                    IOperation normalization = normalized ? ReadOperation(reader, precision, shape.Size, depth + 1) : null;
                    CompactIO.Require(!normalized || (normalization is GroupNormalization && normalization.InputSize == shape.Size), "Invalid normalization of the attention");
                    var projections = new Convolution[4];
                    for (int i = 0; i < projections.Length; i++)
                    {
                        projections[i] = ReadOperation(reader, precision, shape.Size, depth + 1) as Convolution;
                        CompactIO.Require(projections[i]?.InputSize == shape.Size && projections[i].OutputSize % shape.Positions == 0, "Invalid projection of the attention");
                    }

                    int keyChannels = projections[0].OutputSize / shape.Positions;
                    CompactIO.Require(heads > 0 && projections[1].OutputSize == projections[0].OutputSize && projections[2].OutputSize == shape.Size
                                      && projections[3].OutputSize == shape.Size && keyChannels % heads == 0 && shape.Channels % heads == 0,
                                      "The projections of the attention do not fit its heads");
                    return new SelfAttention(shape, heads, residual, normalization, projections[0], projections[1], projections[2], projections[3]);
                }

                case 20:
                {
                    Shape shape = ReadVolume(reader);
                    float[] weights1 = reader.ReadArray<float>(), biases1 = reader.ReadArray<float>(), weights2 = reader.ReadArray<float>(), biases2 = reader.ReadArray<float>();
                    int hidden = biases1.Length;
                    CompactIO.Require(hidden > 0 && weights1.Length == hidden * shape.Channels && weights2.Length == shape.Channels * hidden && biases2.Length == shape.Channels,
                                      "Invalid channel attention");
                    var spatial = ReadOperation(reader, precision, 2 * shape.Positions, depth + 1) as Convolution;
                    CompactIO.Require(spatial?.InputSize == 2 * shape.Positions && spatial.OutputSize == shape.Positions, "Invalid spatial attention");
                    return new BlockAttention(shape, weights1, biases1, weights2, biases2, spatial);
                }

                default:
                    throw new InvalidDataException($"Unknown operation {kind}");
            }
        }

        /// <summary>
        /// Mean and inverse deviation of <paramref name="length"/> values <paramref name="step"/> apart from
        /// <paramref name="start"/>, as the trainable layers compute them
        /// </summary>
        private static (double Mean, double Inverse) Statistics(float[] values, int start, int length, int step, float epsilon)
        {
            double sum = 0, squares = 0;
            for (int k = 0, i = start; k < length; k++, i += step) sum += values[i];
            double mean = sum / length;
            for (int k = 0, i = start; k < length; k++, i += step)
            {
                double deviation = values[i] - mean;
                squares += deviation * deviation;
            }

            return (mean, 1 / Math.Sqrt((squares / length) + epsilon));
        }

        private sealed class GroupNormalization : IOperation
        {
            private readonly Shape shape;
            private readonly int groups;
            private readonly float epsilon;
            private readonly float[] gamma, beta;
            private readonly CompactActivation activation;

            public GroupNormalization(Shape shape, int groups, float epsilon, float[] gamma, float[] beta, ActivationTypes activationType)
            {
                this.shape = shape;
                this.groups = groups;
                this.epsilon = epsilon;
                this.gamma = gamma;
                this.beta = beta;
                activation = Function(activationType);
            }

            public int InputSize => shape.Size;

            public int OutputSize => shape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)16);
                WriteVolume(writer, shape);
                writer.Write(groups);
                writer.Write(epsilon);
                writer.WriteArray(gamma);
                writer.WriteArray(beta);
                writer.Write((int)activation.Type);
            }

            public long ParameterCount => gamma.Length + beta.Length;

            public long SizeInBytes => 4L * ParameterCount;

            public int Count => 1;

            public float[] Run(float[] input, bool parallel)
            {
                int positions = shape.Positions, size = shape.Channels / groups * positions;
                var result = new float[input.Length];
                for (int g = 0; g < groups; g++)
                {
                    (double mean, double inverse) = Statistics(input, g * size, size, 1, epsilon);
                    for (int i = g * size; i < (g + 1) * size; i++)
                    {
                        int c = i / positions;
                        result[i] = (gamma[c] * (float)((input[i] - mean) * inverse)) + beta[c];
                    }
                }

                Activate(activation, result);
                return result;
            }
        }

        private sealed class LayerNormalization : IOperation
        {
            private readonly Shape shape;
            private readonly LayerNormalizationMode mode;
            private readonly float epsilon;
            private readonly float[] gamma, beta;
            private readonly CompactActivation activation;

            public LayerNormalization(Shape shape, LayerNormalizationMode mode, float epsilon, float[] gamma, float[] beta, ActivationTypes activationType)
            {
                this.shape = shape;
                this.mode = mode;
                this.epsilon = epsilon;
                this.gamma = gamma;
                this.beta = beta;
                activation = Function(activationType);
            }

            public int InputSize => shape.Size;

            public int OutputSize => shape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)17);
                WriteVolume(writer, shape);
                writer.Write((int)mode);
                writer.Write(epsilon);
                writer.WriteArray(gamma);
                writer.WriteArray(beta);
                writer.Write((int)activation.Type);
            }

            public long ParameterCount => gamma.Length + beta.Length;

            public long SizeInBytes => 4L * ParameterCount;

            public int Count => 1;

            public float[] Run(float[] input, bool parallel)
            {
                bool channels = mode == LayerNormalizationMode.Channels;
                int positions = shape.Positions;
                (int count, int length, int step) = channels ? (positions, shape.Channels, positions) : (1, shape.Size, 1);
                var result = new float[input.Length];
                for (int g = 0; g < count; g++)
                {
                    int start = channels ? g : 0;
                    (double mean, double inverse) = Statistics(input, start, length, step, epsilon);
                    for (int k = 0, i = start; k < length; k++, i += step)
                    {
                        int a = channels ? i / positions : i;
                        result[i] = (gamma[a] * (float)((input[i] - mean) * inverse)) + beta[a];
                    }
                }

                Activate(activation, result);
                return result;
            }
        }

        private sealed class SqueezeExcitation : IOperation
        {
            private readonly Shape shape;
            private readonly Dense reduce, expand;

            public SqueezeExcitation(Shape shape, Dense reduce, Dense expand)
            {
                this.shape = shape;
                this.reduce = reduce;
                this.expand = expand;
            }

            public int InputSize => shape.Size;

            public int OutputSize => shape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)18);
                WriteVolume(writer, shape);
                reduce.Write(writer);
                expand.Write(writer);
            }

            public IEnumerable<float[]> Weights => reduce.Weights.Concat(expand.Weights);

            public void Seal(float threshold, WeightPrecision precision)
            {
                reduce.Seal(threshold, precision);
                expand.Seal(threshold, precision);
            }

            public long ParameterCount => reduce.ParameterCount + expand.ParameterCount;

            public long SizeInBytes => reduce.SizeInBytes + expand.SizeInBytes;

            public int Count => 3;

            public float[] Run(float[] input, bool parallel)
            {
                int positions = shape.Positions;
                var averages = new float[shape.Channels];
                for (int c = 0; c < averages.Length; c++)
                {
                    double sum = 0;
                    for (int i = c * positions; i < (c + 1) * positions; i++) sum += input[i];
                    averages[c] = (float)(sum / positions);
                }

                float[] scales = expand.Run(reduce.Run(averages, parallel), parallel);
                var result = new float[input.Length];
                for (int i = 0; i < result.Length; i++) result[i] = input[i] * scales[i / positions];
                return result;
            }
        }

        private sealed class SelfAttention : IOperation
        {
            private readonly Shape shape;
            private readonly int heads;
            private readonly bool residual;
            private readonly IOperation normalization;
            private readonly Convolution query, key, value, output;

            public SelfAttention(Shape shape, int heads, bool residual, IOperation normalization, Convolution query, Convolution key, Convolution value, Convolution output)
            {
                this.shape = shape;
                this.heads = heads;
                this.residual = residual;
                this.normalization = normalization;
                this.query = query;
                this.key = key;
                this.value = value;
                this.output = output;
            }

            private IEnumerable<IOperation> Inner => normalization == null
                ? new IOperation[] { query, key, value, output }
                : new[] { normalization, query, key, value, output };

            public int InputSize => shape.Size;

            public int OutputSize => shape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)19);
                WriteVolume(writer, shape);
                writer.Write(heads);
                writer.Write(residual);
                writer.Write(normalization != null);
                foreach (IOperation operation in Inner) operation.Write(writer);
            }

            public IEnumerable<float[]> Weights => Inner.SelectMany(x => x.Weights);

            public void Seal(float threshold, WeightPrecision precision)
            {
                foreach (IOperation operation in Inner) operation.Seal(threshold, precision);
            }

            public long ParameterCount => Inner.Sum(x => x.ParameterCount);

            public long SizeInBytes => Inner.Sum(x => x.SizeInBytes);

            public int Count => 1 + Inner.Sum(x => x.Count);

            public float[] Run(float[] input, bool parallel)
            {
                float[] normalized = normalization?.Run(input, parallel) ?? input;
                int positions = shape.Positions;
                float[] mixed = SelfAttentionLayer.Attend(query.Run(normalized, parallel), key.Run(normalized, parallel), value.Run(normalized, parallel),
                                                          new float[heads * positions * positions], heads, positions);
                float[] result = output.Run(mixed, parallel);
                if (residual)
                {
                    for (int i = 0; i < result.Length; i++) result[i] += input[i];
                }

                return result;
            }
        }

        private sealed class BlockAttention : IOperation
        {
            private readonly Shape shape;
            private readonly float[] weights1, biases1, weights2, biases2;
            private readonly Convolution spatial;

            public BlockAttention(Shape shape, float[] weights1, float[] biases1, float[] weights2, float[] biases2, Convolution spatial)
            {
                this.shape = shape;
                this.weights1 = weights1;
                this.biases1 = biases1;
                this.weights2 = weights2;
                this.biases2 = biases2;
                this.spatial = spatial;
            }

            public int InputSize => shape.Size;

            public int OutputSize => shape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)20);
                WriteVolume(writer, shape);
                writer.WriteArray(weights1);
                writer.WriteArray(biases1);
                writer.WriteArray(weights2);
                writer.WriteArray(biases2);
                spatial.Write(writer);
            }

            public IEnumerable<float[]> Weights => spatial.Weights;

            public void Seal(float threshold, WeightPrecision precision) => spatial.Seal(threshold, precision);

            public long ParameterCount => weights1.Length + biases1.Length + weights2.Length + biases2.Length + spatial.ParameterCount;

            public long SizeInBytes => (4L * (weights1.Length + biases1.Length + weights2.Length + biases2.Length)) + spatial.SizeInBytes;

            public int Count => 2;

            public float[] Run(float[] input, bool parallel)
            {
                int channels = shape.Channels, positions = shape.Positions, hidden = biases1.Length;
                var logits = new double[channels];
                for (int b = 0; b < 2; b++)
                {
                    var pooled = new double[channels];
                    for (int c = 0; c < channels; c++)
                    {
                        double sum = 0;
                        float max = input[c * positions];
                        for (int i = c * positions; i < (c + 1) * positions; i++)
                        {
                            sum += input[i];
                            max = Math.Max(max, input[i]);
                        }

                        pooled[c] = b == 0 ? sum / positions : max;
                    }

                    var activated = new double[hidden];
                    for (int j = 0; j < hidden; j++)
                    {
                        double sum = biases1[j];
                        for (int c = 0; c < channels; c++) sum += weights1[(j * channels) + c] * pooled[c];
                        activated[j] = Math.Max(0, sum);
                    }

                    for (int c = 0; c < channels; c++)
                    {
                        double sum = biases2[c];
                        for (int j = 0; j < hidden; j++) sum += weights2[(c * hidden) + j] * activated[j];
                        logits[c] += sum;
                    }
                }

                var scaled = new float[input.Length];
                for (int c = 0; c < channels; c++)
                {
                    double scale = 1 / (1 + Math.Exp(-logits[c]));
                    for (int i = c * positions; i < (c + 1) * positions; i++) scaled[i] = (float)(input[i] * scale);
                }

                var map = new float[2 * positions];
                for (int p = 0; p < positions; p++)
                {
                    double sum = 0;
                    float max = scaled[p];
                    for (int c = 0; c < channels; c++)
                    {
                        float v = scaled[(c * positions) + p];
                        sum += v;
                        max = Math.Max(max, v);
                    }

                    map[p] = (float)(sum / channels);
                    map[positions + p] = max;
                }

                float[] scales = spatial.Run(map, parallel);
                for (int i = 0; i < scaled.Length; i++) scaled[i] *= scales[i % positions];
                return scaled;
            }
        }
    }
}
