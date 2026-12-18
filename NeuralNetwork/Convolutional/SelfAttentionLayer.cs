using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Self-attention over the positions of a feature map: the input, group normalized when <see cref="Normalization"/>
    /// is set, is projected by the 1x1 convolutions <see cref="Query"/>, <see cref="Key"/> and <see cref="Value"/>; for
    /// every head and position i, a_i = softmax_m(q_i · k_m / √(key values per head)) mixes the values of all positions m,
    /// <see cref="Output"/> projects the mixed values, and the input is added when <see cref="Residual"/> is set
    /// </summary>
    [Serializable]
    internal sealed class SelfAttentionLayer : IConvolutionalLayer
    {
        private float[] queries, keys, values, mixed;

        /// <summary>
        /// Attention weights of every head: head, query position, key position
        /// </summary>
        private float[] weights;

        public SelfAttentionLayer(Shape shape, int heads, int keyChannels, int normalizationGroups, bool residual, OptimizerTypes optimizerType,
                                  WeightInitType initializationType, ICollection<LearningRateOptimizer> optimizers)
        {
            keyChannels = keyChannels == 0 ? shape.Channels : keyChannels;
            if (heads < 1 || keyChannels % heads != 0 || shape.Channels % heads != 0)
                throw new ArgumentOutOfRangeException(nameof(heads), heads, $"Must divide the {keyChannels} key channels and the {shape.Channels} channels");
            if (keyChannels < 1) throw new ArgumentOutOfRangeException(nameof(keyChannels), keyChannels, "Must be at least 1");
            if (normalizationGroups < 0) throw new ArgumentOutOfRangeException(nameof(normalizationGroups), normalizationGroups, "Must not be negative");

            InputShape = shape;
            OutputShape = shape;
            Heads = heads;
            Residual = residual;
            if (normalizationGroups > 0)
            {
                Normalization = new GroupNormalizationLayer(shape, normalizationGroups, 1e-5f, ActivationTypes.Identity, optimizerType, optimizers);
            }

            Query = Projection(shape, keyChannels, optimizerType, initializationType, optimizers);
            Key = Projection(shape, keyChannels, optimizerType, initializationType, optimizers);
            Value = Projection(shape, shape.Channels, optimizerType, initializationType, optimizers);
            Output = Projection(shape, shape.Channels, optimizerType, initializationType, optimizers);
        }

        private SelfAttentionLayer(SelfAttentionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Heads = master.Heads;
            Residual = master.Residual;
            Normalization = (GroupNormalizationLayer)master.Normalization?.Replicate(context);
            Query = (ConvolutionLayer)master.Query.Replicate(context);
            Key = (ConvolutionLayer)master.Key.Replicate(context);
            Value = (ConvolutionLayer)master.Value.Replicate(context);
            Output = (ConvolutionLayer)master.Output.Replicate(context);
        }

        /// <summary>
        /// A 1x1 (1x1x1 on volumes) convolution with bias and without activation: a matrix applied to the channels of every position
        /// </summary>
        private static ConvolutionLayer Projection(Shape shape, int filters, OptimizerTypes optimizerType, WeightInitType initializationType,
                                                  ICollection<LearningRateOptimizer> optimizers)
        {
            return new ConvolutionLayer(shape, filters, 1, 1, 0, 1, 1, shape.Depth != 1, ActivationTypes.Identity, optimizerType, initializationType, optimizers);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new SelfAttentionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int Heads { get; }

        public bool Residual { get; }

        /// <summary>
        /// Values of every query and key
        /// </summary>
        public int KeyChannels => Query.OutputShape.Channels;

        /// <summary>
        /// Group normalization of the input before the projections, or null
        /// </summary>
        public GroupNormalizationLayer Normalization { get; }

        public ConvolutionLayer Query { get; }

        public ConvolutionLayer Key { get; }

        public ConvolutionLayer Value { get; }

        public ConvolutionLayer Output { get; }

        /// <summary>
        /// The layers with weights in the order they are saved: the normalization, if any, and the four projections
        /// </summary>
        public IReadOnlyList<IConvolutionalLayer> Inner => Normalization == null
            ? new IConvolutionalLayer[] { Query, Key, Value, Output }
            : new IConvolutionalLayer[] { Normalization, Query, Key, Value, Output };

        private static float[] Floats(Quad[] values) => Array.ConvertAll(values, x => (float)x);

        public Quad[] Propagate(Quad[] input)
        {
            Quad[] normalized = Normalization?.Propagate(input) ?? input;
            queries = Floats(Query.Propagate(normalized));
            keys = Floats(Key.Propagate(normalized));
            values = Floats(Value.Propagate(normalized));

            int positions = InputShape.Positions;
            weights = new float[Heads * positions * positions];
            mixed = Attend(queries, keys, values, weights, Heads, positions);

            Quad[] output = Output.Propagate(Array.ConvertAll(mixed, x => (Quad)x));
            if (Residual)
            {
                for (int i = 0; i < output.Length; i++) output[i] += input[i];
            }

            return output;
        }

        /// <summary>
        /// The mixed values, channels x positions, of queries and keys of k x positions and values of c x positions;
        /// <paramref name="attention"/> receives the soft-max weights of every head, query position and key position
        /// </summary>
        internal static float[] Attend(float[] queries, float[] keys, float[] values, float[] attention, int heads, int positions)
        {
            int keyChannels = queries.Length / positions, channels = values.Length / positions;
            int keysPerHead = keyChannels / heads, valuesPerHead = channels / heads;
            double scale = 1 / Math.Sqrt(keysPerHead);
            var result = new float[values.Length];
            var scores = new double[positions];

            for (int h = 0; h < heads; h++)
            {
                for (int i = 0; i < positions; i++)
                {
                    double max = double.NegativeInfinity;
                    for (int m = 0; m < positions; m++)
                    {
                        double dot = 0;
                        for (int d = h * keysPerHead; d < (h + 1) * keysPerHead; d++) dot += queries[(d * positions) + i] * keys[(d * positions) + m];
                        scores[m] = dot * scale;
                        max = Math.Max(max, scores[m]);
                    }

                    double total = 0;
                    for (int m = 0; m < positions; m++)
                    {
                        scores[m] = Math.Exp(scores[m] - max);
                        total += scores[m];
                    }

                    int row = ((h * positions) + i) * positions;
                    for (int m = 0; m < positions; m++) attention[row + m] = (float)(scores[m] / total);

                    for (int c = h * valuesPerHead; c < (h + 1) * valuesPerHead; c++)
                    {
                        double sum = 0;
                        for (int m = 0; m < positions; m++) sum += attention[row + m] * values[(c * positions) + m];
                        result[(c * positions) + i] = (float)sum;
                    }
                }
            }

            return result;
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (weights == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int positions = InputShape.Positions, keyChannels = KeyChannels, channels = InputShape.Channels;
            int keysPerHead = keyChannels / Heads, valuesPerHead = channels / Heads;
            double scale = 1 / Math.Sqrt(keysPerHead);

            Quad[] mixedGradient = Output.Backpropagate(outputGradient);
            var queryGradient = new double[queries.Length];
            var keyGradient = new double[keys.Length];
            var valueGradient = new double[values.Length];
            var weightGradient = new double[positions];

            for (int h = 0; h < Heads; h++)
            {
                for (int i = 0; i < positions; i++)
                {
                    int row = ((h * positions) + i) * positions;

                    // the gradient of every attention weight of query i, and through the mixing that of the values
                    double weighted = 0;
                    for (int m = 0; m < positions; m++)
                    {
                        double sum = 0;
                        for (int c = h * valuesPerHead; c < (h + 1) * valuesPerHead; c++)
                        {
                            float upstream = mixedGradient[(c * positions) + i];
                            sum += upstream * values[(c * positions) + m];
                            valueGradient[(c * positions) + m] += weights[row + m] * upstream;
                        }

                        weightGradient[m] = sum;
                        weighted += weights[row + m] * sum;
                    }

                    // through the soft-max to the scaled dot products, and to the query and the keys
                    for (int m = 0; m < positions; m++)
                    {
                        double score = weights[row + m] * (weightGradient[m] - weighted) * scale;
                        if (score == 0) continue;

                        for (int d = h * keysPerHead; d < (h + 1) * keysPerHead; d++)
                        {
                            queryGradient[(d * positions) + i] += score * keys[(d * positions) + m];
                            keyGradient[(d * positions) + m] += score * queries[(d * positions) + i];
                        }
                    }
                }
            }

            Quad[] fromQuery = Query.Backpropagate(Array.ConvertAll(queryGradient, x => (Quad)x));
            Quad[] fromKey = Key.Backpropagate(Array.ConvertAll(keyGradient, x => (Quad)x));
            Quad[] fromValue = Value.Backpropagate(Array.ConvertAll(valueGradient, x => (Quad)x));
            var normalizedGradient = new Quad[fromQuery.Length];
            for (int i = 0; i < normalizedGradient.Length; i++) normalizedGradient[i] = fromQuery[i] + fromKey[i] + fromValue[i];

            Quad[] inputGradient = Normalization?.Backpropagate(normalizedGradient) ?? normalizedGradient;
            if (Residual)
            {
                for (int i = 0; i < inputGradient.Length; i++) inputGradient[i] += outputGradient[i];
            }

            return inputGradient;
        }
    }
}
