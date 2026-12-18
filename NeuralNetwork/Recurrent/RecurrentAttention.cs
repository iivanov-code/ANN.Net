using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using static ANN.Net.Recurrent.RecurrentMath;

namespace ANN.Net.Recurrent
{
    /// <summary>
    /// Attention of a recurrent network over the hidden states h(s) of its last layer (Bahdanau additive, Luong dot or
    /// general scores). Every step gets the context c(t) = Σ α(t, s) h(s) and passes on the attentional hidden state
    /// h̃(t) = tanh(Wc [c(t); h(t)] + bc), which the output layer reads (Luong et al.)
    /// </summary>
    internal sealed class RecurrentAttention
    {
        private readonly RecurrentAttentionType type;
        private readonly int width;
        private readonly int dimension;
        private readonly bool causal;
        private readonly RecurrentTensor queryWeights;
        private readonly RecurrentTensor keyWeights;
        private readonly RecurrentTensor keyBiases;
        private readonly RecurrentTensor scoreVector;
        private readonly RecurrentTensor combinationWeights;
        private readonly RecurrentTensor combinationBiases;

        private int steps;
        private float[] hidden;
        private float[] queries;
        private float[] keys;
        private float[][] weights;
        private float[] contexts;
        private float[] attended;

        public RecurrentAttention(RecurrentAttentionType type, int width, int dimension, bool causal, OptimizerTypes optimizerType, WeightInitType initialization,
                                  ICollection<LearningRateOptimizer> optimizers)
        {
            this.type = type;
            this.width = width;
            this.dimension = type == RecurrentAttentionType.Additive ? dimension : width;
            this.causal = causal;

            switch (type)
            {
                case RecurrentAttentionType.Additive:
                    queryWeights = Initialized(width * this.dimension, width, this.dimension, optimizerType, initialization, optimizers, this.dimension);
                    keyWeights = Initialized(width * this.dimension, width, this.dimension, optimizerType, initialization, optimizers, this.dimension);
                    keyBiases = new RecurrentTensor(this.dimension, optimizerType, optimizers);
                    scoreVector = Initialized(this.dimension, this.dimension, 1, optimizerType, initialization, optimizers, 0);
                    break;
                case RecurrentAttentionType.General:
                    keyWeights = Initialized(width * width, width, width, optimizerType, initialization, optimizers, width);
                    break;
                case RecurrentAttentionType.Dot:
                    break;
                default:
                    throw new ArgumentException("Invalid value", nameof(type));
            }

            combinationWeights = Initialized(2 * width * width, 2 * width, width, optimizerType, initialization, optimizers, width);
            combinationBiases = new RecurrentTensor(width, optimizerType, optimizers);
        }

        private RecurrentAttention(RecurrentAttention master, ReplicaContext context)
        {
            type = master.type;
            width = master.width;
            dimension = master.dimension;
            causal = master.causal;
            queryWeights = master.queryWeights?.Replicate(context, "queryWeights");
            keyWeights = master.keyWeights?.Replicate(context, "keyWeights");
            keyBiases = master.keyBiases?.Replicate(context, "keyBiases");
            scoreVector = master.scoreVector?.Replicate(context, "scores");
            combinationWeights = master.combinationWeights.Replicate(context, "combinationWeights");
            combinationBiases = master.combinationBiases.Replicate(context, "combinationBiases");
        }

        public RecurrentAttention Replicate(ReplicaContext context) => new RecurrentAttention(this, context);

        public IEnumerable<RecurrentTensor> Tensors =>
            new[] { queryWeights, keyWeights, keyBiases, scoreVector, combinationWeights, combinationBiases }.Where(x => x != null);

        public RecurrentAttentionType Type => type;

        /// <summary>
        /// Size of the keys and queries of additive attention; the width of the hidden states otherwise
        /// </summary>
        public int Dimension => dimension;

        /// <summary>
        /// Whether every step attends only to itself and the steps before it
        /// </summary>
        public bool Causal => causal;

        /// <summary>
        /// [width, dimension] of additive attention; null otherwise
        /// </summary>
        public RecurrentTensor QueryWeights => queryWeights;

        /// <summary>
        /// [width, dimension] of additive and [width, width] of general attention; null for dot attention
        /// </summary>
        public RecurrentTensor KeyWeights => keyWeights;

        public RecurrentTensor KeyBiases => keyBiases;

        public RecurrentTensor ScoreVector => scoreVector;

        /// <summary>
        /// Wc of [2 width, width]: the rows of the context, then those of the hidden state
        /// </summary>
        public RecurrentTensor CombinationWeights => combinationWeights;

        public RecurrentTensor CombinationBiases => combinationBiases;

        /// <summary>
        /// Attention weights of the last propagation, [step][attended step]
        /// </summary>
        public float[][] Weights => weights;

        private static RecurrentTensor Initialized(int length, int fanIn, int fanOut, OptimizerTypes optimizerType, WeightInitType initialization,
                                                   ICollection<LearningRateOptimizer> optimizers, int quantizationChannels)
        {
            var tensor = new RecurrentTensor(length, optimizerType, optimizers, quantizationChannels);
            Span<float> values = tensor.Weights;
            for (int i = 0; i < values.Length; i++) values[i] = TransformerUtils.InitialWeight(initialization, fanIn, fanOut);
            return tensor;
        }

        /// <summary>
        /// The attentional hidden states of all <paramref name="count"/> steps of <paramref name="states"/>
        /// </summary>
        public float[] Propagate(ReadOnlySpan<float> states, int count)
        {
            steps = count;
            hidden = states.Slice(0, count * width).ToArray();
            queries = type == RecurrentAttentionType.Additive ? Project(hidden, queryWeights, null) : null;
            keys = type switch
            {
                RecurrentAttentionType.Additive => Project(hidden, keyWeights, keyBiases),
                RecurrentAttentionType.General => Project(hidden, keyWeights, null),
                _ => hidden
            };

            weights = new float[count][];
            contexts = new float[count * width];
            attended = new float[count * width];
            for (int t = 0; t < count; t++)
            {
                int end = causal ? t + 1 : count;
                weights[t] = Scores(t, end);
                for (int s = 0; s < end; s++) Axpy(weights[t][s], hidden.AsSpan(s * width, width), contexts.AsSpan(t * width, width));
                Combine(contexts.AsSpan(t * width, width), hidden.AsSpan(t * width, width), attended.AsSpan(t * width, width));
            }

            return attended;
        }

        /// <summary>
        /// Takes the gradient of the attentional hidden states, adds the gradients of the weights and returns the gradient
        /// of the hidden states of the last layer
        /// </summary>
        public float[] Backpropagate(ReadOnlySpan<float> attendedGradients)
        {
            var hiddenGradients = new float[steps * width];
            var keyGradients = type == RecurrentAttentionType.Dot ? hiddenGradients : new float[steps * dimension];
            var queryGradients = type == RecurrentAttentionType.Additive ? new float[steps * dimension] : null;
            var combined = new float[2 * width];
            var combinedGradients = new float[2 * width];
            var deltas = new float[width];
            var activated = new float[dimension];

            for (int t = 0; t < steps; t++)
            {
                // through h̃ = tanh(Wc [c; h] + bc)
                for (int i = 0; i < width; i++)
                {
                    float value = attended[(t * width) + i];
                    deltas[i] = attendedGradients[(t * width) + i] * (1 - (value * value));
                }

                contexts.AsSpan(t * width, width).CopyTo(combined);
                hidden.AsSpan(t * width, width).CopyTo(combined.AsSpan(width));
                Array.Clear(combinedGradients);
                Axpy(1, deltas, combinationBiases.Gradients);
                AffineBackward(combined, combinationWeights.Weights, combinationWeights.Gradients, 0, width, 0, deltas, combinedGradients);
                Axpy(1, combinedGradients.AsSpan(width), hiddenGradients.AsSpan(t * width, width));

                // through the context and the soft-max
                ReadOnlySpan<float> contextGradient = combinedGradients.AsSpan(0, width);
                float[] alpha = weights[t];
                var weightGradients = new float[alpha.Length];
                float weighted = 0;
                for (int s = 0; s < alpha.Length; s++)
                {
                    weightGradients[s] = Dot(contextGradient, hidden.AsSpan(s * width, width));
                    weighted += alpha[s] * weightGradients[s];
                    Axpy(alpha[s], contextGradient, hiddenGradients.AsSpan(s * width, width));
                }

                for (int s = 0; s < alpha.Length; s++)
                {
                    float score = alpha[s] * (weightGradients[s] - weighted);
                    if (score == 0) continue;
                    ScoreBackward(t, s, score, hiddenGradients, queryGradients, keyGradients, activated);
                }
            }

            switch (type)
            {
                case RecurrentAttentionType.Additive:
                    for (int s = 0; s < steps; s++)
                    {
                        Axpy(1, keyGradients.AsSpan(s * dimension, dimension), keyBiases.Gradients);
                        AffineBackward(hidden.AsSpan(s * width, width), keyWeights.Weights, keyWeights.Gradients, 0, dimension, 0,
                                       keyGradients.AsSpan(s * dimension, dimension), hiddenGradients.AsSpan(s * width, width));
                        AffineBackward(hidden.AsSpan(s * width, width), queryWeights.Weights, queryWeights.Gradients, 0, dimension, 0,
                                       queryGradients.AsSpan(s * dimension, dimension), hiddenGradients.AsSpan(s * width, width));
                    }

                    break;
                case RecurrentAttentionType.General:
                    for (int s = 0; s < steps; s++)
                    {
                        AffineBackward(hidden.AsSpan(s * width, width), keyWeights.Weights, keyWeights.Gradients, 0, width, 0,
                                       keyGradients.AsSpan(s * width, width), hiddenGradients.AsSpan(s * width, width));
                    }

                    break;
            }

            return hiddenGradients;
        }

        private void ScoreBackward(int t, int s, float score, float[] hiddenGradients, float[] queryGradients, float[] keyGradients, float[] activated)
        {
            switch (type)
            {
                case RecurrentAttentionType.Additive:
                    Span<float> vector = scoreVector.Weights;
                    for (int a = 0; a < dimension; a++)
                    {
                        activated[a] = MathF.Tanh(queries[(t * dimension) + a] + keys[(s * dimension) + a]);
                        scoreVector.Gradients[a] += score * activated[a];
                        float pre = score * vector[a] * (1 - (activated[a] * activated[a]));
                        queryGradients[(t * dimension) + a] += pre;
                        keyGradients[(s * dimension) + a] += pre;
                    }

                    break;
                case RecurrentAttentionType.General:
                    Axpy(score, keys.AsSpan(s * width, width), hiddenGradients.AsSpan(t * width, width));
                    Axpy(score, hidden.AsSpan(t * width, width), keyGradients.AsSpan(s * width, width));
                    break;
                default:
                    Axpy(score, hidden.AsSpan(s * width, width), hiddenGradients.AsSpan(t * width, width));
                    Axpy(score, hidden.AsSpan(t * width, width), hiddenGradients.AsSpan(s * width, width));
                    break;
            }
        }

        /// <summary>
        /// One step while decoding: <paramref name="state"/> holds the earlier hidden states and their keys
        /// </summary>
        public float[] Step(ReadOnlySpan<float> current, History state)
        {
            float[] query = current.ToArray();
            state.Hidden.Add(query);
            state.Keys.Add(type switch
            {
                RecurrentAttentionType.Additive => Project(query, keyWeights, keyBiases),
                RecurrentAttentionType.General => Project(query, keyWeights, null),
                _ => query
            });
            float[] projected = type == RecurrentAttentionType.Additive ? Project(query, queryWeights, null) : null;

            int count = state.Hidden.Count;
            var scores = new Quad[count];
            for (int s = 0; s < count; s++) scores[s] = Score(query, projected, state.Keys[s]);
            TransformerUtils.SoftMax(scores);

            var context = new float[width];
            for (int s = 0; s < count; s++) Axpy(scores[s], state.Hidden[s], context);
            var output = new float[width];
            Combine(context, query, output);
            return output;
        }

        private float[] Scores(int t, int end)
        {
            var scores = new Quad[end];
            float[] query = hidden.AsSpan(t * width, width).ToArray();
            float[] projected = queries?.AsSpan(t * dimension, dimension).ToArray();
            for (int s = 0; s < end; s++) scores[s] = Score(query, projected, keys.AsSpan(s * dimension, dimension));
            TransformerUtils.SoftMax(scores);
            return scores.Select(x => (float)x).ToArray();
        }

        private float Score(ReadOnlySpan<float> query, ReadOnlySpan<float> projectedQuery, ReadOnlySpan<float> key)
        {
            if (type != RecurrentAttentionType.Additive) return Dot(query, key);

            Span<float> vector = scoreVector.Weights;
            float sum = 0;
            for (int a = 0; a < dimension; a++) sum += vector[a] * MathF.Tanh(projectedQuery[a] + key[a]);
            return sum;
        }

        private void Combine(ReadOnlySpan<float> context, ReadOnlySpan<float> query, Span<float> output)
        {
            combinationBiases.Weights.CopyTo(output);
            Affine(context, combinationWeights.Weights, 0, width, 0, output);
            Affine(query, combinationWeights.Weights, width, width, 0, output);
            for (int i = 0; i < width; i++) output[i] = MathF.Tanh(output[i]);
        }

        /// <summary>
        /// Every row of <paramref name="rows"/> (of the width) times <paramref name="weights"/>, plus the biases
        /// </summary>
        private float[] Project(ReadOnlySpan<float> rows, RecurrentTensor weights, RecurrentTensor biases)
        {
            int count = rows.Length / width;
            int columns = weights.Length / width;
            var result = new float[count * columns];
            for (int s = 0; s < count; s++)
            {
                Span<float> output = result.AsSpan(s * columns, columns);
                biases?.Weights.CopyTo(output);
                Affine(rows.Slice(s * width, width), weights.Weights, 0, columns, 0, output);
            }

            return result;
        }

        /// <summary>
        /// The hidden states and keys a decoding session has seen
        /// </summary>
        internal sealed class History
        {
            public List<float[]> Hidden { get; } = new List<float[]>();

            public List<float[]> Keys { get; } = new List<float[]>();
        }
    }
}
