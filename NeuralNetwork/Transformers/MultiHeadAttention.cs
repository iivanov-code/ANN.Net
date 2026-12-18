using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Scaled dot-product attention with several heads, over the same sequence (self-attention) or over a second one,
    /// such as the output of an encoder (cross-attention). Queries, keys and values are produced by
    /// <see cref="LinearProjection"/>s, the concatenated heads are mixed by an output projection.
    /// <see cref="AttentionSettings"/> add: fewer key and value heads than query heads (grouped-query and multi-query
    /// attention); keys and values from a small shared latent (multi-head latent attention); rotary positions, ALiBi or
    /// learned relative biases; masks, sliding windows and BigBird sparse patterns; dropout of attention weights; and the
    /// memory-efficient exact or the linear (Performer) algorithm
    /// </summary>
    [Serializable]
    internal class MultiHeadAttention
    {
        private readonly AttentionLayout layout;
        private readonly LinearProjection queryProjection;
        private readonly LinearProjection keyProjection;
        private readonly LinearProjection valueProjection;
        private readonly LinearProjection latentProjection;
        private readonly LinearProjection rotaryQueryProjection;
        private readonly LinearProjection rotaryKeyProjection;
        private readonly LinearProjection outputProjection;
        private readonly PositionBias positionBias;
        private readonly LinearFeatures features;
        private readonly Utils.Dropout dropout;
        private readonly Convolutional.NetworkMode mode;

        private Quad[][] lastQueries;
        private Quad[][] lastKeys;
        private Quad[][] lastValues;
        private Quad[][] lastLatents;
        private Quad[][] lastRotaryQueries;
        private Quad[][] lastRotaryKeys;
        private Quad[][][] lastAttentionWeights;
        private Quad[][] lastLogSumExp;
        private Quad[][] lastOutputs;
        private double[][] lastQueryFeatures;
        private double[][] lastKeyFeatures;
        private double[][] lastLinearOutputs;
        private double[][] lastDenominators;
        private AttentionMask lastMask;
        private ulong? lastDropoutKey;

        public MultiHeadAttention(int modelDimension,
                                  int headsCount,
                                  bool useCausalMask,
                                  OptimizerTypes optimizerType,
                                  WeightInitType initializationType,
                                  ICollection<LearningRateOptimizer> optimizers,
                                  AttentionSettings settings = null,
                                  bool crossAttention = false,
                                  Convolutional.NetworkMode mode = null,
                                  int featureSeed = 0)
        {
            if (modelDimension < 1) throw new ArgumentOutOfRangeException(nameof(modelDimension), "Must be greater than 0");
            if (headsCount < 1) throw new ArgumentOutOfRangeException(nameof(headsCount), "Must be greater than 0");
            if (modelDimension % headsCount != 0)
                throw new ArgumentException("Model dimension must be divisible by the heads count", nameof(headsCount));

            this.layout = new AttentionLayout(modelDimension, headsCount, useCausalMask, crossAttention, settings);
            this.mode = mode ?? new Convolutional.NetworkMode();
            int keyValueDimension = this.layout.KeyValueDimension;

            // without settings the projections are made in the order and sizes they always were, so seeded weights stay
            this.queryProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);
            if (this.layout.IsLatent)
            {
                this.latentProjection = new LinearProjection(modelDimension, this.layout.LatentDimension, optimizerType, initializationType, optimizers);
                this.keyProjection = new LinearProjection(this.layout.LatentDimension, keyValueDimension, optimizerType, initializationType, optimizers);
                this.valueProjection = new LinearProjection(this.layout.LatentDimension, keyValueDimension, optimizerType, initializationType, optimizers);
            }
            else
            {
                this.keyProjection = new LinearProjection(modelDimension, keyValueDimension, optimizerType, initializationType, optimizers);
                this.valueProjection = new LinearProjection(modelDimension, keyValueDimension, optimizerType, initializationType, optimizers);
            }

            this.outputProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);

            if (this.layout.RotaryDimension > 0)
            {
                this.rotaryQueryProjection = new LinearProjection(modelDimension, headsCount * this.layout.RotaryDimension, optimizerType, initializationType, optimizers);
                this.rotaryKeyProjection = new LinearProjection(modelDimension, this.layout.RotaryDimension, optimizerType, initializationType, optimizers);
            }

            if (this.layout.HasBias) this.positionBias = new PositionBias(this.layout, optimizerType, optimizers);
            if (this.layout.Algorithm == AttentionAlgorithm.Linear) this.features = new LinearFeatures(this.layout.RandomFeatures, this.layout.HeadDimension, featureSeed);
            this.dropout = Utils.Dropout.Create(this.layout.DropoutRate);
        }

        private MultiHeadAttention(MultiHeadAttention master, ReplicaContext context)
        {
            this.layout = master.layout;
            this.mode = master.mode;
            this.features = master.features;
            this.queryProjection = context.Named("query", () => master.queryProjection.Replicate(context));
            this.latentProjection = context.Named("latent", () => master.latentProjection?.Replicate(context));
            this.keyProjection = context.Named("key", () => master.keyProjection.Replicate(context));
            this.valueProjection = context.Named("value", () => master.valueProjection.Replicate(context));
            this.outputProjection = context.Named("output", () => master.outputProjection.Replicate(context));
            this.rotaryQueryProjection = context.Named("rotaryQuery", () => master.rotaryQueryProjection?.Replicate(context));
            this.rotaryKeyProjection = context.Named("rotaryKey", () => master.rotaryKeyProjection?.Replicate(context));
            this.positionBias = context.Named("positionBias", () => master.positionBias?.Replicate(context));
            this.dropout = master.dropout?.Replicate(context);
        }

        public MultiHeadAttention Replicate(ReplicaContext context) => new MultiHeadAttention(this, context);

        public int ModelDimension => this.layout.ModelDimension;

        public int HeadsCount => this.layout.Heads;

        internal AttentionLayout Layout => this.layout;

        internal bool UseCausalMask => this.layout.Causal;

        internal Quad Scale => this.layout.Scale;

        internal LinearProjection QueryProjection => this.queryProjection;

        /// <summary>
        /// The keys from the inputs, or from the latent in latent attention
        /// </summary>
        internal LinearProjection KeyProjection => this.keyProjection;

        internal LinearProjection ValueProjection => this.valueProjection;

        internal LinearProjection LatentProjection => this.latentProjection;

        internal LinearProjection RotaryQueryProjection => this.rotaryQueryProjection;

        internal LinearProjection RotaryKeyProjection => this.rotaryKeyProjection;

        internal LinearProjection OutputProjection => this.outputProjection;

        internal PositionBias PositionBias => this.positionBias;

        internal LinearFeatures Features => this.features;

        internal Utils.Dropout WeightDropout => this.dropout;

        /// <summary>
        /// Attention weights of the last propagation indexed as [head][query position][key position], before dropout
        /// </summary>
        public Quad[][][] AttentionWeights => this.lastAttentionWeights ?? this.RecomputeWeights();

        /// <summary>
        /// Self-attention: queries, keys and values all come from <paramref name="inputs"/>
        /// </summary>
        public Quad[][] Propagate(Quad[][] inputs) => this.Propagate(inputs, (AttentionMask)null);

        /// <summary>
        /// Self-attention in which <paramref name="mask"/>, when given, replaces the causal setting
        /// </summary>
        public Quad[][] Propagate(Quad[][] inputs, AttentionMask mask)
        {
            if (inputs == null) throw new ArgumentNullException(nameof(inputs));

            return this.Propagate(inputs, inputs, mask);
        }

        /// <summary>
        /// Cross-attention: the queries come from <paramref name="queryInputs"/>, the keys and values from
        /// <paramref name="memory"/>. With the same array for both it is self-attention
        /// </summary>
        public Quad[][] Propagate(Quad[][] queryInputs, Quad[][] memory) => this.Propagate(queryInputs, memory, null);

        public Quad[][] Propagate(Quad[][] queryInputs, Quad[][] memory, AttentionMask mask)
        {
            if (queryInputs == null) throw new ArgumentNullException(nameof(queryInputs));
            if (memory == null) throw new ArgumentNullException(nameof(memory));
            if (mask != null && this.layout.Algorithm == AttentionAlgorithm.Linear)
                throw new NotSupportedException("Linear attention supports only the causal setting, not masks");
            if (this.layout.Algorithm == AttentionAlgorithm.Linear && this.layout.Causal && queryInputs.Length != memory.Length)
                throw new ArgumentException("Causal linear attention needs as many queries as keys", nameof(memory));

            int length = queryInputs.Length;
            Quad[][] queries = this.queryProjection.Propagate(queryInputs);
            Quad[][] keys;
            Quad[][] values;
            Quad[][] latents = null;
            Quad[][] rotaryQueries = null;
            Quad[][] rotaryKeys = null;
            if (this.layout.IsLatent)
            {
                latents = this.latentProjection.Propagate(memory);
                keys = this.keyProjection.Propagate(latents);
                values = this.valueProjection.Propagate(latents);
                if (this.layout.RotaryDimension > 0)
                {
                    rotaryQueries = this.rotaryQueryProjection.Propagate(queryInputs);
                    rotaryKeys = this.rotaryKeyProjection.Propagate(memory);
                    for (int i = 0; i < length; i++) this.layout.Rotate(rotaryQueries[i], this.layout.RotaryDimension, i);
                    for (int j = 0; j < rotaryKeys.Length; j++) this.layout.Rotate(rotaryKeys[j], this.layout.RotaryDimension, j);
                }
            }
            else
            {
                keys = this.keyProjection.Propagate(memory);
                values = this.valueProjection.Propagate(memory);
                if (this.layout.Rotary)
                {
                    for (int i = 0; i < length; i++) this.layout.Rotate(queries[i], this.layout.HeadDimension, i);
                    for (int j = 0; j < keys.Length; j++) this.layout.Rotate(keys[j], this.layout.HeadDimension, j);
                }
            }

            this.lastQueries = queries;
            this.lastKeys = keys;
            this.lastValues = values;
            this.lastLatents = latents;
            this.lastRotaryQueries = rotaryQueries;
            this.lastRotaryKeys = rotaryKeys;
            this.lastMask = mask;
            this.lastAttentionWeights = null;
            this.lastLogSumExp = null;
            this.lastDropoutKey = this.dropout?.NextKey(this.mode.Training);

            Quad[][] concatenated = TransformerUtils.CreateSequence(length, this.ModelDimension);
            switch (this.layout.Algorithm)
            {
                case AttentionAlgorithm.MemoryEfficient:
                    this.PropagateMemoryEfficient(concatenated);
                    break;
                case AttentionAlgorithm.Linear:
                    this.PropagateLinear(concatenated);
                    break;
                default:
                    this.PropagateStandard(concatenated);
                    break;
            }

            this.lastOutputs = concatenated;
            return this.outputProjection.Propagate(concatenated);
        }

        /// <summary>
        /// Propagates the gradient of the outputs of a self-attention back to its inputs and updates every projection
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            var (queryGradients, keyGradients, valueGradients) = this.BackpropagateProjections(outputGradients);
            Quad[][] sum = TransformerUtils.SequenceSum(queryGradients, keyGradients);
            return valueGradients == null ? sum : TransformerUtils.SequenceSum(sum, valueGradients);
        }

        /// <summary>
        /// Propagates the gradient of the outputs back and updates every projection; returns the gradient with respect to
        /// the query inputs, and <paramref name="memoryGradients"/> with respect to the memory
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients, out Quad[][] memoryGradients)
        {
            var (queryGradients, keyGradients, valueGradients) = this.BackpropagateProjections(outputGradients);
            memoryGradients = valueGradients == null ? keyGradients : TransformerUtils.SequenceSum(keyGradients, valueGradients);
            return queryGradients;
        }

        /// <summary>
        /// Gradients with respect to the inputs of the query, key and value projections; in latent attention the second
        /// is the whole gradient of the memory and the third is null
        /// </summary>
        private (Quad[][] Queries, Quad[][] Keys, Quad[][] Values) BackpropagateProjections(Quad[][] outputGradients)
        {
            if (outputGradients == null) throw new ArgumentNullException(nameof(outputGradients));
            if (this.lastQueries == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            Quad[][] concatenatedGradients = this.outputProjection.Backpropagate(outputGradients);

            var gradients = new Gradients
            {
                Queries = TransformerUtils.CreateSequence(length, this.ModelDimension),
                Keys = TransformerUtils.CreateSequence(memoryLength, this.layout.KeyValueDimension),
                Values = TransformerUtils.CreateSequence(memoryLength, this.layout.KeyValueDimension)
            };
            if (this.layout.RotaryDimension > 0)
            {
                gradients.RotaryQueries = TransformerUtils.CreateSequence(length, this.HeadsCount * this.layout.RotaryDimension);
                gradients.RotaryKeys = TransformerUtils.CreateSequence(memoryLength, this.layout.RotaryDimension);
            }

            switch (this.layout.Algorithm)
            {
                case AttentionAlgorithm.MemoryEfficient:
                    this.BackpropagateMemoryEfficient(concatenatedGradients, gradients);
                    break;
                case AttentionAlgorithm.Linear:
                    this.BackpropagateLinear(concatenatedGradients, gradients);
                    break;
                default:
                    this.BackpropagateStandard(concatenatedGradients, gradients);
                    break;
            }

            this.positionBias?.Apply();

            if (this.layout.IsLatent)
            {
                if (gradients.RotaryQueries != null)
                {
                    for (int i = 0; i < length; i++) this.layout.Rotate(gradients.RotaryQueries[i], this.layout.RotaryDimension, i, inverse: true);
                    for (int j = 0; j < memoryLength; j++) this.layout.Rotate(gradients.RotaryKeys[j], this.layout.RotaryDimension, j, inverse: true);
                }

                Quad[][] queryInputGradients = this.queryProjection.Backpropagate(gradients.Queries);
                Quad[][] latentGradients = TransformerUtils.SequenceSum(this.keyProjection.Backpropagate(gradients.Keys),
                                                                        this.valueProjection.Backpropagate(gradients.Values));
                Quad[][] memoryInputGradients = this.latentProjection.Backpropagate(latentGradients);
                if (gradients.RotaryQueries != null)
                {
                    queryInputGradients = TransformerUtils.SequenceSum(queryInputGradients, this.rotaryQueryProjection.Backpropagate(gradients.RotaryQueries));
                    memoryInputGradients = TransformerUtils.SequenceSum(memoryInputGradients, this.rotaryKeyProjection.Backpropagate(gradients.RotaryKeys));
                }

                return (queryInputGradients, memoryInputGradients, null);
            }

            if (this.layout.Rotary)
            {
                // the gradient of a rotation is the opposite rotation
                for (int i = 0; i < length; i++) this.layout.Rotate(gradients.Queries[i], this.layout.HeadDimension, i, inverse: true);
                for (int j = 0; j < memoryLength; j++) this.layout.Rotate(gradients.Keys[j], this.layout.HeadDimension, j, inverse: true);
            }

            return (this.queryProjection.Backpropagate(gradients.Queries),
                    this.keyProjection.Backpropagate(gradients.Keys),
                    this.valueProjection.Backpropagate(gradients.Values));
        }

        private sealed class Gradients
        {
            public Quad[][] Queries;
            public Quad[][] Keys;
            public Quad[][] Values;
            public Quad[][] RotaryQueries;
            public Quad[][] RotaryKeys;
        }

        /// <summary>
        /// The keys of the last propagation that query <paramref name="query"/> may attend to, in increasing order
        /// </summary>
        private void AllowedKeys(int query, int keyLength, AttentionMask mask, List<int> keys)
        {
            keys.Clear();
            if (this.layout.CrossAttention && mask == null)
            {
                for (int j = 0; j < keyLength; j++) keys.Add(j);
                return;
            }

            var (start, end) = this.layout.Bounds(query, keyLength, mask);
            for (int j = start; j < end; j++)
            {
                if (this.layout.Allows(query, j, keyLength, mask)) keys.Add(j);
            }
        }

        /// <summary>
        /// Score of a query of <paramref name="head"/> for a key: the scaled dot product, with the rotary part of latent
        /// attention, plus the position bias
        /// </summary>
        private Quad Score(int head, Quad[] query, Quad[] key, Quad[] rotaryQuery, Quad[] rotaryKey, int queryPosition, int keyPosition)
        {
            int dimension = this.layout.HeadDimension;
            int queryOffset = head * dimension;
            int keyOffset = (head / this.layout.GroupSize) * dimension;
            Quad dot = 0;
            for (int c = 0; c < dimension; c++)
            {
                dot += query[queryOffset + c] * key[keyOffset + c];
            }

            if (rotaryQuery != null)
            {
                int rotaryDimension = this.layout.RotaryDimension;
                int rotaryOffset = head * rotaryDimension;
                for (int c = 0; c < rotaryDimension; c++)
                {
                    dot += rotaryQuery[rotaryOffset + c] * rotaryKey[c];
                }
            }

            Quad score = dot * this.layout.Scale;
            return this.positionBias == null ? score : score + this.positionBias.Bias(head, queryPosition, keyPosition);
        }

        private Quad LastScore(int head, int i, int j) =>
            this.Score(head, this.lastQueries[i], this.lastKeys[j], this.lastRotaryQueries?[i], this.lastRotaryKeys?[j], i, j);

        /// <summary>
        /// The factor of the dropped attention weight, 1 without dropout
        /// </summary>
        private Quad DropoutFactor(int head, int i, int j)
        {
            if (this.lastDropoutKey is not ulong key) return 1;
            return this.dropout.Factor(key, (((long)head * this.lastQueries.Length) + i) * this.lastKeys.Length + j);
        }

        /// <summary>
        /// Every weight of every query, stored for the backward pass
        /// </summary>
        private void PropagateStandard(Quad[][] concatenated)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            var attentionWeights = new Quad[this.HeadsCount][][];
            for (int head = 0; head < this.HeadsCount; head++) attentionWeights[head] = new Quad[length][];

            var allowed = new List<int>();
            for (int i = 0; i < length; i++)
            {
                this.AllowedKeys(i, memoryLength, this.lastMask, allowed);
                for (int head = 0; head < this.HeadsCount; head++)
                {
                    Quad[] scores = new Quad[memoryLength];
                    attentionWeights[head][i] = scores;
                    if (allowed.Count == 0) continue;   // a query that sees nothing gives 0

                    Array.Fill(scores, Quad.NegativeInfinity);
                    foreach (int j in allowed) scores[j] = this.LastScore(head, i, j);
                    TransformerUtils.SoftMax(scores);

                    // value row by value row; every output still adds its products in key order, starting from 0
                    int valueOffset = (head / this.layout.GroupSize) * dimension;
                    Span<Quad> output = concatenated[i].AsSpan(head * dimension, dimension);
                    foreach (int j in allowed)
                    {
                        Utils.VectorMath.Axpy(scores[j] * this.DropoutFactor(head, i, j), this.lastValues[j].AsSpan(valueOffset, dimension), output);
                    }
                }
            }

            this.lastAttentionWeights = attentionWeights;
        }

        private void BackpropagateStandard(Quad[][] concatenatedGradients, Gradients gradients)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            var allowed = new List<int>();
            Quad[] weightGradients = new Quad[memoryLength];

            for (int head = 0; head < this.HeadsCount; head++)
            {
                int offset = head * dimension;
                int keyOffset = (head / this.layout.GroupSize) * dimension;
                Quad[][] attentionWeights = this.lastAttentionWeights[head];

                for (int i = 0; i < length; i++)
                {
                    this.AllowedKeys(i, memoryLength, this.lastMask, allowed);
                    Quad[] weights = attentionWeights[i];
                    Quad weightedGradientSum = 0;

                    foreach (int j in allowed)
                    {
                        Quad factor = this.DropoutFactor(head, i, j);
                        Quad dot = 0;
                        for (int c = 0; c < dimension; c++)
                        {
                            Quad gradient = concatenatedGradients[i][offset + c];
                            dot += gradient * this.lastValues[j][keyOffset + c];
                            gradients.Values[j][keyOffset + c] += weights[j] * factor * gradient;
                        }

                        weightGradients[j] = dot * factor;
                        weightedGradientSum += weightGradients[j] * weights[j];
                    }

                    foreach (int j in allowed)
                    {
                        // soft-max derivative followed by the 1 / sqrt(headDimension) scaling
                        Quad scoreGradient = weights[j] * (weightGradients[j] - weightedGradientSum);
                        this.AddScoreGradient(head, i, j, scoreGradient, gradients);
                    }
                }
            }
        }

        /// <summary>
        /// Adds the gradient of one score to the queries, keys and position biases
        /// </summary>
        private void AddScoreGradient(int head, int i, int j, Quad scoreGradient, Gradients gradients)
        {
            this.positionBias?.AddGradient(head, i, j, scoreGradient);

            int dimension = this.layout.HeadDimension;
            int offset = head * dimension;
            int keyOffset = (head / this.layout.GroupSize) * dimension;
            Quad scaled = scoreGradient * this.layout.Scale;
            Quad[] queryGradient = gradients.Queries[i];
            Quad[] keyGradient = gradients.Keys[j];
            Quad[] key = this.lastKeys[j];
            Quad[] query = this.lastQueries[i];
            for (int c = 0; c < dimension; c++)
            {
                queryGradient[offset + c] += scaled * key[keyOffset + c];
                keyGradient[keyOffset + c] += scaled * query[offset + c];
            }

            if (gradients.RotaryQueries != null)
            {
                int rotaryDimension = this.layout.RotaryDimension;
                int rotaryOffset = head * rotaryDimension;
                Quad[] rotaryQuery = this.lastRotaryQueries[i];
                Quad[] rotaryKey = this.lastRotaryKeys[j];
                for (int c = 0; c < rotaryDimension; c++)
                {
                    gradients.RotaryQueries[i][rotaryOffset + c] += scaled * rotaryKey[c];
                    gradients.RotaryKeys[j][c] += scaled * rotaryQuery[rotaryOffset + c];
                }
            }
        }

        /// <summary>
        /// Exact attention that never holds the weights of a query: an online soft-max runs over the keys, and only the
        /// log of every query's normalizer is kept; the backward pass computes the weights again
        /// </summary>
        private void PropagateMemoryEfficient(Quad[][] concatenated)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            var logSumExp = new Quad[this.HeadsCount][];
            for (int head = 0; head < this.HeadsCount; head++) logSumExp[head] = new Quad[length];

            var allowed = new List<int>();
            for (int i = 0; i < length; i++)
            {
                this.AllowedKeys(i, memoryLength, this.lastMask, allowed);
                for (int head = 0; head < this.HeadsCount; head++)
                {
                    int valueOffset = (head / this.layout.GroupSize) * dimension;
                    Span<Quad> output = concatenated[i].AsSpan(head * dimension, dimension);
                    double maximum = double.NegativeInfinity;
                    double sum = 0;
                    foreach (int j in allowed)
                    {
                        double score = this.LastScore(head, i, j);
                        if (score > maximum)
                        {
                            // a new maximum rescales what was added so far
                            double rescale = Math.Exp(maximum - score);
                            sum *= rescale;
                            for (int c = 0; c < dimension; c++) output[c] = (Quad)(output[c] * rescale);
                            maximum = score;
                        }

                        double weight = Math.Exp(score - maximum);
                        sum += weight;
                        Utils.VectorMath.Axpy((Quad)weight * this.DropoutFactor(head, i, j), this.lastValues[j].AsSpan(valueOffset, dimension), output);
                    }

                    if (sum > 0)
                    {
                        for (int c = 0; c < dimension; c++) output[c] = (Quad)(output[c] / sum);
                        logSumExp[head][i] = (Quad)(maximum + Math.Log(sum));
                    }
                    else
                    {
                        logSumExp[head][i] = Quad.NegativeInfinity;
                    }
                }
            }

            this.lastLogSumExp = logSumExp;
        }

        private void BackpropagateMemoryEfficient(Quad[][] concatenatedGradients, Gradients gradients)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            var allowed = new List<int>();

            for (int i = 0; i < length; i++)
            {
                this.AllowedKeys(i, memoryLength, this.lastMask, allowed);
                for (int head = 0; head < this.HeadsCount; head++)
                {
                    Quad logSumExp = this.lastLogSumExp[head][i];
                    if (float.IsNegativeInfinity(logSumExp)) continue;

                    int offset = head * dimension;
                    int valueOffset = (head / this.layout.GroupSize) * dimension;
                    Quad[] gradient = concatenatedGradients[i];

                    // sum of weight times weight gradient, which is the output gradient times the output
                    Quad outputDot = 0;
                    for (int c = 0; c < dimension; c++) outputDot += gradient[offset + c] * this.lastOutputs[i][offset + c];

                    foreach (int j in allowed)
                    {
                        Quad weight = (Quad)Math.Exp(this.LastScore(head, i, j) - logSumExp);
                        Quad factor = this.DropoutFactor(head, i, j);
                        Quad dot = 0;
                        for (int c = 0; c < dimension; c++)
                        {
                            dot += gradient[offset + c] * this.lastValues[j][valueOffset + c];
                            gradients.Values[j][valueOffset + c] += weight * factor * gradient[offset + c];
                        }

                        this.AddScoreGradient(head, i, j, weight * ((dot * factor) - outputDot), gradients);
                    }
                }
            }
        }

        /// <summary>
        /// The weights of the last propagation for <see cref="AttentionWeights"/> when they were not stored
        /// </summary>
        private Quad[][][] RecomputeWeights()
        {
            if (this.lastQueries == null) return null;

            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            var weights = new Quad[this.HeadsCount][][];
            var allowed = new List<int>();
            for (int head = 0; head < this.HeadsCount; head++)
            {
                weights[head] = new Quad[length][];
                for (int i = 0; i < length; i++)
                {
                    weights[head][i] = new Quad[memoryLength];
                    if (this.layout.Algorithm == AttentionAlgorithm.Linear)
                    {
                        this.LinearWeights(head, i, weights[head][i]);
                        continue;
                    }

                    if (float.IsNegativeInfinity(this.lastLogSumExp[head][i])) continue;
                    this.AllowedKeys(i, memoryLength, this.lastMask, allowed);
                    foreach (int j in allowed) weights[head][i][j] = (Quad)Math.Exp(this.LastScore(head, i, j) - this.lastLogSumExp[head][i]);
                }
            }

            return weights;
        }

        #region Linear attention

        /// <summary>
        /// Performer (FAVOR+): exp(q·k / sqrt(d)) is estimated by φ(q)·φ(k) with positive random features, so the
        /// keys and values are summed once and a query costs the same for any length. Causal attention keeps running sums
        /// </summary>
        private void PropagateLinear(Quad[][] concatenated)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            int keyValueHeads = this.layout.KeyValueHeads;

            this.lastQueryFeatures = new double[length][];
            this.lastKeyFeatures = new double[memoryLength][];
            this.lastLinearOutputs = new double[length][];
            this.lastDenominators = new double[length][];
            for (int i = 0; i < length; i++) this.lastQueryFeatures[i] = this.features.Map(this.lastQueries[i], this.HeadsCount, query: true);
            for (int j = 0; j < memoryLength; j++) this.lastKeyFeatures[j] = this.features.Map(this.lastKeys[j], keyValueHeads, query: false);

            var state = new LinearState(keyValueHeads, this.features.Count, dimension);
            if (this.layout.Causal)
            {
                for (int t = 0; t < length; t++)
                {
                    state.Add(this.lastKeyFeatures[t], this.lastValues[t]);
                    this.LinearQuery(state, t, concatenated[t]);
                }
            }
            else
            {
                for (int j = 0; j < memoryLength; j++) state.Add(this.lastKeyFeatures[j], this.lastValues[j]);
                for (int i = 0; i < length; i++) this.LinearQuery(state, i, concatenated[i]);
            }
        }

        private void LinearQuery(LinearState state, int i, Quad[] output)
        {
            int dimension = this.layout.HeadDimension;
            this.lastLinearOutputs[i] = new double[this.ModelDimension];
            this.lastDenominators[i] = new double[this.HeadsCount];
            for (int head = 0; head < this.HeadsCount; head++)
            {
                double denominator = state.Query(this.lastQueryFeatures[i], head, head / this.layout.GroupSize, this.lastLinearOutputs[i]);
                this.lastDenominators[i][head] = denominator;
                for (int c = 0; c < dimension; c++) output[(head * dimension) + c] = (Quad)this.lastLinearOutputs[i][(head * dimension) + c];
            }
        }

        private void BackpropagateLinear(Quad[][] concatenatedGradients, Gradients gradients)
        {
            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            int dimension = this.layout.HeadDimension;
            int featuresCount = this.features.Count;
            int keyValueHeads = this.layout.KeyValueHeads;

            // gradients of every query's numerator and denominator
            var numeratorGradients = new double[length][];
            var denominatorGradients = new double[length][];
            var queryFeatureGradients = new double[length][];
            for (int i = 0; i < length; i++)
            {
                numeratorGradients[i] = new double[this.ModelDimension];
                denominatorGradients[i] = new double[this.HeadsCount];
                queryFeatureGradients[i] = new double[this.HeadsCount * featuresCount];
                for (int head = 0; head < this.HeadsCount; head++)
                {
                    double denominator = this.lastDenominators[i][head];
                    if (denominator <= 0) continue;

                    double outputDot = 0;
                    for (int c = 0; c < dimension; c++)
                    {
                        int index = (head * dimension) + c;
                        numeratorGradients[i][index] = concatenatedGradients[i][index] / denominator;
                        outputDot += concatenatedGradients[i][index] * this.lastLinearOutputs[i][index];
                    }

                    denominatorGradients[i][head] = -outputDot / denominator;
                }
            }

            // queries: the sums they saw, computed again in the order of the forward pass
            var state = new LinearState(keyValueHeads, featuresCount, dimension);
            if (this.layout.Causal)
            {
                for (int t = 0; t < length; t++)
                {
                    state.Add(this.lastKeyFeatures[t], this.lastValues[t]);
                    this.LinearQueryGradient(state, t, numeratorGradients[t], denominatorGradients[t], queryFeatureGradients[t]);
                }
            }
            else
            {
                for (int j = 0; j < memoryLength; j++) state.Add(this.lastKeyFeatures[j], this.lastValues[j]);
                for (int i = 0; i < length; i++) this.LinearQueryGradient(state, i, numeratorGradients[i], denominatorGradients[i], queryFeatureGradients[i]);
            }

            // keys and values: the gradients of the sums of every query that saw them, summed from the last query back
            var sums = new LinearState(keyValueHeads, featuresCount, dimension);
            if (!this.layout.Causal)
            {
                for (int i = 0; i < length; i++) this.AddQueryToGradientSums(sums, i, numeratorGradients[i], denominatorGradients[i]);
            }

            var keyFeatureGradients = new double[keyValueHeads * featuresCount];
            for (int t = memoryLength - 1; t >= 0; t--)
            {
                if (this.layout.Causal) this.AddQueryToGradientSums(sums, t, numeratorGradients[t], denominatorGradients[t]);

                sums.KeyGradients(this.lastKeyFeatures[t], this.lastValues[t], keyFeatureGradients, gradients.Values[t]);
                this.features.Backpropagate(this.lastKeys[t], this.lastKeyFeatures[t], keyFeatureGradients, keyValueHeads, gradients.Keys[t]);
            }

            for (int i = 0; i < length; i++)
            {
                this.features.Backpropagate(this.lastQueries[i], this.lastQueryFeatures[i], queryFeatureGradients[i], this.HeadsCount, gradients.Queries[i]);
            }
        }

        private void LinearQueryGradient(LinearState state, int i, double[] numeratorGradient, double[] denominatorGradient, double[] featureGradient)
        {
            for (int head = 0; head < this.HeadsCount; head++)
            {
                state.QueryFeatureGradient(head, head / this.layout.GroupSize, numeratorGradient, denominatorGradient[head], featureGradient);
            }
        }

        private void AddQueryToGradientSums(LinearState sums, int i, double[] numeratorGradient, double[] denominatorGradient)
        {
            for (int head = 0; head < this.HeadsCount; head++)
            {
                sums.AddQueryGradient(this.lastQueryFeatures[i], head, head / this.layout.GroupSize, numeratorGradient, denominatorGradient[head]);
            }
        }

        private void LinearWeights(int head, int i, Quad[] weights)
        {
            int featuresCount = this.features.Count;
            int keyValueHead = head / this.layout.GroupSize;
            double denominator = this.lastDenominators[i][head];
            if (denominator <= 0) return;

            int end = this.layout.Causal ? i + 1 : this.lastKeys.Length;
            for (int j = 0; j < end; j++)
            {
                double dot = 0;
                for (int r = 0; r < featuresCount; r++)
                {
                    dot += this.lastQueryFeatures[i][(head * featuresCount) + r] * this.lastKeyFeatures[j][(keyValueHead * featuresCount) + r];
                }

                weights[j] = (Quad)(dot / denominator);
            }
        }

        #endregion

        #region Decoding

        /// <summary>
        /// Keys and values of <paramref name="memory"/> for <see cref="Step"/> in cross-attention; they do not change
        /// while a sequence is decoded
        /// </summary>
        public AttentionCache Cache(Quad[][] memory)
        {
            if (memory == null) throw new ArgumentNullException(nameof(memory));

            var cache = new AttentionCache();
            if (this.layout.IsLatent)
            {
                cache.Keys.AddRange(this.latentProjection.Propagate(memory));
            }
            else
            {
                Quad[][] keys = this.keyProjection.Propagate(memory);
                Quad[][] values = this.valueProjection.Propagate(memory);
                if (this.layout.Algorithm == AttentionAlgorithm.Linear)
                {
                    cache.State = new LinearState(this.layout.KeyValueHeads, this.features.Count, this.layout.HeadDimension);
                    for (int j = 0; j < keys.Length; j++) cache.State.Add(this.features.Map(keys[j], this.layout.KeyValueHeads, query: false), values[j]);
                }
                else
                {
                    cache.Keys.AddRange(keys);
                    cache.Values.AddRange(values);
                }
            }

            cache.Length = memory.Length;
            return cache;
        }

        /// <summary>
        /// A cache holding the keys and values of the last self-attention propagation, so decoding goes on after a prompt
        /// propagated at once
        /// </summary>
        public AttentionCache CacheFromLast()
        {
            if (this.lastQueries == null) throw new InvalidOperationException("Propagate must be called first");

            var cache = new AttentionCache();
            if (this.layout.IsLatent)
            {
                cache.Keys.AddRange(this.lastLatents);
                if (this.lastRotaryKeys != null) cache.RotaryKeys.AddRange(this.lastRotaryKeys);
            }
            else if (this.layout.Algorithm == AttentionAlgorithm.Linear)
            {
                cache.State = new LinearState(this.layout.KeyValueHeads, this.features.Count, this.layout.HeadDimension);
                for (int j = 0; j < this.lastKeys.Length; j++) cache.State.Add(this.lastKeyFeatures[j], this.lastValues[j]);
            }
            else
            {
                cache.Keys.AddRange(this.lastKeys);
                cache.Values.AddRange(this.lastValues);
            }

            cache.Length = this.lastKeys.Length;
            this.Evict(cache);
            return cache;
        }

        /// <summary>
        /// Output of one new position. In self-attention (<paramref name="selfAttention"/>) the key and value of
        /// <paramref name="input"/> are appended to <paramref name="cache"/> first, and the position attends to the cached
        /// ones the causal mask, window and sparse pattern allow; in cross-attention it attends to the cached memory
        /// </summary>
        public Quad[] Step(Quad[] input, AttentionCache cache, bool selfAttention)
        {
            if (input == null) throw new ArgumentNullException(nameof(input));
            if (cache == null) throw new ArgumentNullException(nameof(cache));

            Quad[][] inputs = { input };
            int position = selfAttention ? cache.Length : 0;
            Quad[] query = this.queryProjection.Propagate(inputs)[0];
            Quad[] rotaryQuery = null;
            if (this.layout.IsLatent)
            {
                if (selfAttention) cache.Keys.Add(this.latentProjection.Propagate(inputs)[0]);
                if (this.layout.RotaryDimension > 0)
                {
                    rotaryQuery = this.rotaryQueryProjection.Propagate(inputs)[0];
                    this.layout.Rotate(rotaryQuery, this.layout.RotaryDimension, position);
                    if (selfAttention)
                    {
                        Quad[] rotaryKey = this.rotaryKeyProjection.Propagate(inputs)[0];
                        this.layout.Rotate(rotaryKey, this.layout.RotaryDimension, position);
                        cache.RotaryKeys.Add(rotaryKey);
                    }
                }
            }
            else if (selfAttention)
            {
                Quad[] key = this.keyProjection.Propagate(inputs)[0];
                Quad[] value = this.valueProjection.Propagate(inputs)[0];
                if (this.layout.Rotary)
                {
                    this.layout.Rotate(query, this.layout.HeadDimension, position);
                    this.layout.Rotate(key, this.layout.HeadDimension, position);
                }

                if (this.layout.Algorithm == AttentionAlgorithm.Linear)
                {
                    cache.State ??= new LinearState(this.layout.KeyValueHeads, this.features.Count, this.layout.HeadDimension);
                    cache.State.Add(this.features.Map(key, this.layout.KeyValueHeads, query: false), value);
                }
                else
                {
                    cache.Keys.Add(key);
                    cache.Values.Add(value);
                }
            }

            if (selfAttention) cache.Length++;

            Quad[] concatenated = new Quad[this.ModelDimension];
            if (this.layout.Algorithm == AttentionAlgorithm.Linear)
            {
                var outputs = new double[this.ModelDimension];
                double[] queryFeatures = this.features.Map(query, this.HeadsCount, query: true);
                for (int head = 0; head < this.HeadsCount; head++) cache.State?.Query(queryFeatures, head, head / this.layout.GroupSize, outputs);
                for (int c = 0; c < outputs.Length; c++) concatenated[c] = (Quad)outputs[c];
            }
            else
            {
                this.StepHeads(query, rotaryQuery, cache, position, selfAttention, concatenated);
            }

            if (selfAttention) this.Evict(cache);
            return this.outputProjection.Propagate(new[] { concatenated })[0];
        }

        private void StepHeads(Quad[] query, Quad[] rotaryQuery, AttentionCache cache, int position, bool selfAttention, Quad[] concatenated)
        {
            int dimension = this.layout.HeadDimension;
            int count = cache.Keys.Count;
            int offset = cache.Length - count;
            var allowed = new List<int>(count);
            for (int j = 0; j < count; j++)
            {
                // a generated position sees the earlier ones, within the window and sparse pattern
                if (!selfAttention || this.layout.Allows(position, offset + j, position + 1, null)) allowed.Add(j);
            }

            if (allowed.Count == 0) return;

            for (int head = 0; head < this.HeadsCount; head++)
            {
                int keyOffset = (head / this.layout.GroupSize) * dimension;
                Quad[] scores = new Quad[count];
                Array.Fill(scores, Quad.NegativeInfinity);
                Span<Quad> output = concatenated.AsSpan(head * dimension, dimension);

                if (this.layout.IsLatent)
                {
                    this.StepLatentHead(head, query, rotaryQuery, cache, position, selfAttention, allowed, scores, output);
                    continue;
                }

                foreach (int j in allowed) scores[j] = this.Score(head, query, cache.Keys[j], null, null, position, offset + j);
                TransformerUtils.SoftMax(scores);

                // in the order of Propagate, so a cached position computes the same values
                foreach (int j in allowed) Utils.VectorMath.Axpy(scores[j], cache.Values[j].AsSpan(keyOffset, dimension), output);
            }
        }

        /// <summary>
        /// Latent attention on cached latents: the key projection is folded into the query and the value projection is
        /// applied once to the weighted latents, so the cache holds only the small latents
        /// </summary>
        private void StepLatentHead(int head, Quad[] query, Quad[] rotaryQuery, AttentionCache cache, int position, bool selfAttention, List<int> allowed,
                                    Quad[] scores, Span<Quad> output)
        {
            int dimension = this.layout.HeadDimension;
            int latentDimension = this.layout.LatentDimension;
            int queryOffset = head * dimension;
            int keyOffset = (head / this.layout.GroupSize) * dimension;
            int offset = cache.Length - cache.Keys.Count;
            // with LoRA adapters on the up-projections, their updates are folded in as well
            Quad[,] keyWeights = this.keyProjection.EffectiveWeights;
            Quad[,] valueWeights = this.valueProjection.EffectiveWeights;

            var foldedQuery = new Quad[latentDimension];
            for (int a = 0; a < latentDimension; a++)
            {
                Quad sum = 0;
                for (int c = 0; c < dimension; c++) sum += keyWeights[a, keyOffset + c] * query[queryOffset + c];
                foldedQuery[a] = sum;
            }

            Quad queryBias = 0;
            for (int c = 0; c < dimension; c++) queryBias += query[queryOffset + c] * this.keyProjection.Biases[keyOffset + c];

            foreach (int j in allowed)
            {
                Quad[] latent = cache.Keys[j];
                Quad dot = queryBias;
                for (int a = 0; a < latentDimension; a++) dot += foldedQuery[a] * latent[a];
                if (rotaryQuery != null)
                {
                    int rotaryOffset = head * this.layout.RotaryDimension;
                    for (int c = 0; c < this.layout.RotaryDimension; c++) dot += rotaryQuery[rotaryOffset + c] * cache.RotaryKeys[j][c];
                }

                Quad score = dot * this.layout.Scale;
                scores[j] = this.positionBias == null || !selfAttention ? score : score + this.positionBias.Bias(head, position, offset + j);
            }

            TransformerUtils.SoftMax(scores);

            var context = new Quad[latentDimension];
            foreach (int j in allowed) Utils.VectorMath.Axpy(scores[j], cache.Keys[j], context);

            for (int c = 0; c < dimension; c++)
            {
                Quad sum = this.valueProjection.Biases[keyOffset + c];
                for (int a = 0; a < latentDimension; a++) sum += context[a] * valueWeights[a, keyOffset + c];
                output[c] = sum;
            }
        }

        /// <summary>
        /// Drops the keys no later position can see through a sliding window
        /// </summary>
        private void Evict(AttentionCache cache)
        {
            if (this.layout.WindowSize == 0 || this.layout.SparseBlockSize > 0 || this.layout.Algorithm == AttentionAlgorithm.Linear) return;

            int offset = cache.Length - cache.Keys.Count;
            int first = cache.Length - this.layout.WindowSize + 1;
            int remove = Math.Min(first - offset, cache.Keys.Count);
            if (remove <= 0) return;

            cache.Keys.RemoveRange(0, remove);
            if (cache.Values.Count > 0) cache.Values.RemoveRange(0, remove);
            if (cache.RotaryKeys.Count > 0) cache.RotaryKeys.RemoveRange(0, remove);
        }

        #endregion
    }

    /// <summary>
    /// What an attention has seen while decoding: projected keys and values (keys rotated), the latents and rotated keys
    /// of latent attention, or the running sums of linear attention
    /// </summary>
    internal sealed class AttentionCache
    {
        public List<Quad[]> Keys { get; } = new List<Quad[]>();

        public List<Quad[]> Values { get; } = new List<Quad[]>();

        public List<Quad[]> RotaryKeys { get; } = new List<Quad[]>();

        /// <summary>
        /// Positions seen; keys before Length - Keys.Count were dropped by a sliding window
        /// </summary>
        public int Length { get; set; }

        internal LinearState State { get; set; }
    }

    /// <summary>
    /// Sums of linear attention per key and value head: S = Σ φ(k) vᵀ and z = Σ φ(k). The backward pass uses the same
    /// shape for the sums of the gradients of S and z
    /// </summary>
    internal sealed class LinearState
    {
        private readonly int featuresCount;
        private readonly int dimension;
        private readonly double[][] sums;
        private readonly double[][] normalizers;

        public LinearState(int heads, int featuresCount, int dimension)
        {
            this.featuresCount = featuresCount;
            this.dimension = dimension;
            this.sums = new double[heads][];
            this.normalizers = new double[heads][];
            for (int g = 0; g < heads; g++)
            {
                this.sums[g] = new double[featuresCount * dimension];
                this.normalizers[g] = new double[featuresCount];
            }
        }

        public void Add(double[] keyFeatures, Quad[] value)
        {
            for (int g = 0; g < this.sums.Length; g++)
            {
                for (int r = 0; r < this.featuresCount; r++)
                {
                    double feature = keyFeatures[(g * this.featuresCount) + r];
                    this.normalizers[g][r] += feature;
                    int row = r * this.dimension;
                    for (int c = 0; c < this.dimension; c++) this.sums[g][row + c] += feature * value[(g * this.dimension) + c];
                }
            }
        }

        /// <summary>
        /// Writes the output of query head <paramref name="head"/> into <paramref name="outputs"/> and returns its
        /// denominator
        /// </summary>
        public double Query(double[] queryFeatures, int head, int keyValueHead, double[] outputs)
        {
            double denominator = 0;
            var numerator = new double[this.dimension];
            for (int r = 0; r < this.featuresCount; r++)
            {
                double feature = queryFeatures[(head * this.featuresCount) + r];
                denominator += feature * this.normalizers[keyValueHead][r];
                int row = r * this.dimension;
                for (int c = 0; c < this.dimension; c++) numerator[c] += feature * this.sums[keyValueHead][row + c];
            }

            if (denominator <= 0) return 0;
            for (int c = 0; c < this.dimension; c++) outputs[(head * this.dimension) + c] = numerator[c] / denominator;
            return denominator;
        }

        /// <summary>
        /// Adds the gradient of the features of query head <paramref name="head"/>, given the gradients of its numerator
        /// and denominator
        /// </summary>
        public void QueryFeatureGradient(int head, int keyValueHead, double[] numeratorGradient, double denominatorGradient, double[] featureGradient)
        {
            for (int r = 0; r < this.featuresCount; r++)
            {
                double sum = denominatorGradient * this.normalizers[keyValueHead][r];
                int row = r * this.dimension;
                for (int c = 0; c < this.dimension; c++) sum += numeratorGradient[(head * this.dimension) + c] * this.sums[keyValueHead][row + c];
                featureGradient[(head * this.featuresCount) + r] += sum;
            }
        }

        /// <summary>
        /// As gradient sums: adds the gradient of S and z from one query
        /// </summary>
        public void AddQueryGradient(double[] queryFeatures, int head, int keyValueHead, double[] numeratorGradient, double denominatorGradient)
        {
            for (int r = 0; r < this.featuresCount; r++)
            {
                double feature = queryFeatures[(head * this.featuresCount) + r];
                this.normalizers[keyValueHead][r] += feature * denominatorGradient;
                int row = r * this.dimension;
                for (int c = 0; c < this.dimension; c++) this.sums[keyValueHead][row + c] += feature * numeratorGradient[(head * this.dimension) + c];
            }
        }

        /// <summary>
        /// As gradient sums: the gradient of a key's features (written) and of its value (added)
        /// </summary>
        public void KeyGradients(double[] keyFeatures, Quad[] value, double[] featureGradients, Quad[] valueGradient)
        {
            for (int g = 0; g < this.sums.Length; g++)
            {
                for (int r = 0; r < this.featuresCount; r++)
                {
                    double feature = keyFeatures[(g * this.featuresCount) + r];
                    double sum = this.normalizers[g][r];
                    int row = r * this.dimension;
                    for (int c = 0; c < this.dimension; c++)
                    {
                        sum += this.sums[g][row + c] * value[(g * this.dimension) + c];
                        valueGradient[(g * this.dimension) + c] += (Quad)(feature * this.sums[g][row + c]);
                    }

                    featureGradients[(g * this.featuresCount) + r] = sum;
                }
            }
        }
    }

    /// <summary>
    /// Positive orthogonal random features of FAVOR+: φ(x) = exp(ω·x - |x|²/2) / sqrt(m) with x = q / d^(1/4), whose dot
    /// products estimate exp(q·k / sqrt(d)). The features come from a fixed seed, not from the network's random numbers,
    /// so a network built from the same settings has the same features and seeded weights do not change
    /// </summary>
    [Serializable]
    internal sealed class LinearFeatures
    {
        private readonly double[][] omega;
        private readonly int dimension;
        private readonly double inputScale;

        public LinearFeatures(int count, int dimension, int seed)
        {
            this.dimension = dimension;
            this.inputScale = Math.Pow(dimension, -0.25);
            this.omega = new double[count][];
            ulong state = 0x2545F4914F6CDD1DUL + ((ulong)(uint)seed * 0x9E3779B97F4A7C15UL);

            // blocks of orthogonal directions (Gram-Schmidt), every one with the length of a Gaussian vector
            for (int start = 0; start < count; start += dimension)
            {
                var block = new double[dimension][];
                for (int r = 0; r < dimension; r++)
                {
                    block[r] = new double[dimension];
                    for (int c = 0; c < dimension; c++) block[r][c] = Gaussian(ref state);
                    for (int previous = 0; previous < r; previous++)
                    {
                        double projection = 0;
                        for (int c = 0; c < dimension; c++) projection += block[r][c] * block[previous][c];
                        for (int c = 0; c < dimension; c++) block[r][c] -= projection * block[previous][c];
                    }

                    double norm = 0;
                    for (int c = 0; c < dimension; c++) norm += block[r][c] * block[r][c];
                    norm = Math.Sqrt(norm);
                    for (int c = 0; c < dimension; c++) block[r][c] /= norm;
                }

                for (int r = 0; r < dimension && start + r < count; r++)
                {
                    double length = 0;
                    for (int c = 0; c < dimension; c++)
                    {
                        double value = Gaussian(ref state);
                        length += value * value;
                    }

                    length = Math.Sqrt(length);
                    this.omega[start + r] = new double[dimension];
                    for (int c = 0; c < dimension; c++) this.omega[start + r][c] = block[r][c] * length;
                }
            }
        }

        public int Count => this.omega.Length;

        internal double[][] Omega => this.omega;

        /// <summary>
        /// Features of every head of <paramref name="vector"/>. A query's features are divided by their largest
        /// exp(ω·x), which cancels in the output and keeps them in range
        /// </summary>
        public double[] Map(Quad[] vector, int heads, bool query)
        {
            int count = this.Count;
            var result = new double[heads * count];
            var x = new double[this.dimension];
            var projections = new double[count];
            for (int head = 0; head < heads; head++)
            {
                double squared = 0;
                for (int c = 0; c < this.dimension; c++)
                {
                    x[c] = vector[(head * this.dimension) + c] * this.inputScale;
                    squared += x[c] * x[c];
                }

                double maximum = double.NegativeInfinity;
                for (int r = 0; r < count; r++)
                {
                    double projection = 0;
                    for (int c = 0; c < this.dimension; c++) projection += this.omega[r][c] * x[c];
                    projections[r] = projection;
                    maximum = Math.Max(maximum, projection);
                }

                double shift = (squared / 2) + (query ? maximum : 0);
                double normalization = 1 / Math.Sqrt(count);
                for (int r = 0; r < count; r++) result[(head * count) + r] = Math.Exp(projections[r] - shift) * normalization;
            }

            return result;
        }

        /// <summary>
        /// Adds the gradient with respect to <paramref name="vector"/> given the gradient of its features:
        /// dφ/dx = φ (ω - x)
        /// </summary>
        public void Backpropagate(Quad[] vector, double[] featureValues, double[] featureGradients, int heads, Quad[] vectorGradient)
        {
            int count = this.Count;
            var gradient = new double[this.dimension];
            for (int head = 0; head < heads; head++)
            {
                Array.Clear(gradient);
                double total = 0;
                for (int r = 0; r < count; r++)
                {
                    double weight = featureGradients[(head * count) + r] * featureValues[(head * count) + r];
                    if (weight == 0) continue;

                    total += weight;
                    for (int c = 0; c < this.dimension; c++) gradient[c] += weight * this.omega[r][c];
                }

                for (int c = 0; c < this.dimension; c++)
                {
                    double x = vector[(head * this.dimension) + c] * this.inputScale;
                    vectorGradient[(head * this.dimension) + c] += (Quad)((gradient[c] - (total * x)) * this.inputScale);
                }
            }
        }

        private static double Gaussian(ref ulong state)
        {
            double u1 = (Next(ref state) >> 11) * (1.0 / (1UL << 53));
            double u2 = (Next(ref state) >> 11) * (1.0 / (1UL << 53));
            return Math.Sqrt(-2 * Math.Log(1 - u1)) * Math.Cos(2 * Math.PI * u2);
        }

        private static ulong Next(ref ulong state)
        {
            ulong value = state += 0x9E3779B97F4A7C15UL;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }
}
