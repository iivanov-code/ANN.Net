using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Scaled dot-product attention with several heads, over the same sequence (self-attention) or over a second one,
    /// such as the output of an encoder (cross-attention). Queries, keys and values are produced by three
    /// <see cref="LinearProjection"/>s, the concatenated heads are mixed by a fourth one
    /// </summary>
    [Serializable]
    internal class MultiHeadAttention
    {
        private readonly int headsCount;
        private readonly int headDimension;
        private readonly bool useCausalMask;
        private readonly Quad scale;
        private readonly LinearProjection queryProjection;
        private readonly LinearProjection keyProjection;
        private readonly LinearProjection valueProjection;
        private readonly LinearProjection outputProjection;

        private Quad[][] lastQueries;
        private Quad[][] lastKeys;
        private Quad[][] lastValues;
        private Quad[][][] lastAttentionWeights;

        public MultiHeadAttention(int modelDimension,
                                  int headsCount,
                                  bool useCausalMask,
                                  OptimizerTypes optimizerType,
                                  WeightInitType initializationType,
                                  ICollection<LearningRateOptimizer> optimizers)
        {
            if (modelDimension < 1) throw new ArgumentOutOfRangeException(nameof(modelDimension), "Must be greater than 0");
            if (headsCount < 1) throw new ArgumentOutOfRangeException(nameof(headsCount), "Must be greater than 0");
            if (modelDimension % headsCount != 0)
                throw new ArgumentException("Model dimension must be divisible by the heads count", nameof(headsCount));

            this.headsCount = headsCount;
            this.headDimension = modelDimension / headsCount;
            this.useCausalMask = useCausalMask;
            this.scale = (Quad)(1 / Math.Sqrt(this.headDimension));

            this.queryProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);
            this.keyProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);
            this.valueProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);
            this.outputProjection = new LinearProjection(modelDimension, modelDimension, optimizerType, initializationType, optimizers);
        }

        private MultiHeadAttention(MultiHeadAttention master, ReplicaContext context)
        {
            this.headsCount = master.headsCount;
            this.headDimension = master.headDimension;
            this.useCausalMask = master.useCausalMask;
            this.scale = master.scale;
            this.queryProjection = master.queryProjection.Replicate(context);
            this.keyProjection = master.keyProjection.Replicate(context);
            this.valueProjection = master.valueProjection.Replicate(context);
            this.outputProjection = master.outputProjection.Replicate(context);
        }

        public MultiHeadAttention Replicate(ReplicaContext context) => new MultiHeadAttention(this, context);

        public int ModelDimension => this.headsCount * this.headDimension;

        public int HeadsCount => this.headsCount;

        internal bool UseCausalMask => this.useCausalMask;

        internal Quad Scale => this.scale;

        internal LinearProjection QueryProjection => this.queryProjection;

        internal LinearProjection KeyProjection => this.keyProjection;

        internal LinearProjection ValueProjection => this.valueProjection;

        internal LinearProjection OutputProjection => this.outputProjection;

        /// <summary>
        /// Attention weights of the last propagation indexed as [head][query position][key position]
        /// </summary>
        public Quad[][][] AttentionWeights => this.lastAttentionWeights;

        /// <summary>
        /// Self-attention: queries, keys and values all come from <paramref name="inputs"/>
        /// </summary>
        public Quad[][] Propagate(Quad[][] inputs)
        {
            if (inputs == null) throw new ArgumentNullException(nameof(inputs));

            return this.Propagate(inputs, inputs);
        }

        /// <summary>
        /// Cross-attention: the queries come from <paramref name="queryInputs"/>, the keys and values from
        /// <paramref name="memory"/>. With the same array for both it is self-attention
        /// </summary>
        public Quad[][] Propagate(Quad[][] queryInputs, Quad[][] memory)
        {
            if (queryInputs == null) throw new ArgumentNullException(nameof(queryInputs));
            if (memory == null) throw new ArgumentNullException(nameof(memory));

            int length = queryInputs.Length;
            int memoryLength = memory.Length;
            Quad[][] queries = this.queryProjection.Propagate(queryInputs);
            Quad[][] keys = this.keyProjection.Propagate(memory);
            Quad[][] values = this.valueProjection.Propagate(memory);

            Quad[][] concatenated = TransformerUtils.CreateSequence(length, this.ModelDimension);
            Quad[][][] attentionWeights = new Quad[this.headsCount][][];

            for (int head = 0; head < this.headsCount; head++)
            {
                int offset = head * this.headDimension;
                attentionWeights[head] = new Quad[length][];

                for (int i = 0; i < length; i++)
                {
                    Quad[] scores = new Quad[memoryLength];
                    for (int j = 0; j < memoryLength; j++)
                    {
                        if (this.IsMasked(i, j))
                        {
                            scores[j] = Quad.NegativeInfinity;
                            continue;
                        }

                        Quad dot = 0;
                        for (int c = 0; c < this.headDimension; c++)
                        {
                            dot += queries[i][offset + c] * keys[j][offset + c];
                        }

                        scores[j] = dot * this.scale;
                    }

                    TransformerUtils.SoftMax(scores);
                    attentionWeights[head][i] = scores;

                    // value row by value row; every output still adds its products in key order, starting from 0
                    Span<Quad> output = concatenated[i].AsSpan(offset, this.headDimension);
                    for (int j = 0; j < memoryLength; j++)
                    {
                        Utils.VectorMath.Axpy(scores[j], values[j].AsSpan(offset, this.headDimension), output);
                    }
                }
            }

            this.lastQueries = queries;
            this.lastKeys = keys;
            this.lastValues = values;
            this.lastAttentionWeights = attentionWeights;

            return this.outputProjection.Propagate(concatenated);
        }

        /// <summary>
        /// Propagates the gradient of the outputs of a self-attention back to its inputs and updates all four projections
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            var (queryGradients, keyGradients, valueGradients) = this.BackpropagateProjections(outputGradients);
            return TransformerUtils.SequenceSum(TransformerUtils.SequenceSum(queryGradients, keyGradients), valueGradients);
        }

        /// <summary>
        /// Propagates the gradient of the outputs back and updates all four projections; returns the gradient with
        /// respect to the query inputs, and <paramref name="memoryGradients"/> with respect to the memory
        /// </summary>
        public Quad[][] Backpropagate(Quad[][] outputGradients, out Quad[][] memoryGradients)
        {
            var (queryGradients, keyGradients, valueGradients) = this.BackpropagateProjections(outputGradients);
            memoryGradients = TransformerUtils.SequenceSum(keyGradients, valueGradients);
            return queryGradients;
        }

        /// <summary>
        /// Gradients with respect to the inputs of the query, key and value projections
        /// </summary>
        private (Quad[][] Queries, Quad[][] Keys, Quad[][] Values) BackpropagateProjections(Quad[][] outputGradients)
        {
            if (outputGradients == null) throw new ArgumentNullException(nameof(outputGradients));
            if (this.lastAttentionWeights == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int length = this.lastQueries.Length;
            int memoryLength = this.lastKeys.Length;
            Quad[][] concatenatedGradients = this.outputProjection.Backpropagate(outputGradients);

            Quad[][] queryGradients = TransformerUtils.CreateSequence(length, this.ModelDimension);
            Quad[][] keyGradients = TransformerUtils.CreateSequence(memoryLength, this.ModelDimension);
            Quad[][] valueGradients = TransformerUtils.CreateSequence(memoryLength, this.ModelDimension);

            for (int head = 0; head < this.headsCount; head++)
            {
                int offset = head * this.headDimension;
                Quad[][] attentionWeights = this.lastAttentionWeights[head];

                for (int i = 0; i < length; i++)
                {
                    Quad[] weights = attentionWeights[i];
                    Quad[] weightGradients = new Quad[memoryLength];
                    Quad weightedGradientSum = 0;

                    for (int j = 0; j < memoryLength; j++)
                    {
                        if (this.IsMasked(i, j))
                        {
                            continue;
                        }

                        Quad dot = 0;
                        for (int c = 0; c < this.headDimension; c++)
                        {
                            Quad gradient = concatenatedGradients[i][offset + c];
                            dot += gradient * this.lastValues[j][offset + c];
                            valueGradients[j][offset + c] += weights[j] * gradient;
                        }

                        weightGradients[j] = dot;
                        weightedGradientSum += dot * weights[j];
                    }

                    for (int j = 0; j < memoryLength; j++)
                    {
                        if (this.IsMasked(i, j))
                        {
                            continue;
                        }

                        // soft-max derivative followed by the 1 / sqrt(headDimension) scaling
                        Quad scoreGradient = weights[j] * (weightGradients[j] - weightedGradientSum) * this.scale;
                        for (int c = 0; c < this.headDimension; c++)
                        {
                            queryGradients[i][offset + c] += scoreGradient * this.lastKeys[j][offset + c];
                            keyGradients[j][offset + c] += scoreGradient * this.lastQueries[i][offset + c];
                        }
                    }
                }
            }

            return (this.queryProjection.Backpropagate(queryGradients),
                    this.keyProjection.Backpropagate(keyGradients),
                    this.valueProjection.Backpropagate(valueGradients));
        }

        /// <summary>
        /// Keys and values of <paramref name="memory"/> for <see cref="Step"/> in cross-attention; they do not change
        /// while a sequence is decoded
        /// </summary>
        public AttentionCache Cache(Quad[][] memory)
        {
            if (memory == null) throw new ArgumentNullException(nameof(memory));

            var cache = new AttentionCache();
            cache.Keys.AddRange(this.keyProjection.Propagate(memory));
            cache.Values.AddRange(this.valueProjection.Propagate(memory));
            return cache;
        }

        /// <summary>
        /// Output of one new position. In self-attention (<paramref name="selfAttention"/>) the key and value of
        /// <paramref name="input"/> are appended to <paramref name="cache"/> first, and the position attends to every
        /// cached one, which a causal mask allows; in cross-attention it attends to the cached memory
        /// </summary>
        public Quad[] Step(Quad[] input, AttentionCache cache, bool selfAttention)
        {
            if (input == null) throw new ArgumentNullException(nameof(input));
            if (cache == null) throw new ArgumentNullException(nameof(cache));

            Quad[][] inputs = { input };
            Quad[] query = this.queryProjection.Propagate(inputs)[0];
            if (selfAttention)
            {
                cache.Keys.Add(this.keyProjection.Propagate(inputs)[0]);
                cache.Values.Add(this.valueProjection.Propagate(inputs)[0]);
            }

            int memoryLength = cache.Keys.Count;
            Quad[] concatenated = new Quad[this.ModelDimension];
            for (int head = 0; head < this.headsCount; head++)
            {
                int offset = head * this.headDimension;
                Quad[] scores = new Quad[memoryLength];
                for (int j = 0; j < memoryLength; j++)
                {
                    Quad[] key = cache.Keys[j];
                    Quad dot = 0;
                    for (int c = 0; c < this.headDimension; c++)
                    {
                        dot += query[offset + c] * key[offset + c];
                    }

                    scores[j] = dot * this.scale;
                }

                TransformerUtils.SoftMax(scores);

                // in the order of Propagate, so a cached position computes the same values
                Span<Quad> output = concatenated.AsSpan(offset, this.headDimension);
                for (int j = 0; j < memoryLength; j++)
                {
                    Utils.VectorMath.Axpy(scores[j], cache.Values[j].AsSpan(offset, this.headDimension), output);
                }
            }

            return this.outputProjection.Propagate(new[] { concatenated })[0];
        }

        private bool IsMasked(int queryPosition, int keyPosition)
        {
            return this.useCausalMask && keyPosition > queryPosition;
        }
    }

    /// <summary>
    /// Projected keys and values of the positions an attention has seen, one row per position
    /// </summary>
    internal sealed class AttentionCache
    {
        public List<Quad[]> Keys { get; } = new List<Quad[]>();

        public List<Quad[]> Values { get; } = new List<Quad[]>();
    }
}
