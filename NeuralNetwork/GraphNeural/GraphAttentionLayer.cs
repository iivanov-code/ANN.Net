using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// Graph attention (GAT): zᵢ = W hᵢ + b, and every head k gives node i the mix Σⱼ αᵢⱼ zⱼ of its own and its
    /// neighbours' features, with αᵢⱼ the soft-max over j of LeakyReLU(aₖ · zⱼ + a'ₖ · zᵢ, 0.2). The heads are joined
    /// </summary>
    internal sealed class GraphAttentionLayer : IGraphLayer
    {
        private const float NEGATIVE_SLOPE = 0.2f;

        private readonly LinearProjection projection;
        private readonly int headsCount;
        private readonly int headDimension;
        private readonly Quad[] sourceWeights;
        private readonly Quad[] targetWeights;
        private readonly ArrayOptimizer sourceOptimizer;
        private readonly ArrayOptimizer targetOptimizer;

        private GraphStructure lastGraph;
        private Quad[][] lastProjected;

        // [node][head][neighbour], the node itself first and then its incoming neighbours in order
        private Quad[][][] lastWeights;
        private Quad[][][] lastScores;

        public GraphAttentionLayer(int inputs, int outputs, int headsCount, OptimizerTypes optimizerType, WeightInitType initializationType,
                                   ICollection<LearningRateOptimizer> optimizers)
        {
            if (outputs % headsCount != 0) throw new ArgumentException("The outputs must be divisible by the heads count", nameof(headsCount));

            this.headsCount = headsCount;
            this.headDimension = outputs / headsCount;
            this.projection = new LinearProjection(inputs, outputs, optimizerType, initializationType, optimizers);
            this.sourceWeights = new Quad[outputs];
            this.targetWeights = new Quad[outputs];
            this.sourceOptimizer = ArrayOptimizer.Create(optimizerType, outputs, optimizers).Quantizable(this.sourceWeights, 1);
            this.targetOptimizer = ArrayOptimizer.Create(optimizerType, outputs, optimizers).Quantizable(this.targetWeights, 1);
            for (int i = 0; i < outputs; i++)
            {
                this.sourceWeights[i] = TransformerUtils.InitialWeight(initializationType, this.headDimension, 1);
                this.targetWeights[i] = TransformerUtils.InitialWeight(initializationType, this.headDimension, 1);
            }
        }

        private GraphAttentionLayer(GraphAttentionLayer master, ReplicaContext context)
        {
            this.headsCount = master.headsCount;
            this.headDimension = master.headDimension;
            this.projection = master.projection.Replicate(context);
            this.sourceWeights = master.sourceWeights;
            this.targetWeights = master.targetWeights;
            this.sourceOptimizer = context.Link(master.sourceOptimizer, master.sourceWeights, "sourceAttention");
            this.targetOptimizer = context.Link(master.targetOptimizer, master.targetWeights, "targetAttention");
        }

        public IGraphLayer Replicate(ReplicaContext context) => new GraphAttentionLayer(this, context);

        public LinearProjection Projection => this.projection;

        public int HeadsCount => this.headsCount;

        public int HeadDimension => this.headDimension;

        /// <summary>
        /// aₖ of every head one after the other, applied to the neighbour (source) of a message
        /// </summary>
        public IReadOnlyList<Quad> SourceWeights => this.sourceWeights;

        /// <summary>
        /// a'ₖ of every head one after the other, applied to the node that receives the message
        /// </summary>
        public IReadOnlyList<Quad> TargetWeights => this.targetWeights;

        public static float NegativeSlope => NEGATIVE_SLOPE;

        public Quad[][] Propagate(GraphStructure graph, Quad[][] inputs)
        {
            int count = graph.NodeCount;
            Quad[][] projected = this.projection.Propagate(inputs);
            Quad[][] outputs = TransformerUtils.CreateSequence(count, this.headsCount * this.headDimension);
            var weights = new Quad[count][][];
            var scores = new Quad[count][][];

            for (int i = 0; i < count; i++)
            {
                int[] neighbours = graph.Incoming[i];
                weights[i] = new Quad[this.headsCount][];
                scores[i] = new Quad[this.headsCount][];
                for (int head = 0; head < this.headsCount; head++)
                {
                    int offset = head * this.headDimension;
                    Quad target = this.Dot(this.targetWeights, projected[i], offset);
                    var score = new Quad[neighbours.Length + 1];
                    for (int n = 0; n <= neighbours.Length; n++)
                    {
                        score[n] = this.Dot(this.sourceWeights, projected[Neighbour(i, neighbours, n)], offset) + target;
                    }

                    var weight = new Quad[score.Length];
                    for (int n = 0; n < score.Length; n++) weight[n] = score[n] > 0 ? score[n] : NEGATIVE_SLOPE * score[n];
                    TransformerUtils.SoftMax(weight);

                    Span<Quad> output = outputs[i].AsSpan(offset, this.headDimension);
                    for (int n = 0; n < weight.Length; n++)
                    {
                        Utils.VectorMath.Axpy(weight[n], projected[Neighbour(i, neighbours, n)].AsSpan(offset, this.headDimension), output);
                    }

                    weights[i][head] = weight;
                    scores[i][head] = score;
                }
            }

            this.lastGraph = graph;
            this.lastProjected = projected;
            this.lastWeights = weights;
            this.lastScores = scores;
            return outputs;
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (this.lastGraph == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int count = this.lastGraph.NodeCount;
            int width = this.headsCount * this.headDimension;
            Quad[][] projectedGradients = TransformerUtils.CreateSequence(count, width);
            var sourceGradients = new Quad[width];
            var targetGradients = new Quad[width];

            for (int i = 0; i < count; i++)
            {
                int[] neighbours = this.lastGraph.Incoming[i];
                for (int head = 0; head < this.headsCount; head++)
                {
                    int offset = head * this.headDimension;
                    Quad[] weight = this.lastWeights[i][head];
                    Quad[] score = this.lastScores[i][head];
                    ReadOnlySpan<Quad> gradient = outputGradients[i].AsSpan(offset, this.headDimension);

                    var weightGradients = new Quad[weight.Length];
                    Quad weightedSum = 0;
                    for (int n = 0; n < weight.Length; n++)
                    {
                        int j = Neighbour(i, neighbours, n);
                        Quad dot = 0;
                        for (int c = 0; c < this.headDimension; c++) dot += gradient[c] * this.lastProjected[j][offset + c];
                        weightGradients[n] = dot;
                        weightedSum += dot * weight[n];
                        Utils.VectorMath.Axpy(weight[n], gradient, projectedGradients[j].AsSpan(offset, this.headDimension));
                    }

                    for (int n = 0; n < weight.Length; n++)
                    {
                        int j = Neighbour(i, neighbours, n);

                        // soft-max, then LeakyReLU; the score is aₖ · zⱼ + a'ₖ · zᵢ
                        Quad scoreGradient = weight[n] * (weightGradients[n] - weightedSum) * (score[n] > 0 ? 1 : NEGATIVE_SLOPE);
                        for (int c = 0; c < this.headDimension; c++)
                        {
                            int k = offset + c;
                            projectedGradients[j][k] += scoreGradient * this.sourceWeights[k];
                            projectedGradients[i][k] += scoreGradient * this.targetWeights[k];
                            sourceGradients[k] += scoreGradient * this.lastProjected[j][k];
                            targetGradients[k] += scoreGradient * this.lastProjected[i][k];
                        }
                    }
                }
            }

            this.sourceOptimizer.Update(this.sourceWeights, sourceGradients);
            this.targetOptimizer.Update(this.targetWeights, targetGradients);
            return this.projection.Backpropagate(projectedGradients);
        }

        /// <summary>
        /// The node itself at 0, then its incoming neighbours
        /// </summary>
        private static int Neighbour(int node, int[] neighbours, int n) => n == 0 ? node : neighbours[n - 1];

        private Quad Dot(Quad[] attention, Quad[] values, int offset)
        {
            Quad sum = 0;
            for (int c = 0; c < this.headDimension; c++) sum += attention[offset + c] * values[offset + c];
            return sum;
        }
    }
}
