using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// Graph convolution: hᵢ' = W Σⱼ cᵢⱼ hⱼ + b over the node and its neighbours, with cᵢⱼ = 1 / sqrt(dᵢ dⱼ) and d the
    /// incoming edges plus one (the symmetric normalization with self-loops of Kipf and Welling)
    /// </summary>
    internal sealed class GraphConvolutionLayer : IGraphLayer
    {
        private readonly LinearProjection projection;
        private GraphStructure lastGraph;

        public GraphConvolutionLayer(int inputs, int outputs, OptimizerTypes optimizerType, WeightInitType initializationType,
                                     ICollection<LearningRateOptimizer> optimizers)
        {
            this.projection = new LinearProjection(inputs, outputs, optimizerType, initializationType, optimizers);
        }

        private GraphConvolutionLayer(GraphConvolutionLayer master, ReplicaContext context)
        {
            this.projection = master.projection.Replicate(context);
        }

        public IGraphLayer Replicate(ReplicaContext context) => new GraphConvolutionLayer(this, context);

        public LinearProjection Projection => this.projection;

        public Quad[][] Propagate(GraphStructure graph, Quad[][] inputs)
        {
            this.lastGraph = graph;
            return this.projection.Propagate(Aggregate(graph, inputs, transpose: false));
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (this.lastGraph == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            // the normalized adjacency is symmetric in its weights, so the gradient flows back along the reversed edges
            return Aggregate(this.lastGraph, this.projection.Backpropagate(outputGradients), transpose: true);
        }

        /// <summary>
        /// Σⱼ cᵢⱼ xⱼ for every node i, or with <paramref name="transpose"/> the sum along the reversed edges
        /// </summary>
        private static Quad[][] Aggregate(GraphStructure graph, Quad[][] values, bool transpose)
        {
            int count = graph.NodeCount;
            int dimension = values[0].Length;
            var degrees = new double[count];
            for (int i = 0; i < count; i++) degrees[i] = graph.Incoming[i].Length + 1;

            Quad[][] result = TransformerUtils.CreateSequence(count, dimension);
            for (int i = 0; i < count; i++)
            {
                Utils.VectorMath.Axpy((Quad)(1 / degrees[i]), values[i], result[i]);
                foreach (int j in graph.Incoming[i])
                {
                    var weight = (Quad)(1 / Math.Sqrt(degrees[i] * degrees[j]));
                    if (transpose) Utils.VectorMath.Axpy(weight, values[i], result[j]);
                    else Utils.VectorMath.Axpy(weight, values[j], result[i]);
                }
            }

            return result;
        }
    }
}
