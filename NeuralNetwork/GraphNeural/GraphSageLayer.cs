using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// GraphSAGE with the mean: hᵢ' = W [hᵢ, mean of the neighbours' h] + b; a node without neighbours joins zeros
    /// </summary>
    internal sealed class GraphSageLayer : IGraphLayer
    {
        private readonly LinearProjection projection;
        private readonly int inputs;
        private GraphStructure lastGraph;

        public GraphSageLayer(int inputs, int outputs, OptimizerTypes optimizerType, WeightInitType initializationType,
                              ICollection<LearningRateOptimizer> optimizers)
        {
            this.inputs = inputs;
            this.projection = new LinearProjection(2 * inputs, outputs, optimizerType, initializationType, optimizers);
        }

        private GraphSageLayer(GraphSageLayer master, ReplicaContext context)
        {
            this.inputs = master.inputs;
            this.projection = master.projection.Replicate(context);
        }

        public IGraphLayer Replicate(ReplicaContext context) => new GraphSageLayer(this, context);

        /// <summary>
        /// W of [2 inputs, outputs]: the rows of the node's own features, then those of its neighbours' mean
        /// </summary>
        public LinearProjection Projection => this.projection;

        public Quad[][] Propagate(GraphStructure graph, Quad[][] inputs)
        {
            this.lastGraph = graph;
            Quad[][] joined = TransformerUtils.CreateSequence(graph.NodeCount, 2 * this.inputs);
            for (int i = 0; i < graph.NodeCount; i++)
            {
                inputs[i].CopyTo(joined[i], 0);
                int[] neighbours = graph.Incoming[i];
                if (neighbours.Length == 0) continue;

                Span<Quad> mean = joined[i].AsSpan(this.inputs);
                var share = (Quad)(1.0 / neighbours.Length);
                foreach (int j in neighbours) Utils.VectorMath.Axpy(share, inputs[j], mean);
            }

            return this.projection.Propagate(joined);
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (this.lastGraph == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[][] joinedGradients = this.projection.Backpropagate(outputGradients);
            Quad[][] inputGradients = TransformerUtils.CreateSequence(this.lastGraph.NodeCount, this.inputs);
            for (int i = 0; i < this.lastGraph.NodeCount; i++)
            {
                Utils.VectorMath.Axpy((Quad)1, joinedGradients[i].AsSpan(0, this.inputs), inputGradients[i]);
                int[] neighbours = this.lastGraph.Incoming[i];
                if (neighbours.Length == 0) continue;

                var share = (Quad)(1.0 / neighbours.Length);
                foreach (int j in neighbours) Utils.VectorMath.Axpy(share, joinedGradients[i].AsSpan(this.inputs), inputGradients[j]);
            }

            return inputGradients;
        }
    }
}
