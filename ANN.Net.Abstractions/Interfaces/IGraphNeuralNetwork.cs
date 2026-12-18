using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Graph neural network (message passing): every layer updates each node from itself and its neighbours, so after k
    /// layers a node has information from the nodes up to k edges away. It predicts every node
    /// (<see cref="GraphReadout.Nodes"/>) or the whole graph from its pooled nodes
    /// </summary>
    public interface IGraphNeuralNetwork : IFreezableNetwork
    {
        /// <summary>
        /// One output vector for every node, or a single one for the graph
        /// </summary>
        Quad[][] Propagate(GraphData graph);

        /// <summary>
        /// Backpropagates the error against the targets of the last propagation and updates the weights. Node
        /// predictions take a target for every node, where null marks a node without a label (it adds no error, as in
        /// semi-supervised node classification); graph predictions take one target. Returns the total error
        /// </summary>
        Quad Backpropagate(Quad[][] targets);

        /// <summary>
        /// One step of mini-batch gradient descent on several threads; see <see cref="ISequenceNetwork.TrainBatch"/>
        /// </summary>
        Quad TrainBatch(IReadOnlyList<GraphData> graphs, IReadOnlyList<Quad[][]> targets, Settings.BatchOptions options = null);

        Quad[][] Values { get; }

        Quad[][] Errors { get; }

        ICollection<LearningRateOptimizer> Optimizers { get; }

        int InputDimension { get; }

        int OutputDimension { get; }

        GraphReadout Readout { get; }

        bool OutputApplySoftMax { get; }
    }
}
