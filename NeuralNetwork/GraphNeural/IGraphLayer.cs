using ANN.Net.Optimizers;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// One message-passing layer: new features for every node from itself and its neighbours
    /// </summary>
    internal interface IGraphLayer
    {
        Quad[][] Propagate(GraphStructure graph, Quad[][] inputs);

        /// <summary>
        /// Propagates the gradient of the outputs back to the inputs of the last propagation and updates the weights
        /// </summary>
        Quad[][] Backpropagate(Quad[][] outputGradients);

        IGraphLayer Replicate(ReplicaContext context);
    }
}
