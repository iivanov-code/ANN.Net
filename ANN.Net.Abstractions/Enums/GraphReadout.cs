namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// What a graph neural network predicts: every node, or the whole graph from its pooled nodes
    /// </summary>
    public enum GraphReadout : byte
    {
        /// <summary>
        /// One output for every node
        /// </summary>
        Nodes = 0,

        /// <summary>
        /// One output for the graph from the mean of its nodes
        /// </summary>
        Mean = 1,

        /// <summary>
        /// One output for the graph from the sum of its nodes
        /// </summary>
        Sum = 2,

        /// <summary>
        /// One output for the graph from the largest value of every feature over its nodes
        /// </summary>
        Max = 3,
    }
}
