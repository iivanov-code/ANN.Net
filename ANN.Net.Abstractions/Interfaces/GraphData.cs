using System;
using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A graph for a graph neural network: a feature vector for every node and the edges between nodes. Messages travel
    /// along an edge from <c>From</c> to <c>To</c>, and both ways unless the graph is directed. Repeated edges count once
    /// and edges from a node to itself are ignored; the layers that use the node itself add it on their own
    /// </summary>
    public sealed class GraphData
    {
        public GraphData(Quad[][] nodeFeatures, IReadOnlyList<(int From, int To)> edges, bool directed = false)
        {
            this.NodeFeatures = nodeFeatures ?? throw new ArgumentNullException(nameof(nodeFeatures));
            this.Edges = edges ?? throw new ArgumentNullException(nameof(edges));
            this.Directed = directed;
        }

        public Quad[][] NodeFeatures { get; }

        public IReadOnlyList<(int From, int To)> Edges { get; }

        public bool Directed { get; }

        public int NodeCount => this.NodeFeatures.Length;
    }
}
