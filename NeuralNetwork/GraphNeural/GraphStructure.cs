using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// The neighbours every node receives messages from, in ascending order, without repeats and without the node itself
    /// </summary>
    internal sealed class GraphStructure
    {
        private GraphStructure(int[][] incoming)
        {
            this.Incoming = incoming;
        }

        public int[][] Incoming { get; }

        public int NodeCount => this.Incoming.Length;

        public static GraphStructure Build(GraphData graph, int inputDimension)
        {
            ArgumentNullException.ThrowIfNull(graph);
            int count = graph.NodeCount;
            if (count < 1) throw new ArgumentException("The graph has no nodes", nameof(graph));
            for (int i = 0; i < count; i++)
            {
                if (graph.NodeFeatures[i] == null || graph.NodeFeatures[i].Length != inputDimension)
                    throw new ArgumentException($"Every node needs {inputDimension} features; node {i} does not have them", nameof(graph));
            }

            var incoming = new SortedSet<int>[count];
            for (int i = 0; i < count; i++) incoming[i] = new SortedSet<int>();
            foreach (var (from, to) in graph.Edges)
            {
                if (from < 0 || from >= count || to < 0 || to >= count)
                    throw new ArgumentException($"The edge ({from}, {to}) joins a node the graph does not have", nameof(graph));
                if (from == to) continue;

                incoming[to].Add(from);
                if (!graph.Directed) incoming[from].Add(to);
            }

            return new GraphStructure(incoming.Select(x => x.ToArray()).ToArray());
        }
    }
}
