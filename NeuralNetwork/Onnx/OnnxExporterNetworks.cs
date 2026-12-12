using System;
using System.IO;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Onnx;

namespace ANN.Net
{
    public static partial class OnnxExporter
    {
        /// <summary>
        /// Encodes a recurrent network of <c>NetworkFactory.BuildRecurrent</c> (opset 13). The model has one float input,
        /// <see cref="OnnxExportOptions.InputName"/>, of shape [batch, sequence, <see cref="ISequenceNetwork.InputDimension"/>]
        /// (batch-major, both the batch and the sequence length open), and one float output,
        /// <see cref="OnnxExportOptions.OutputName"/>, of shape [batch, sequence, <see cref="ISequenceNetwork.OutputDimension"/>]: the
        /// output of every step, as <see cref="ISequenceNetwork.Propagate"/> gives it for each sequence of the batch. Every
        /// sequence of a batch has the full length and starts from zero states. LSTM (with or without peepholes), GRU and
        /// RNN levels become the ONNX LSTM, GRU and RNN operators; attention, the output layer and its soft-max become
        /// primitive operators. Weights are stored as floats
        /// </summary>
        /// <exception cref="NotSupportedException">The network is not one of <c>NetworkFactory.BuildRecurrent</c>, or
        /// <see cref="OnnxExportOptions.WeightPrecision"/> is not single precision</exception>
        public static byte[] ExportRecurrent(IRecurrentNetwork network, OnnxExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            if (network is not Recurrent.RecurrentNetwork recurrent)
                throw new NotSupportedException($"A {network.GetType().Name} cannot be exported to ONNX");

            return new RecurrentOnnxBuilder(recurrent, options ?? new OnnxExportOptions()).Build();
        }

        /// <inheritdoc cref="ExportRecurrent(IRecurrentNetwork, OnnxExportOptions)"/>
        public static void ExportRecurrent(IRecurrentNetwork network, string filePath, OnnxExportOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            File.WriteAllBytes(filePath, ExportRecurrent(network, options));
        }

        /// <summary>
        /// Encodes a graph neural network of <c>NetworkFactory.BuildGraphNeuralNetwork</c> (opset 13) for one graph at a
        /// time. The model has two float inputs: <see cref="OnnxExportOptions.InputName"/>, the node features
        /// [nodes, <see cref="IGraphNeuralNetwork.InputDimension"/>], and <see cref="OnnxExportOptions.AdjacencyName"/>, the
        /// adjacency [nodes, nodes] with any value but 0 at [from, to] for an edge that carries messages from node
        /// <c>from</c> to node <c>to</c> (both [from, to] and [to, from] for an undirected edge); the diagonal is ignored and
        /// the number of nodes is open. <see cref="GraphAdjacency"/> and <see cref="GraphNodeFeatures"/> build both from a
        /// <see cref="GraphData"/>. The float output <see cref="OnnxExportOptions.OutputName"/> is
        /// [nodes, <see cref="IGraphNeuralNetwork.OutputDimension"/>] for the readout <see cref="Abstractions.Enums.GraphReadout.Nodes"/> and
        /// [1, <see cref="IGraphNeuralNetwork.OutputDimension"/>] for the readouts that pool the nodes: the rows
        /// <see cref="IGraphNeuralNetwork.Propagate"/> gives. Dropout is left out, as when the network does not train
        /// </summary>
        /// <exception cref="NotSupportedException">The network is not one of <c>NetworkFactory.BuildGraphNeuralNetwork</c>, or
        /// <see cref="OnnxExportOptions.WeightPrecision"/> is not single precision</exception>
        public static byte[] ExportGraphNeural(IGraphNeuralNetwork network, OnnxExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            if (network is not GraphNeural.GraphNeuralNetwork graphNeural)
                throw new NotSupportedException($"A {network.GetType().Name} cannot be exported to ONNX");

            return new GraphNeuralOnnxBuilder(graphNeural, options ?? new OnnxExportOptions()).Build();
        }

        /// <inheritdoc cref="ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/>
        public static void ExportGraphNeural(IGraphNeuralNetwork network, string filePath, OnnxExportOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            File.WriteAllBytes(filePath, ExportGraphNeural(network, options));
        }

        /// <summary>
        /// The adjacency input of <see cref="ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/> for
        /// <paramref name="graph"/>: [nodes, nodes] with 1 at [from, to] for every edge, and at [to, from] too unless the
        /// graph is directed. Repeated edges give 1 once and edges from a node to itself are left out, so the model sees the
        /// edges the network sees
        /// </summary>
        public static OnnxTensor GraphAdjacency(GraphData graph)
        {
            ArgumentNullException.ThrowIfNull(graph);

            int count = graph.NodeCount;
            var adjacency = new float[checked(count * count)];
            foreach (var (from, to) in graph.Edges)
            {
                if (from < 0 || from >= count || to < 0 || to >= count)
                    throw new ArgumentException($"The edge ({from}, {to}) joins a node the graph does not have", nameof(graph));
                if (from == to) continue;

                adjacency[(from * count) + to] = 1;
                if (!graph.Directed) adjacency[(to * count) + from] = 1;
            }

            return new OnnxTensor(adjacency, count, count);
        }

        /// <summary>
        /// The node feature input of <see cref="ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/> for
        /// <paramref name="graph"/>: [nodes, features], a row per node
        /// </summary>
        public static OnnxTensor GraphNodeFeatures(GraphData graph)
        {
            ArgumentNullException.ThrowIfNull(graph);
            if (graph.NodeCount < 1) throw new ArgumentException("The graph has no nodes", nameof(graph));

            int features = graph.NodeFeatures[0]?.Length ?? 0;
            var values = new float[checked(graph.NodeCount * features)];
            for (int i = 0; i < graph.NodeCount; i++)
            {
                Quad[] row = graph.NodeFeatures[i];
                if (row == null || row.Length != features) throw new ArgumentException($"Node {i} does not have {features} features", nameof(graph));
                for (int k = 0; k < features; k++) values[(i * features) + k] = row[k];
            }

            return new OnnxTensor(values, graph.NodeCount, features);
        }
    }
}
