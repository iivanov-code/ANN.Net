using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.GraphNeural;
using Microsoft.ML.OnnxRuntime;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Graph neural networks exported by <see cref="OnnxExporter.ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/>
    /// compute in ONNX Runtime what <see cref="IGraphNeuralNetwork.Propagate"/> computes, fed with
    /// <see cref="OnnxExporter.GraphNodeFeatures"/> and <see cref="OnnxExporter.GraphAdjacency"/>
    /// </summary>
    public class OnnxGraphNeuralExportTests
    {
        private const int Features = 3;
        private const int Outputs = 3;

        public static TheoryData<GraphLayerType, GraphReadout, bool> Cases()
        {
            var data = new TheoryData<GraphLayerType, GraphReadout, bool>();
            foreach (GraphLayerType layer in new[] { GraphLayerType.Convolution, GraphLayerType.Sage, GraphLayerType.Attention })
            {
                foreach (GraphReadout readout in new[] { GraphReadout.Nodes, GraphReadout.Mean, GraphReadout.Sum, GraphReadout.Max })
                {
                    data.Add(layer, readout, false);
                    data.Add(layer, readout, true);
                }
            }

            return data;
        }

        private static GraphNeuralNetwork Network(GraphLayerType layer, GraphReadout readout, bool softMax, ActivationTypes activation = ActivationTypes.HyperbolicTangens,
                                                  int heads = 2, int seed = 5)
        {
            var network = (GraphNeuralNetwork)NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
            {
                InputDimension = Features, HiddenDimension = 6, LayersCount = 2, OutputDimension = Outputs, LayerType = layer, HeadsCount = (ushort)heads,
                Readout = readout, ActivationType = activation, OutputApplySoftMax = softMax, Dropout = 0.3f, Seed = seed
            });
            network.Training = false;

            var random = new Random(seed);
            foreach (var link in network.EnumerateTensors().Links)
            {
                Span<Quad> values = link.Values();
                for (int i = 0; i < values.Length; i++) values[i] = (Quad)((random.NextDouble() * 1.6) - 0.8);
            }

            return network;
        }

        /// <summary>
        /// Seven nodes: a repeated edge, an edge both ways, self loops (also on a node with no other edge), a node with
        /// no edges and a node only reached by others
        /// </summary>
        private static GraphData Graph(bool directed, int seed = 9)
        {
            var random = new Random(seed);
            Quad[][] features = Enumerable.Range(0, 7).Select(_ => Enumerable.Range(0, Features).Select(_ => (Quad)((random.NextDouble() * 4) - 2)).ToArray()).ToArray();
            var edges = new List<(int, int)> { (0, 1), (1, 2), (2, 0), (0, 1), (3, 1), (1, 3), (2, 2), (4, 4), (3, 5), (0, 5), (2, 5), (5, 5) };
            return new GraphData(features, edges, directed);
        }

        private static void AssertSameAsNetwork(IGraphNeuralNetwork network, byte[] model, GraphData graph, OnnxExportOptions options = null,
                                                OnnxTensor adjacency = null)
        {
            options ??= new OnnxExportOptions();
            OnnxTensor output = OnnxExportTests.RunModel(model, new Dictionary<string, OnnxTensor>
            {
                [options.InputName] = OnnxExporter.GraphNodeFeatures(graph),
                [options.AdjacencyName] = adjacency ?? OnnxExporter.GraphAdjacency(graph)
            });

            Quad[][] expected = network.Propagate(graph);
            Assert.Equal(new[] { expected.Length, Outputs }, output.Shape);
            OnnxExportTests.AssertClose(expected.SelectMany(x => x.Select(v => (float)v)).ToArray(), output.Data, "ONNX Runtime");
        }

        [Theory]
        [MemberData(nameof(Cases))]
        public void EveryLayerAndReadout_MatchesPropagate_OnDirectedAndUndirectedGraphs(GraphLayerType layer, GraphReadout readout, bool directed)
        {
            GraphNeuralNetwork network = Network(layer, readout, softMax: readout != GraphReadout.Nodes || directed);

            AssertSameAsNetwork(network, OnnxExporter.ExportGraphNeural(network), Graph(directed));
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution, ActivationTypes.RELU)]
        [InlineData(GraphLayerType.Sage, ActivationTypes.LeakyRELU)]
        [InlineData(GraphLayerType.Attention, ActivationTypes.GELU)]
        public void OneModel_TakesGraphsOfAnySize(GraphLayerType layer, ActivationTypes activation)
        {
            GraphNeuralNetwork network = Network(layer, GraphReadout.Nodes, false, activation, heads: 3);
            byte[] model = OnnxExporter.ExportGraphNeural(network);

            AssertSameAsNetwork(network, model, Graph(false));
            AssertSameAsNetwork(network, model, new GraphData(new[] { new Quad[] { 0.5f, -1, 2 } }, Array.Empty<(int, int)>()));
            AssertSameAsNetwork(network, model, new GraphData(new[] { new Quad[] { 0.5f, -1, 2 }, new Quad[] { 1, 1, -0.5f } }, new[] { (1, 0) }, directed: true));
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution)]
        [InlineData(GraphLayerType.Sage)]
        [InlineData(GraphLayerType.Attention)]
        public void Adjacency_CountsAnyValueButZeroOnceAndIgnoresTheDiagonal(GraphLayerType layer)
        {
            GraphNeuralNetwork network = Network(layer, GraphReadout.Nodes, true);
            GraphData graph = Graph(true);
            float[] raw = OnnxExporter.GraphAdjacency(graph).Data.Select(x => x * 2.5f).ToArray();
            for (int i = 0; i < graph.NodeCount; i++) raw[(i * graph.NodeCount) + i] = -3;

            AssertSameAsNetwork(network, OnnxExporter.ExportGraphNeural(network), graph, adjacency: new OnnxTensor(raw, graph.NodeCount, graph.NodeCount));
        }

        [Fact]
        public void GraphAdjacency_HasOneForEveryEdge_BothWaysUnlessDirected()
        {
            var edges = new[] { (0, 1), (0, 1), (2, 2), (2, 0) };
            Quad[][] features = Enumerable.Range(0, 3).Select(i => new Quad[] { i }).ToArray();

            Assert.Equal(new float[] { 0, 1, 0, 0, 0, 0, 1, 0, 0 }, OnnxExporter.GraphAdjacency(new GraphData(features, edges, directed: true)).Data);
            Assert.Equal(new float[] { 0, 1, 1, 1, 0, 0, 1, 0, 0 }, OnnxExporter.GraphAdjacency(new GraphData(features, edges)).Data);
            Assert.Equal(new[] { 3, 3 }, OnnxExporter.GraphAdjacency(new GraphData(features, edges)).Shape);
            Assert.Equal(new float[] { 0, 1, 2 }, OnnxExporter.GraphNodeFeatures(new GraphData(features, edges)).Data);
            Assert.Throws<ArgumentException>(() => OnnxExporter.GraphAdjacency(new GraphData(features, new[] { (0, 3) })));
        }

        [Fact]
        public void Export_DeclaresTheInputsAndOutputs()
        {
            GraphNeuralNetwork network = Network(GraphLayerType.Sage, GraphReadout.Mean, true);
            var options = new OnnxExportOptions { InputName = "nodes", AdjacencyName = "edges", OutputName = "classes" };
            byte[] model = OnnxExporter.ExportGraphNeural(network, options);

            using var session = new InferenceSession(model);
            Assert.Equal(new[] { "nodes", "edges" }, session.InputNames);
            Assert.Equal(new[] { -1, Features }, session.InputMetadata["nodes"].Dimensions);
            Assert.Equal(new[] { -1, -1 }, session.InputMetadata["edges"].Dimensions);
            Assert.Equal(new[] { 1, Outputs }, session.OutputMetadata["classes"].Dimensions);

            AssertSameAsNetwork(network, model, Graph(false), options);
            Assert.Throws<ArgumentException>(() => OnnxExporter.ExportGraphNeural(network, new OnnxExportOptions { AdjacencyName = "input" }));
            Assert.Throws<NotSupportedException>(() => OnnxExporter.ExportGraphNeural(network, new OnnxExportOptions { WeightPrecision = WeightPrecision.Half }));
        }
    }
}
