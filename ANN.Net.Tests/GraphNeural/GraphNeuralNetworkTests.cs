using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.GraphNeural;
using ANN.Net.Tests.Transformers;
using Xunit;

namespace ANN.Net.Tests.GraphNeural
{
    public class GraphNeuralNetworkTests
    {
        // node 5 has no edges, 4 -> 3 is directed in the directed variant
        private static readonly (int, int)[] EDGES = { (0, 1), (1, 2), (2, 0), (2, 3), (4, 3), (1, 1), (0, 1) };

        private static GraphData Graph(Random random, int dimension = 3, bool directed = false) =>
            new GraphData(GradientChecker.RandomSequence(random, 6, dimension), EDGES, directed);

        private static GraphNeuralNetworkSettings Settings(GraphLayerType type = GraphLayerType.Convolution,
                                                           GraphReadout readout = GraphReadout.Nodes,
                                                           int layers = 2,
                                                           float dropout = 0,
                                                           OptimizerTypes optimizer = OptimizerTypes.Normal,
                                                           bool softMax = false) => new GraphNeuralNetworkSettings
        {
            InputDimension = 3,
            HiddenDimension = 4,
            LayersCount = (ushort)layers,
            OutputDimension = 2,
            LayerType = type,
            HeadsCount = 2,
            Readout = readout,
            ActivationType = ActivationTypes.HyperbolicTangens,
            OutputApplySoftMax = softMax,
            OptimizerType = optimizer,
            Dropout = dropout,
            Seed = 3
        };

        public static IEnumerable<object[]> Layers() => Enum.GetValues<GraphLayerType>().SelectMany(t => new[] { false, true }.Select(d => new object[] { t, d }));

        [Theory]
        [MemberData(nameof(Layers))]
        public void Layer_InputGradientsMatchFiniteDifferences(GraphLayerType type, bool directed)
        {
            var random = new Random(1);
            var optimizers = new List<LearningRateOptimizer>();
            IGraphLayer layer;

            // seeded weights, so that no finite-difference step of the attention crosses the kink of its LeakyReLU by chance
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(7))
            {
                layer = type switch
                {
                    GraphLayerType.Convolution => new GraphConvolutionLayer(3, 4, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers),
                    GraphLayerType.Sage => new GraphSageLayer(3, 4, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers),
                    _ => new GraphAttentionLayer(3, 4, 2, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers)
                };
            }

            GraphData graph = Graph(random, directed: directed);
            GraphStructure structure = GraphStructure.Build(graph, 3);

            GradientChecker.AssertInputGradients(x => layer.Propagate(structure, x), layer.Backpropagate, graph.NodeFeatures,
                                                 GradientChecker.RandomSequence(random, 6, 4));
        }

        [Fact]
        public void ConvolutionLayer_WeighsByTheSymmetricNormalizationWithSelfLoops()
        {
            // the path 0 - 1 - 2: with self-loops the degrees are 2, 3 and 2, and node i receives xⱼ / sqrt(dᵢ dⱼ)
            GraphConvolutionLayer layer;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(3))
            {
                layer = new GraphConvolutionLayer(1, 1, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
            }

            GraphStructure path = GraphStructure.Build(new GraphData(new Quad[3][] { new Quad[1], new Quad[1], new Quad[1] }, new[] { (0, 1), (1, 2) }), 1);
            Quad[] Response(int node)
            {
                Quad[][] inputs = Enumerable.Range(0, 3).Select(i => new Quad[] { i == node ? 1 : 0 }).ToArray();
                Quad[][] zero = Enumerable.Range(0, 3).Select(_ => new Quad[1]).ToArray();
                Quad[][] outputs = layer.Propagate(path, inputs), offsets = layer.Propagate(path, zero);
                return Enumerable.Range(0, 3).Select(i => outputs[i][0] - offsets[i][0]).ToArray();
            }

            Quad[] fromEnd = Response(0), fromMiddle = Response(1);
            Assert.Equal(0f, (float)fromEnd[2]);
            Assert.Equal(1 / Math.Sqrt(6) / (1 / 2.0), fromEnd[1] / fromEnd[0], 5);
            Assert.Equal(1 / Math.Sqrt(6) / (1 / 3.0), fromMiddle[0] / fromMiddle[1], 5);
            Assert.Equal((float)fromMiddle[0], (float)fromMiddle[2]);
        }

        [Fact]
        public void AttentionLayer_AttentionWeightGradientsMatchFiniteDifferences()
        {
            var random = new Random(2);
            var optimizers = new List<LearningRateOptimizer>();
            var layer = new GraphAttentionLayer(3, 4, 2, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers);
            GraphData graph = Graph(random);
            GraphStructure structure = GraphStructure.Build(graph, 3);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 6, 4);

            // the attention vectors are the 3rd and 4th tensors; the plain optimizer with rate 1 subtracts the gradient
            var sourceWeights = (Quad[])typeof(GraphAttentionLayer).GetField("sourceWeights", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(layer)!;
            var numeric = new double[sourceWeights.Length];
            for (int k = 0; k < sourceWeights.Length; k++)
            {
                Quad original = sourceWeights[k];
                sourceWeights[k] = original + (Quad)GradientChecker.EPSILON;
                double plus = GradientChecker.Loss(layer.Propagate(structure, graph.NodeFeatures), upstream);
                sourceWeights[k] = original - (Quad)GradientChecker.EPSILON;
                double minus = GradientChecker.Loss(layer.Propagate(structure, graph.NodeFeatures), upstream);
                sourceWeights[k] = original;
                numeric[k] = (plus - minus) / (2 * GradientChecker.EPSILON);
            }

            Quad[] before = (Quad[])sourceWeights.Clone();
            optimizers[2].LearningRate = 1;
            layer.Propagate(structure, graph.NodeFeatures);
            layer.Backpropagate(upstream);
            for (int k = 0; k < sourceWeights.Length; k++) GradientChecker.AssertClose(numeric[k], before[k] - sourceWeights[k], $"a[{k}]");
        }

        public static IEnumerable<object[]> Networks() =>
            Enum.GetValues<GraphLayerType>().SelectMany(t => Enum.GetValues<GraphReadout>().Select(r => new object[] { t, r }));

        [Theory]
        [MemberData(nameof(Networks))]
        public void Network_InputGradientsMatchFiniteDifferences(GraphLayerType type, GraphReadout readout)
        {
            var random = new Random(4);
            var network = new GraphNeuralNetwork(Settings(type, readout));
            GraphData graph = Graph(random);
            int outputs = readout == GraphReadout.Nodes ? 6 : 1;

            GradientChecker.AssertInputGradients(x => network.Propagate(new GraphData(x, graph.Edges)), network.BackpropagateGradient, graph.NodeFeatures,
                                                 GradientChecker.RandomSequence(random, outputs, 2));
        }

        [Fact]
        public void Structure_IgnoresRepeatsAndSelfLoopsAndFollowsDirections()
        {
            GraphData graph = Graph(new Random(5));
            Assert.Equal(new[] { new[] { 1, 2 }, new[] { 0, 2 }, new[] { 0, 1, 3 }, new[] { 2, 4 }, new[] { 3 }, Array.Empty<int>() },
                         GraphStructure.Build(graph, 3).Incoming);
            Assert.Equal(new[] { new[] { 2 }, new[] { 0 }, new[] { 1 }, new[] { 2, 4 }, Array.Empty<int>(), Array.Empty<int>() },
                         GraphStructure.Build(Graph(new Random(5), directed: true), 3).Incoming);

            IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(Settings());
            Assert.Throws<ArgumentException>(() => network.Propagate(new GraphData(graph.NodeFeatures, new[] { (0, 6) })));
            Assert.Throws<ArgumentException>(() => network.Propagate(new GraphData(graph.NodeFeatures, new[] { (-1, 2) })));
            Assert.Throws<ArgumentException>(() => network.Propagate(new GraphData(GradientChecker.RandomSequence(new Random(1), 3, 2), EDGES.Take(2).ToArray())));
            Assert.Throws<ArgumentException>(() => network.Propagate(new GraphData(Array.Empty<Quad[]>(), Array.Empty<(int, int)>())));
            Assert.Throws<ArgumentNullException>(() => network.Propagate(null));
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution)]
        [InlineData(GraphLayerType.Sage)]
        [InlineData(GraphLayerType.Attention)]
        public void Network_IsEquivariantToRenumberingTheNodes(GraphLayerType type)
        {
            GraphData graph = Graph(new Random(6));
            int[] order = { 3, 5, 0, 4, 1, 2 };       // node i becomes node order[i]
            var features = new Quad[6][];
            for (int i = 0; i < 6; i++) features[order[i]] = graph.NodeFeatures[i];
            var renumbered = new GraphData(features, graph.Edges.Select(e => (order[e.From], order[e.To])).ToArray());

            IGraphNeuralNetwork nodes = NetworkFactory.BuildGraphNeuralNetwork(Settings(type));
            Quad[][] expected = nodes.Propagate(graph).Select(x => (Quad[])x.Clone()).ToArray();
            Quad[][] actual = nodes.Propagate(renumbered);
            for (int i = 0; i < 6; i++)
            {
                for (int k = 0; k < 2; k++) Assert.Equal((float)expected[i][k], (float)actual[order[i]][k], 5);
            }

            IGraphNeuralNetwork pooled = NetworkFactory.BuildGraphNeuralNetwork(Settings(type, GraphReadout.Mean));
            Quad[] whole = (Quad[])pooled.Propagate(graph)[0].Clone();
            Assert.Equal(whole.Select(x => (float)x), pooled.Propagate(renumbered)[0].Select(x => (float)x), (a, b) => Math.Abs(a - b) < 1e-5);
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution, 1)]
        [InlineData(GraphLayerType.Sage, 2)]
        [InlineData(GraphLayerType.Attention, 3)]
        public void Node_SeesTheNodesUpToLayersCountEdgesAway(GraphLayerType type, int layers)
        {
            // a path 0 - 1 - 2 - 3 - 4
            var random = new Random(7);
            Quad[][] features = GradientChecker.RandomSequence(random, 5, 3);
            (int, int)[] path = { (0, 1), (1, 2), (2, 3), (3, 4) };
            IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(Settings(type, layers: layers));
            Quad[] Node0() => (Quad[])network.Propagate(new GraphData(features, path))[0].Clone();

            Quad[] before = Node0();
            features[layers + 1][0] += 1;
            Assert.Equal(before, Node0());
            features[layers][0] += 1;
            Assert.NotEqual(before, Node0());
        }

        [Fact]
        public void UnlabeledNodes_AddNoErrorAndNoGradient()
        {
            IGraphNeuralNetwork network = Trainable(NetworkFactory.BuildGraphNeuralNetwork(Settings(optimizer: OptimizerTypes.Adam)));
            GraphData graph = Graph(new Random(8));
            Quad[][] before = network.Propagate(graph).Select(x => (Quad[])x.Clone()).ToArray();

            Assert.Equal(0f, (float)network.Backpropagate(new Quad[6][]));
            Assert.Equal(before, network.Propagate(graph));

            var targets = new Quad[6][];
            targets[2] = new Quad[] { 1, 0 };
            Quad error = network.Backpropagate(targets);
            Quad expected = ((before[2][0] - 1) * (before[2][0] - 1) + before[2][1] * before[2][1]) / 2;
            Assert.Equal((float)expected, (float)error, 5);
            Assert.NotEqual(before, network.Propagate(graph));

            Assert.Throws<ArgumentException>(() => network.Backpropagate(new Quad[5][]));
            Assert.Throws<ArgumentException>(() => network.Backpropagate(Enumerable.Repeat(new Quad[3], 6).ToArray()));
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution)]
        [InlineData(GraphLayerType.Sage)]
        [InlineData(GraphLayerType.Attention)]
        public void SemiSupervisedNodeClassification_UsesTheEdges(GraphLayerType type)
        {
            // two communities of 40 nodes, dense inside and sparse between; the features hint at the community only weakly
            var random = new Random(9);
            const int count = 80;
            int[] labels = Enumerable.Range(0, count).Select(i => i < count / 2 ? 0 : 1).ToArray();
            var edges = new List<(int, int)>();
            for (int i = 0; i < count; i++)
            {
                for (int j = i + 1; j < count; j++)
                {
                    if (random.NextDouble() < (labels[i] == labels[j] ? 0.2 : 0.01)) edges.Add((i, j));
                }
            }

            Quad[][] features = Enumerable.Range(0, count).Select(i => new[]
            {
                (Quad)((labels[i] == 0 ? -0.5 : 0.5) + Gaussian(random)), (Quad)Gaussian(random), (Quad)Gaussian(random)
            }).ToArray();
            HashSet<int> labeled = Enumerable.Range(0, count).Where(i => i % 8 == 0).ToHashSet();
            Quad[][] targets = Enumerable.Range(0, count).Select(i => labeled.Contains(i) ? OneHot(labels[i]) : null).ToArray();

            double Accuracy(IReadOnlyList<(int, int)> graphEdges)
            {
                var settings = Settings(type, optimizer: OptimizerTypes.Adam, softMax: true);
                settings.HiddenDimension = 8;
                IGraphNeuralNetwork network = Trainable(NetworkFactory.BuildGraphNeuralNetwork(settings));
                var graph = new GraphData(features, graphEdges);
                for (int epoch = 0; epoch < 150; epoch++)
                {
                    network.Propagate(graph);
                    network.Backpropagate(targets);
                }

                Quad[][] outputs = network.Propagate(graph);
                return Enumerable.Range(0, count).Where(i => !labeled.Contains(i)).Average(i => (outputs[i][1] > outputs[i][0] ? 1 : 0) == labels[i] ? 1.0 : 0);
            }

            double withEdges = Accuracy(edges), withoutEdges = Accuracy(Array.Empty<(int, int)>());
            Assert.True(withEdges >= 0.9 && withEdges > withoutEdges + 0.1, $"accuracy {withEdges} with the edges, {withoutEdges} without");
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution, GraphReadout.Mean)]
        [InlineData(GraphLayerType.Sage, GraphReadout.Max)]
        [InlineData(GraphLayerType.Attention, GraphReadout.Sum)]
        public void GraphClassification_TellsRingsFromStars(GraphLayerType type, GraphReadout readout)
        {
            var random = new Random(10);
            GraphData Sample(bool ring)
            {
                int count = random.Next(5, 10);
                (int, int)[] edges = ring
                    ? Enumerable.Range(0, count).Select(i => (i, (i + 1) % count)).ToArray()
                    : Enumerable.Range(1, count - 1).Select(i => (0, i)).ToArray();
                // without features of their own, the nodes carry their degree, as is usual
                int[] degrees = new int[count];
                foreach (var (from, to) in edges)
                {
                    degrees[from]++;
                    degrees[to]++;
                }

                return new GraphData(degrees.Select(d => new Quad[] { 1, (Quad)(d / 4.0), (Quad)(random.NextDouble() * 0.1) }).ToArray(), edges);
            }

            IGraphNeuralNetwork network = Trainable(NetworkFactory.BuildGraphNeuralNetwork(Settings(type, readout, optimizer: OptimizerTypes.Adam, softMax: true)));
            for (int step = 0; step < 300; step++)
            {
                var rings = Enumerable.Range(0, 8).Select(i => i % 2 == 0).ToList();
                network.TrainBatch(rings.Select(Sample).ToList(), rings.Select(r => new[] { OneHot(r ? 1 : 0) }).ToList());
            }

            int correct = 0;
            for (int n = 0; n < 40; n++)
            {
                Quad[] output = network.Propagate(Sample(n % 2 == 0))[0];
                correct += (output[1] > output[0]) == (n % 2 == 0) ? 1 : 0;
            }

            Assert.True(correct >= 38, $"{correct} of 40 graphs right");
        }

        [Fact]
        public void TrainBatch_OfOneGraph_TrainsLikePropagateAndBackpropagate()
        {
            GraphData graph = Graph(new Random(11));
            Quad[][] targets = GradientChecker.RandomSequence(new Random(12), 6, 2);
            IGraphNeuralNetwork single = Trainable(NetworkFactory.BuildGraphNeuralNetwork(Settings(GraphLayerType.Attention, optimizer: OptimizerTypes.Adam)));
            IGraphNeuralNetwork batch = Trainable(NetworkFactory.BuildGraphNeuralNetwork(Settings(GraphLayerType.Attention, optimizer: OptimizerTypes.Adam)));
            for (int step = 0; step < 3; step++)
            {
                single.Propagate(graph);
                Assert.Equal((float)single.Backpropagate(targets), (float)batch.TrainBatch(new[] { graph }, new[] { targets }));
            }

            Assert.Equal(Bits(single, graph), Bits(batch, graph));
        }

        [Theory]
        [InlineData(GraphLayerType.Convolution, 0f, true)]
        [InlineData(GraphLayerType.Attention, 0.3f, true)]
        [InlineData(GraphLayerType.Sage, 0f, false)]
        public void ModelSerializer_ResumesExactly(GraphLayerType type, float dropout, bool optimizerState)
        {
            GraphData graph = Graph(new Random(13));
            Quad[][] targets = GradientChecker.RandomSequence(new Random(14), 6, 2);
            IGraphNeuralNetwork network = Trainable(NetworkFactory.BuildGraphNeuralNetwork(Settings(type, dropout: dropout, optimizer: OptimizerTypes.Adam)));
            void Train(IGraphNeuralNetwork n)
            {
                for (int step = 0; step < 3; step++)
                {
                    n.Propagate(graph);
                    n.Backpropagate(targets);
                }
            }

            Train(network);
            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream, new SaveOptions { OptimizerState = optimizerState });
            stream.Position = 0;
            IGraphNeuralNetwork loaded = ModelSerializer.LoadGraphNeuralNetwork(stream);
            Assert.Equal(Bits(network, graph), Bits(loaded, graph));

            Train(network);
            Train(loaded);
            if (optimizerState) Assert.Equal(Bits(network, graph), Bits(loaded, graph));
            else Assert.NotEqual(Bits(network, graph), Bits(loaded, graph));
        }

        [Fact]
        public void Settings_AreValidated()
        {
            GraphNeuralNetworkSettings Changed(Action<GraphNeuralNetworkSettings> change)
            {
                GraphNeuralNetworkSettings settings = Settings(GraphLayerType.Attention);
                change(settings);
                return settings;
            }

            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildGraphNeuralNetwork(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.HeadsCount = 3)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.LayersCount = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.HiddenDimension = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.Readout = (GraphReadout)9)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.LayerType = (GraphLayerType)9)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGraphNeuralNetwork(Changed(x => x.Dropout = -0.1f)));
        }

        private static IGraphNeuralNetwork Trainable(IGraphNeuralNetwork network)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            return network;
        }

        private static int[] Bits(IGraphNeuralNetwork network, GraphData graph)
        {
            var modal = (ITrainingMode)network;
            bool training = modal.Training;
            modal.Training = false;
            int[] bits = network.Propagate(graph).SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();
            modal.Training = training;
            return bits;
        }

        private static Quad[] OneHot(int label) => label == 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 };

        private static double Gaussian(Random random) =>
            Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
    }
}
