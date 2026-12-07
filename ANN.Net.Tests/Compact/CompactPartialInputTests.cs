using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Compact
{
    /// <summary>
    /// Compact graph networks with only some inputs (<see cref="ICompactPartialInputNetwork"/>) compute what the network
    /// they were made from computes with the same inputs missing
    /// </summary>
    public class CompactPartialInputTests
    {
        private const int Inputs = 4;

        private static NetworkSettings Settings() => new NetworkSettings
        {
            Seed = 6,
            LossType = LossFunctionTypes.Squared,
            IdentityGenerator = new IncrementalGenerator(),
            ShouldNormalize = true,
            MinMaxValues = Enumerable.Range(0, Inputs).Select(i => Tuple.Create<Quad, Quad>(-2 - i, 3 + i)).ToList(),
            InputSettings = new InputLayerSettings { NeuronsCount = Inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Sigmoid },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Sigmoid, InitializationType = WeightInitType.Xavier }
        };

        private static RecurrentLayerSettings Hidden() => new RecurrentLayerSettings
        {
            NeuronsCount = 6, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, InitializationType = WeightInitType.Xavier
        };

        private static IGraphNetwork Graph() => NetworkFactory.BuildGraph(GraphSettings());

        private static GraphNetworkSettings GraphSettings() => new GraphNetworkSettings
        {
            Nodes =
            {
                new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.INPUT), new GraphNode(2, NodeType.INPUT), new GraphNode(3, NodeType.INPUT),
                new GraphNode(4, NodeType.BIAS), new GraphNode(5, NodeType.HIDDEN), new GraphNode(6, NodeType.HIDDEN), new GraphNode(7, NodeType.OUTPUT)
            },
            Connections =
            {
                new GraphConnection(0, 0, 5, 0.8f), new GraphConnection(1, 1, 5, -1.2f), new GraphConnection(2, 2, 6, 0.6f), new GraphConnection(3, 3, 6, 1.4f),
                new GraphConnection(4, 1, 7, 0.9f), new GraphConnection(5, 5, 6, -0.7f), new GraphConnection(6, 5, 7, 1.1f), new GraphConnection(7, 6, 7, -0.5f),
                new GraphConnection(8, 4, 5, 0.2f), new GraphConnection(9, 4, 7, -0.3f)
            },
            InputActivationType = ActivationTypes.Sigmoid,
            HiddenActivationType = ActivationTypes.HyperbolicTangens,
            OutputActivationType = ActivationTypes.Sigmoid
        };

        public static TheoryData<string> Kinds() => new TheoryData<string> { "neurons", "matrix", "graph" };

        private static INetwork Network(string kind) => kind switch
        {
            "neurons" => NetworkFactory.BuildFFN(Settings(), Hidden()),
            "matrix" => NetworkFactory.BuildMatrixFFN(Settings(), Hidden()),
            _ => Graph(),
        };

        private static readonly Quad?[][] Masks =
        {
            new Quad?[] { 0.7f, null, -1.5f, null },
            new Quad?[] { null, 2.2f, null, null },
            new Quad?[] { null, null, null, null },
            new Quad?[] { 0.3f, -0.4f, 1.1f, 2.6f },
        };

        private static void Close(Quad[] expected, Quad[] actual, double tolerance)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"Output {i}: {expected[i]} vs {actual[i]}");
        }

        [Theory]
        [MemberData(nameof(Kinds))]
        public void Compact_ComputesWhatTheNetworkComputes_WithTheSameInputsMissing(string kind)
        {
            INetwork network = Network(kind);
            ICompactNetwork compact = NetworkCompactor.Compact(network);
            Assert.IsAssignableFrom<ICompactPartialInputNetwork>(compact);

            foreach (Quad?[] mask in Masks) Close(network.PropagatePartial(mask), compact.PropagatePartial(mask), 1e-5);
            Quad[] defaults = { 0.5f, -1, 2, 0.25f };
            Close(network.PropagatePartial(Masks[0], defaults), compact.PropagatePartial(Masks[0], defaults), 1e-5);
            Close(network.PropagatePartial(Masks[1]), compact.PropagatePartial(new Dictionary<int, Quad> { [1] = 2.2f }), 1e-5);
        }

        /// <summary>
        /// Identity inputs need no activation, so the compact network copies the normalized inputs straight into its
        /// columns; a missing input must still be 0 there, whatever value the span holds for it
        /// </summary>
        [Fact]
        public void IdentityInputs_StaySilentToo()
        {
            NetworkSettings settings = Settings();
            settings.InputSettings.ActivationType = ActivationTypes.Identity;
            INetwork network = NetworkFactory.BuildMatrixFFN(settings, Hidden());
            var compact = (ICompactPartialInputNetwork)NetworkCompactor.Compact(network);

            foreach (Quad?[] mask in Masks) Close(network.PropagatePartial(mask), compact.PropagatePartial(mask), 1e-5);

            var outputs = new float[compact.OutputCount];
            compact.PropagatePartial(new[] { 0.7f, float.NaN, -1.5f, float.NaN }, new[] { true, false, true, false }, outputs);
            Close(network.PropagatePartial(Masks[0]), outputs.Select(x => (Quad)x).ToArray(), 1e-5);
        }

        [Fact]
        public void CompactGraph_FromSettings_SupportsPartialInputs()
        {
            ICompactNetwork compact = NetworkCompactor.CompactGraph(GraphSettings());
            IGraphNetwork graph = Graph();
            foreach (Quad?[] mask in Masks) Close(graph.PropagatePartial(mask), compact.PropagatePartial(mask), 1e-5);
        }

        [Fact]
        public void SpanAndBatch_GiveTheSameOutputs_AndIgnoreTheValuesOfMissingInputs()
        {
            var compact = (ICompactPartialInputNetwork)NetworkCompactor.Compact(Network("matrix"));
            var random = new Random(1);
            var inputs = new List<float[]>();
            var present = new List<bool[]>();
            for (int s = 0; s < 75; s++)
            {
                bool[] flags = Enumerable.Range(0, Inputs).Select(_ => random.Next(3) > 0).ToArray();
                // the values of missing inputs are nonsense and must not matter
                inputs.Add(Enumerable.Range(0, Inputs).Select(i => flags[i] ? (float)((random.NextDouble() * 4) - 2) : float.NaN).ToArray());
                present.Add(flags);
            }

            float[][] batch = compact.PropagatePartialBatch(inputs, present);
            var outputs = new float[compact.OutputCount];
            for (int s = 0; s < inputs.Count; s++)
            {
                Quad?[] values = inputs[s].Select((v, i) => present[s][i] ? (Quad?)v : null).ToArray();
                float[] expected = compact.PropagatePartial(values).Select(x => (float)x).ToArray();

                compact.PropagatePartial(inputs[s], present[s], outputs);
                Assert.Equal(expected, outputs);
                Assert.Equal(expected, batch[s]);
                Assert.All(expected, x => Assert.True(float.IsFinite(x)));
            }

            // with every input present, partial and full propagation are the same
            float[] all = { 0.1f, 0.2f, -0.3f, 1.4f };
            compact.PropagatePartial(all, new[] { true, true, true, true }, outputs);
            Assert.Equal(compact.Propagate(all.Select(x => (Quad)x).ToArray()).Select(x => (float)x), outputs);
        }

        [Fact]
        public void LowerPrecision_SavedAndPruned_CompactNetworksSupportPartialInputs()
        {
            INetwork network = Network("matrix");
            foreach ((WeightPrecision precision, double tolerance) in new[] { (WeightPrecision.Half, 5e-3), (WeightPrecision.Int8, 5e-2) })
            {
                ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
                using var stream = new MemoryStream();
                CompactNetworkSerializer.Save(compact, stream);
                stream.Position = 0;
                ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);
                foreach (Quad?[] mask in Masks)
                {
                    Close(network.PropagatePartial(mask), compact.PropagatePartial(mask), tolerance);
                    Close(compact.PropagatePartial(mask), loaded.PropagatePartial(mask), 0);
                }
            }

            // pruned with an absolute threshold: a missing input is the same as removing its weights before compacting
            var reference = (Matrix.MatrixNetwork)Network("matrix");
            int width = reference.Layers[0].Outputs;
            foreach (int input in new[] { 1, 3 }) Array.Clear(reference.Layers[0].Weights, input * width, width);
            var options = new CompactOptions { PruneThreshold = 0.3f };
            Close(NetworkCompactor.Compact(reference, options).Propagate(0.7f, 55, -1.5f, -9),
                  NetworkCompactor.Compact(network, options).PropagatePartial(Masks[0]), 1e-5);
        }

        [Fact]
        public void InvalidInputs_AndNetworksWithoutPartialInputs_AreRejected()
        {
            var compact = (ICompactPartialInputNetwork)NetworkCompactor.Compact(Network("neurons"));
            Assert.Throws<ArgumentException>(() => compact.PropagatePartial(new Quad?[3]));
            Assert.Throws<ArgumentOutOfRangeException>(() => compact.PropagatePartial(new Dictionary<int, Quad> { [Inputs] = 1 }));
            Assert.Throws<ArgumentException>(() => compact.PropagatePartial(new float[Inputs], new bool[3], new float[3]));
            Assert.Throws<ArgumentException>(() => compact.PropagatePartialBatch(new[] { new float[Inputs] }, new[] { new bool[2] }));
            Assert.Throws<ArgumentException>(() => compact.PropagatePartialBatch(new[] { new float[Inputs] }, Array.Empty<bool[]>()));

            ICompactNetwork convolutional = NetworkCompactor.Compact(NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputHeight = 2, InputWidth = 2, OutputDimension = 1 }));
            Assert.Throws<NotSupportedException>(() => convolutional.PropagatePartial(new Quad?[4]));
        }
    }
}
