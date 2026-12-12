using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Matrix;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Nested networks and mixtures of experts exported by <see cref="OnnxExporter.Export(INetwork, OnnxExportOptions)"/>,
    /// with the networks of their nodes, gates and experts inlined, compute in ONNX Runtime what they compute
    /// </summary>
    public class OnnxNestedExportTests
    {
        private static IMatrixNetwork Matrix(int inputs, int outputs, int seed, bool softMax = false, bool normalize = false, ActivationTypes output = ActivationTypes.HyperbolicTangens)
        {
            var network = (MatrixNetwork)NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = seed,
                LossType = LossFunctionTypes.Squared,
                IdentityGenerator = new IncrementalGenerator(),
                OutputApplySoftMax = softMax,
                ShouldNormalize = normalize,
                MinMaxValues = normalize ? Enumerable.Range(0, inputs).Select(i => Tuple.Create<Quad, Quad>(-2 - i, 3 + i)).ToList() : null,
                InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true },
                OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = softMax ? ActivationTypes.Sigmoid : output, InitializationType = WeightInitType.Xavier }
            },
            new RecurrentLayerSettings
            {
                NeuronsCount = 5, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, InitializationType = WeightInitType.Xavier
            });

            // biases away from 0
            var random = new Random(seed);
            foreach (MatrixLayer layer in network.Layers)
            {
                for (int i = 0; i < layer.Bias.Length; i++) layer.Bias[i] = (Quad)((random.NextDouble() * 1.6) - 0.8);
            }

            return network;
        }

        private static INetwork Neurons(int inputs, int outputs, int seed) => NetworkFactory.BuildFFN(new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true },
            OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Sigmoid, InitializationType = WeightInitType.Xavier }
        },
        new RecurrentLayerSettings
        {
            NeuronsCount = 4, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.SoftSign, HasBiasNeuron = true, InitializationType = WeightInitType.Xavier
        });

        private static IConvolutionalNetwork Convolutional(int seed)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 3, InputWidth = 3, OutputDimension = 3, OutputApplySoftMax = true, Seed = seed,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new DenseLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Identity }
                }
            });
            network.Training = false;
            return network;
        }

        private static IVectorNetwork Kan(int inputs, int outputs, int seed) =>
            NetworkFactory.AsVectorNetwork(NetworkFactory.BuildKan(new KanSettings { LayerSizes = new[] { inputs, 3, outputs }, SplineInitScale = 0.5f, Seed = seed }));

        private static IMixtureOfExpertsNetwork Mixture(int inputs, int outputs, int experts, int k, int seed)
        {
            var settings = new MixtureOfExpertsSettings { Gate = Matrix(inputs, experts, seed, output: ActivationTypes.Identity), ExpertsPerInput = k };
            for (int e = 0; e < experts; e++)
            {
                settings.Experts.Add(e % 2 == 0 ? Matrix(inputs, outputs, seed + 1 + e, output: ActivationTypes.Identity) : NetworkFactory.AsVectorNetwork(Neurons(inputs, outputs, seed + 1 + e)));
            }

            return NetworkFactory.BuildMixtureOfExperts(settings);
        }

        private static float[][] Samples(int width, int count = 8, int seed = 1)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, width).Select(_ => (float)((random.NextDouble() * 4) - 2)).ToArray()).ToArray();
        }

        private static void AssertSameAsNetwork(INetwork network, int inputs, Func<Quad[], Quad[]> propagate = null)
        {
            propagate ??= network.Propagate;
            float[][] samples = Samples(inputs);
            float[][] actual = OnnxExportTests.Run(OnnxExporter.Export(network), samples);

            for (int i = 0; i < samples.Length; i++)
            {
                float[] expected = propagate(samples[i].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(expected, actual[i], "ONNX Runtime");
            }
        }

        [Fact]
        public void Nested_WithEveryExportableNodeKind_MatchesPropagate()
        {
            INestedNetwork inner = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 4,
                Nodes =
                {
                    new NestedNode(1, Matrix(4, 3, 21, normalize: true), NestedNetworkSettings.InputNode),
                    new NestedNode(2, NetworkFactory.AsVectorNetwork(Neurons(4, 3, 22)), NestedNetworkSettings.InputNode),
                    new NestedNode(3, Kan(3, 2, 23), 1, 2) { Combination = NodeCombination.Sum },
                },
                Outputs = { 3, 1 }
            });

            INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 4,
                Nodes =
                {
                    new NestedNode(1, Matrix(4, 5, 11, softMax: true), NestedNetworkSettings.InputNode),
                    new NestedNode(2, NetworkFactory.AsVectorNetwork(Neurons(9, 4, 12)), NestedNetworkSettings.InputNode, 1),
                    new NestedNode(3, inner, 2),
                    new NestedNode(4, Mixture(9, 4, 4, 2, 13), 1, 2),
                    new NestedNode(5, Convolutional(14), 3, 4, NestedNetworkSettings.InputNode, 3),
                    new NestedNode(6, Kan(9, 2, 15), 3, 2),
                    new NestedNode(7, Matrix(4, 2, 16), 4) // leads to no output: left out
                },
                Outputs = { 5, 6, NestedNetworkSettings.InputNode, 1 }
            });

            AssertSameAsNetwork(network, 4);
        }

        [Fact]
        public void VariationalAutoencoder_GivesWhatReconstructGives()
        {
            IVariationalAutoencoder network = NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = Matrix(6, 4, 31, output: ActivationTypes.Identity),
                Decoder = Matrix(2, 6, 32, output: ActivationTypes.Sigmoid),
                Seed = 3
            });

            AssertSameAsNetwork(network, 6, network.Reconstruct);
        }

        [Fact]
        public void Nested_WithANodeItCannotExport_IsRejected()
        {
            IVectorNetwork transformer = NetworkFactory.AsVectorNetwork(NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 2, ModelDimension = 4, HeadsCount = 1, FeedForwardDimension = 4, LayersCount = 1, OutputDimension = 2, MaxSequenceLength = 3, Seed = 1
            }), 2);
            INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 4,
                Nodes = { new NestedNode(1, Matrix(4, 4, 1), NestedNetworkSettings.InputNode), new NestedNode(2, transformer, 1) },
                Outputs = { 2 }
            });

            var exception = Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(network));
            Assert.Contains("Node 2", exception.Message, StringComparison.Ordinal);

            IHopfieldLayer hopfield = NetworkFactory.BuildHopfieldLayer(new HopfieldLayerSettings { InputSize = 4, MemorySize = 3, OutputSize = 4 });
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 4, Nodes = { new NestedNode(1, hopfield, NestedNetworkSettings.InputNode) }, Outputs = { 1 }
            })));
        }

        [Theory]
        [InlineData(4, 1)]
        [InlineData(4, 2)]
        [InlineData(4, 3)]
        [InlineData(4, 4)]
        [InlineData(1, 1)]
        [InlineData(5, 2)]
        public void MixtureOfExperts_MatchesPropagate(int experts, int k)
        {
            IMixtureOfExpertsNetwork network = Mixture(3, 2, experts, k, 40 + experts + k);

            AssertSameAsNetwork(network, 3);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void MixtureOfExperts_OnATie_ChoosesTheLowerIndexes(int k)
        {
            // a gate of zero weights gives every expert the same probability
            var gate = (MatrixNetwork)Matrix(3, 4, 50, output: ActivationTypes.Identity);
            foreach (MatrixLayer layer in gate.Layers)
            {
                Array.Clear(layer.Weights);
                Array.Clear(layer.Bias);
            }

            var settings = new MixtureOfExpertsSettings { Gate = gate, ExpertsPerInput = k };
            for (int e = 0; e < 4; e++) settings.Experts.Add(Matrix(3, 2, 51 + e, output: ActivationTypes.Identity));
            IMixtureOfExpertsNetwork network = NetworkFactory.BuildMixtureOfExperts(settings);

            AssertSameAsNetwork(network, 3);
            Assert.Equal(Enumerable.Range(0, k), network.LastExperts);
        }

        [Fact]
        public void MixtureOfExperts_OfConvolutionalExpertsInsideANestedNetwork_MatchesPropagate()
        {
            var settings = new MixtureOfExpertsSettings { Gate = Kan(18, 3, 60), ExpertsPerInput = 2 };
            for (int e = 0; e < 3; e++) settings.Experts.Add(Convolutional(61 + e));
            INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 18,
                Nodes = { new NestedNode(1, NetworkFactory.BuildMixtureOfExperts(settings), NestedNetworkSettings.InputNode), new NestedNode(2, Matrix(3, 2, 64), 1) },
                Outputs = { 2 }
            });

            AssertSameAsNetwork(network, 18);
        }
    }
}
