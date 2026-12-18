using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.FineTuning
{
    /// <summary>
    /// Networks, data and snapshots shared by the fine-tuning tests
    /// </summary>
    internal static class FineTuningHelpers
    {
        public static float[] Values(INetworkTensor tensor) => NetworkTensor.Unwrap(tensor).Values().ToArray().Select(x => (float)x).ToArray();

        public static Dictionary<string, float[]> Snapshot(IFreezableNetwork network) => network.Tensors.ToDictionary(x => x.Name, Values);

        public static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        /// <summary>
        /// The names of the tensors whose values differ between two snapshots
        /// </summary>
        public static HashSet<string> Changed(Dictionary<string, float[]> before, Dictionary<string, float[]> after) =>
            before.Keys.Where(x => !after.TryGetValue(x, out float[] values) || !values.SequenceEqual(before[x])).ToHashSet();

        public static void AssertClose(Quad[][] expected, Quad[][] actual, double tolerance)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int t = 0; t < expected.Length; t++)
            {
                Assert.Equal(expected[t].Length, actual[t].Length);
                for (int i = 0; i < expected[t].Length; i++)
                {
                    Assert.True(Math.Abs(expected[t][i] - actual[t][i]) <= tolerance, $"[{t}][{i}]: {(float)expected[t][i]} vs {(float)actual[t][i]}");
                }
            }
        }

        public static Quad[][] Vectors(int count, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        public static IMatrixNetwork BuildMatrix(OptimizerTypes optimizer = OptimizerTypes.Adam, int seed = 1, int inputs = 4, int outputs = 2) => NetworkFactory.BuildMatrixFFN(new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Sigmoid, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier }
        },
        new RecurrentLayerSettings
        {
            NeuronsCount = 7, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
        });

        /// <summary>
        /// Convolution, batch normalization, a residual block, pooling, a hidden dense layer and the dense head
        /// </summary>
        public static IConvolutionalNetwork BuildConvolutional(int seed = 2, OptimizerTypes optimizer = OptimizerTypes.Adam) => NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
        {
            InputChannels = 2, InputHeight = 6, InputWidth = 6, OutputDimension = 3, OutputApplySoftMax = true, Seed = seed, OptimizerType = optimizer,
            Layers =
            {
                new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, UseBias = false, ActivationType = ActivationTypes.Identity },
                new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                new ResidualBlockSettings { Filters = 4 },
                new GlobalAveragePoolingLayerSettings(),
                new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
            }
        });

        public static Quad[][] OneHot(int count, int classes, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ =>
            {
                int c = random.Next(classes);
                return Enumerable.Range(0, classes).Select(i => (Quad)(i == c ? 1 : 0)).ToArray();
            }).ToArray();
        }

        public static TransformerSettings Transformer(AttentionSettings attention = null, FeedForwardType feedForward = FeedForwardType.Matrix, bool causal = true,
                                                      NormalizationType normalization = NormalizationType.LayerNorm) => new TransformerSettings
        {
            InputDimension = 5,
            ModelDimension = 8,
            HeadsCount = 4,
            FeedForwardDimension = 12,
            LayersCount = 2,
            OutputDimension = 4,
            MaxSequenceLength = 9,
            UseCausalMask = causal,
            Attention = attention,
            Normalization = normalization,
            FeedForwardType = feedForward,
            ExpertsCount = 3,
            ExpertsPerToken = 2,
            FeedForwardActivationType = feedForward == FeedForwardType.Gated ? ActivationTypes.SWISH : ActivationTypes.HyperbolicTangens,
            OptimizerType = OptimizerTypes.Adam,
            Seed = 8
        };

        public static ISequenceNetwork BuildTransformer(TransformerSettings settings, float rate = 0.01f)
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(settings);
            Rate(network.Optimizers, rate);
            return network;
        }

        public static EncoderDecoderSettings EncoderDecoder(FeedForwardType feedForward = FeedForwardType.Matrix) => new EncoderDecoderSettings
        {
            SourceDimension = 5,
            DecoderInputDimension = 4,
            ModelDimension = 6,
            HeadsCount = 2,
            FeedForwardDimension = 8,
            EncoderLayersCount = 2,
            DecoderLayersCount = 2,
            OutputDimension = 3,
            MaxSourceLength = 7,
            MaxTargetLength = 6,
            FeedForwardActivationType = ActivationTypes.HyperbolicTangens,
            FeedForwardType = feedForward,
            ExpertsCount = 3,
            ExpertsPerToken = 2,
            OptimizerType = OptimizerTypes.Adam,
            Seed = 5
        };

        public static List<Quad[][]> Sequences(int count, int length, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Transformers.GradientChecker.RandomSequence(random, length, size)).ToList();
        }
    }
}
