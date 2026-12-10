using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Optimizers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Training with rounded weights and full-precision master copies
    /// </summary>
    public class QuantizationAwareTrainingTests
    {
        private static IMatrixNetwork Matrix(OptimizerTypes optimizer = OptimizerTypes.Adam, int seed = 1) => NetworkFactory.BuildMatrixFFN(new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            InputSettings = new InputLayerSettings { NeuronsCount = 4, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier }
        },
        new RecurrentLayerSettings
        {
            NeuronsCount = 9, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
        });

        private static Quad[][] Inputs(int count, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static Quad[][] Targets(Quad[][] inputs) => inputs.Select(x => new Quad[] { x[0] * x[1] > 0 ? 0.9f : 0.1f, x[^1] > 0 ? 0.8f : 0.2f }).ToArray();

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        private static List<ArrayOptimizer> Tensors(IEnumerable<LearningRateOptimizer> optimizers) =>
            optimizers.OfType<ArrayOptimizer>().Where(x => x.CanQuantize).ToList();

        private static float[][] Snapshot(IEnumerable<LearningRateOptimizer> optimizers) =>
            optimizers.OfType<ArrayOptimizer>().Select(x => x.CanQuantize ? x.QuantizedValues.ToArray().Select(v => (float)v).ToArray() : null).ToArray();

        private static bool IsRounded(float value, float scale, QuantizationFormat format) => format switch
        {
            QuantizationFormat.Half => value == (float)(Half)value,
            QuantizationFormat.BFloat16 => (BitConverter.SingleToUInt32Bits(value) & 0xFFFF) == 0,
            _ => Math.Abs((value / scale) - MathF.Round(value / scale)) < 1e-3 && Math.Abs(value / scale) <= 127.001f
        };

        /// <summary>
        /// Every weight of every rounded tensor is a value of the format; for int8 a multiple of its channel's scale, with
        /// the largest weight of the channel at ±127
        /// </summary>
        private static void AssertRounded(IEnumerable<LearningRateOptimizer> optimizers, QuantizationFormat format)
        {
            foreach (ArrayOptimizer tensor in Tensors(optimizers))
            {
                float[] values = tensor.QuantizedValues.ToArray().Select(v => (float)v).ToArray();
                var max = new float[tensor.QuantizationChannels];
                for (int k = 0; k < values.Length; k++)
                {
                    int channel = (k / tensor.QuantizationStride) % tensor.QuantizationChannels;
                    max[channel] = Math.Max(max[channel], Math.Abs(values[k]));
                }

                for (int k = 0; k < values.Length; k++)
                {
                    float scale = max[(k / tensor.QuantizationStride) % tensor.QuantizationChannels] / 127;
                    Assert.True(scale == 0 || IsRounded(values[k], scale, format), $"{values[k]} is no {format} value (scale {scale})");
                }
            }
        }

        [Theory]
        [InlineData(1f, 1f)]
        [InlineData(1f + (1f / 256), 1f)]                       // a tie goes to the even mantissa
        [InlineData(1f + (3f / 256), 1f + (1f / 64))]           // here the even one is above
        [InlineData(1f + (1f / 256) + (1f / 65536), 1f + (1f / 128))]
        [InlineData(-2.5f, -2.5f)]
        [InlineData(float.MaxValue, float.PositiveInfinity)]
        [InlineData(float.NegativeInfinity, float.NegativeInfinity)]
        public void BFloat16_RoundsToNearestEven(float value, float expected)
        {
            Assert.Equal(expected, LowPrecision.ToBFloat16(value));
        }

        [Fact]
        public void BFloat16_KeepsNaN()
        {
            Assert.True(float.IsNaN(LowPrecision.ToBFloat16(float.NaN)));
        }

        [Theory]
        [InlineData(QuantizationFormat.Half)]
        [InlineData(QuantizationFormat.BFloat16)]
        [InlineData(QuantizationFormat.Int8)]
        public void Enable_RoundsTheWeightsButNotTheBiases(QuantizationFormat format)
        {
            IMatrixNetwork network = Matrix();
            float[][] before = Snapshot(network.Optimizers);
            List<float[]> biases = network.Optimizers.OfType<ArrayOptimizer>().Where(x => !x.CanQuantize).Select(x => x.Length).Select(n => new float[n]).ToList();

            Assert.Equal(3, QuantizationAwareTraining.Enable(network.Optimizers, format));
            Assert.Equal(format, QuantizationAwareTraining.FormatOf(network.Optimizers));
            AssertRounded(network.Optimizers, format);

            float[][] after = Snapshot(network.Optimizers);
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != null && !before[i].SequenceEqual(after[i]));
            Assert.Equal(3, network.Optimizers.OfType<ArrayOptimizer>().Count(x => !x.CanQuantize));
            Assert.NotEmpty(biases);
        }

        [Fact]
        public void Disable_KeepsTheRoundedWeightsOrRestoresTheMasterCopies()
        {
            IMatrixNetwork network = Matrix();
            float[][] original = Snapshot(network.Optimizers);

            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
            float[][] int8 = Snapshot(network.Optimizers);

            // another format rounds the same master copies
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Half);
            float[][] half = Snapshot(network.Optimizers);
            for (int t = 0; t < original.Length; t++)
            {
                if (original[t] != null) Assert.Equal(original[t].Select(x => (float)(Half)x), half[t]);
            }

            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
            Assert.Equal(int8, Snapshot(network.Optimizers));

            QuantizationAwareTraining.Disable(network.Optimizers);
            Assert.Equal(QuantizationFormat.None, QuantizationAwareTraining.FormatOf(network.Optimizers));
            Assert.Equal(int8, Snapshot(network.Optimizers));

            IMatrixNetwork restored = Matrix();
            QuantizationAwareTraining.Enable(restored.Optimizers, QuantizationFormat.BFloat16);
            QuantizationAwareTraining.Disable(restored.Optimizers, keepQuantized: false);
            Assert.Equal(original, Snapshot(restored.Optimizers));
        }

        /// <summary>
        /// The gradient at the rounded weights moves the master copies: a network that starts from the rounded weights
        /// without quantization takes exactly the same step
        /// </summary>
        [Fact]
        public void Step_AppliesTheGradientAtTheRoundedWeightsToTheMasterCopies()
        {
            IMatrixNetwork quantized = Matrix(OptimizerTypes.Normal);
            IMatrixNetwork plain = Matrix(OptimizerTypes.Normal);
            float[][] master = Snapshot(quantized.Optimizers);
            QuantizationAwareTraining.Enable(quantized.Optimizers, QuantizationFormat.Int8);
            QuantizationAwareTraining.Enable(plain.Optimizers, QuantizationFormat.Int8);
            QuantizationAwareTraining.Disable(plain.Optimizers);
            float[][] rounded = Snapshot(plain.Optimizers);
            Rate(quantized.Optimizers, 0.05f);
            Rate(plain.Optimizers, 0.05f);

            Quad[][] inputs = Inputs(1, 4, 5);
            Quad[][] targets = Targets(inputs);
            Assert.Equal(quantized.Propagate(inputs[0]), plain.Propagate(inputs[0]));
            quantized.Backpropagate(targets[0]);
            plain.Backpropagate(targets[0]);

            QuantizationAwareTraining.Disable(quantized.Optimizers, keepQuantized: false);
            float[][] stepped = Snapshot(quantized.Optimizers), expected = Snapshot(plain.Optimizers);
            bool moved = false;
            for (int t = 0; t < master.Length; t++)
            {
                if (master[t] == null) continue;
                for (int i = 0; i < master[t].Length; i++)
                {
                    // master + step = rounded + step + (master - rounded)
                    Assert.Equal(expected[t][i] + (master[t][i] - rounded[t][i]), stepped[t][i], 5);
                    moved |= expected[t][i] != rounded[t][i];
                }
            }

            Assert.True(moved);
        }

        [Fact]
        public void StepsSmallerThanTheRounding_AddUpInTheMasterCopies()
        {
            IMatrixNetwork network = Matrix(OptimizerTypes.Normal, seed: 2);
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Half);
            float[][] rounded = Snapshot(network.Optimizers);
            Rate(network.Optimizers, 1e-6f);

            Quad[][] inputs = Inputs(1, 4, 6);
            network.Propagate(inputs[0]);
            network.Backpropagate(Targets(inputs)[0]);
            float[][] afterOne = Snapshot(network.Optimizers);
            int changed = Enumerable.Range(0, rounded.Length).Where(t => rounded[t] != null).Sum(t => rounded[t].Zip(afterOne[t]).Count(p => p.First != p.Second));
            Assert.True(changed <= 1, $"{changed} weights changed with steps far below the rounding");

            Rate(network.Optimizers, 0.05f);
            for (int step = 0; step < 20; step++)
            {
                network.Propagate(inputs[0]);
                network.Backpropagate(Targets(inputs)[0]);
            }

            AssertRounded(network.Optimizers, QuantizationFormat.Half);
            Assert.NotEqual(rounded, Snapshot(network.Optimizers));
        }

        [Theory]
        [InlineData(QuantizationFormat.Int8, WeightPrecision.Int8)]
        [InlineData(QuantizationFormat.Half, WeightPrecision.Half)]
        public void TrainedMatrixNetwork_ComputesTheSameAsItsCompactForm(QuantizationFormat format, WeightPrecision precision)
        {
            IMatrixNetwork network = Matrix();
            Rate(network.Optimizers, 0.01f);
            QuantizationAwareTraining.Enable(network.Optimizers, format);

            Quad[][] inputs = Inputs(32, 4, 7);
            Quad[][] targets = Targets(inputs);
            Quad first = network.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 4 });
            Quad last = first;
            for (int step = 0; step < 150; step++) last = network.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 4 });
            Assert.True(last < first / 2, $"loss went from {first} to {last}");
            AssertRounded(network.Optimizers, format);

            ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
            foreach (Quad[] input in Inputs(10, 4, 8))
            {
                float[] expected = network.Propagate(input).Select(x => (float)x).ToArray();
                float[] actual = compact.Propagate(input).Select(x => (float)x).ToArray();
                for (int j = 0; j < expected.Length; j++) Assert.Equal(expected[j], actual[j], 5);
            }
        }

        [Fact]
        public void BatchTraining_DoesNotDependOnTheThreads()
        {
            float[][] Train(int threads)
            {
                IMatrixNetwork network = Matrix();
                QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
                Quad[][] inputs = Inputs(24, 4, 9);
                for (int step = 0; step < 5; step++) network.TrainBatch(inputs, Targets(inputs), new BatchOptions { ChunkSize = 3, MaxDegreeOfParallelism = threads });
                return Snapshot(network.Optimizers);
            }

            Assert.Equal(Train(1), Train(4));
        }

        [Fact]
        public void ConvolutionalNetwork_ComputesTheSameAsItsInt8CompactForm()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 6, InputWidth = 6, OutputDimension = 3, OutputApplySoftMax = true, Seed = 2, OptimizerType = OptimizerTypes.Adam,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.RELU },
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, Groups = 2, ActivationType = ActivationTypes.RELU },
                    new TransposedConvolutionLayerSettings { Filters = 3, KernelHeight = 2, KernelWidth = 2, Stride = 2, ActivationType = ActivationTypes.HyperbolicTangens },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            });
            Rate(network.Optimizers, 0.01f);
            Assert.Equal(5, QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8));   // with the output layer

            Quad[][] inputs = Inputs(8, 72, 10);
            Quad[][] targets = inputs.Select((_, i) => Enumerable.Range(0, 3).Select(j => (Quad)(j == i % 3 ? 1 : 0)).ToArray()).ToArray();
            for (int step = 0; step < 10; step++) network.TrainBatch(inputs, targets);
            AssertRounded(network.Optimizers, QuantizationFormat.Int8);

            ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = WeightPrecision.Int8 });
            foreach (Quad[] input in inputs)
            {
                float[] expected = network.Propagate(input).Select(x => (float)x).ToArray();
                float[] actual = compact.Propagate(input).Select(x => (float)x).ToArray();
                for (int j = 0; j < expected.Length; j++) Assert.Equal(expected[j], actual[j], 5);
            }
        }

        [Fact]
        public void Transformer_ComputesTheSameAsItsInt8CompactForm()
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 2, OutputDimension = 4,
                MaxSequenceLength = 6, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Seed = 3
            });
            Rate(network.Optimizers, 0.01f);
            Assert.True(QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8) >= 10);

            Quad[][][] sequences = Enumerable.Range(0, 4).Select(i => Inputs(5, 4, 20 + i)).ToArray();
            Quad[][][] targets = sequences.Select(s => s.Select(x => Enumerable.Range(0, 4).Select(j => (Quad)(x[j] > 0 ? 0.25f : 0)).ToArray()).ToArray()).ToArray();
            for (int step = 0; step < 5; step++) network.TrainBatch(sequences, targets);
            AssertRounded(network.Optimizers, QuantizationFormat.Int8);

            ICompactSequenceNetwork compact = NetworkCompactor.CompactSequence(network, new CompactOptions { Precision = WeightPrecision.Int8 });
            foreach (Quad[][] sequence in sequences)
            {
                Quad[][] expected = network.Propagate(sequence), actual = compact.Propagate(sequence);
                for (int t = 0; t < expected.Length; t++)
                {
                    for (int j = 0; j < expected[t].Length; j++) Assert.Equal((float)expected[t][j], (float)actual[t][j], 5);
                }
            }
        }

        public static IEnumerable<object[]> OtherNetworks()
        {
            yield return new object[] { "recurrent", (Func<(IEnumerable<LearningRateOptimizer>, Action)>)(() =>
            {
                IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 5, LayersCount = 2, OutputDimension = 2, CellType = NeuronType.LSTM, OptimizerType = OptimizerTypes.Adam, Seed = 3
                });
                Quad[][] sequence = Inputs(4, 3, 30);
                return (network.Optimizers, () => network.TrainBatch(new[] { sequence }, new[] { sequence.Select(x => new[] { x[0], x[1] }).ToArray() }));
            }) };
            yield return new object[] { "graph neural network", (Func<(IEnumerable<LearningRateOptimizer>, Action)>)(() =>
            {
                IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Attention, HeadsCount = 2,
                    OptimizerType = OptimizerTypes.Adam, Seed = 4
                });
                var graph = new GraphData(Inputs(4, 3, 31), new[] { (0, 1), (1, 2), (2, 3) });
                return (network.Optimizers, () => network.TrainBatch(new[] { graph }, new[] { Inputs(4, 2, 32) }));
            }) };
            yield return new object[] { "encoder-decoder", (Func<(IEnumerable<LearningRateOptimizer>, Action)>)(() =>
            {
                IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
                {
                    SourceDimension = 3, DecoderInputDimension = 3, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, EncoderLayersCount = 1,
                    DecoderLayersCount = 1, OutputDimension = 3, MaxSourceLength = 5, MaxTargetLength = 5, OptimizerType = OptimizerTypes.Adam, Seed = 5
                });
                Quad[][] source = Inputs(4, 3, 33), decoder = Inputs(3, 3, 34);
                return (network.Optimizers, () => network.TrainBatch(new[] { source }, new[] { decoder }, new[] { Inputs(3, 3, 35) }));
            }) };
            yield return new object[] { "word2vec", (Func<(IEnumerable<LearningRateOptimizer>, Action)>)(() =>
            {
                IEmbeddingNetwork network = NetworkFactory.BuildWord2Vec(new Word2VecSettings { VocabularySize = 6, EmbeddingDimension = 4, WindowSize = 2, Seed = 6 });
                return (network.Optimizers, () => network.Train(new[] { new[] { 0, 1, 2, 3, 4, 5, 0, 2, 4 } }));
            }) };
        }

        [Theory]
        [MemberData(nameof(OtherNetworks))]
        public void OtherNetworks_TrainWithRoundedWeights(string label, object create)
        {
            (IEnumerable<LearningRateOptimizer> optimizers, Action train) = ((Func<(IEnumerable<LearningRateOptimizer>, Action)>)create)();
            float[][] before = Snapshot(optimizers);

            Assert.True(QuantizationAwareTraining.Enable(optimizers, QuantizationFormat.Half) > 0, label);
            for (int step = 0; step < 3; step++) train();

            AssertRounded(optimizers, QuantizationFormat.Half);
            Assert.NotEqual(before, Snapshot(optimizers));
            Assert.Equal(QuantizationFormat.Half, QuantizationAwareTraining.FormatOf(optimizers));
        }

        [Fact]
        public void Enable_RejectsWhatItCannotRound()
        {
            IMatrixNetwork network = Matrix();
            Assert.Throws<ArgumentNullException>(() => QuantizationAwareTraining.Enable(null, QuantizationFormat.Half));
            Assert.Throws<ArgumentOutOfRangeException>(() => QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.None));
            Assert.Throws<ArgumentOutOfRangeException>(() => QuantizationAwareTraining.Enable(network.Optimizers, (QuantizationFormat)9));

            // optimizers of values that stay in full precision, as biases or those of neuron-graph networks
            Assert.Throws<NotSupportedException>(() => QuantizationAwareTraining.Enable(new List<LearningRateOptimizer>(), QuantizationFormat.Half));
            Assert.Throws<NotSupportedException>(() => QuantizationAwareTraining.Enable(new LearningRateOptimizer[] { new ArrayOptimizer(OptimizerTypes.Adam, 3) }, QuantizationFormat.Int8));
        }
    }
}
