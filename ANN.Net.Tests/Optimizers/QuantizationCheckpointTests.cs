using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Optimizers;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// The master weights of quantization-aware training are saved with the optimizer state, so a loaded network trains
    /// on exactly as the saved one does
    /// </summary>
    public class QuantizationCheckpointTests
    {
        private static Quad[][] Inputs(int count, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        private static int[] Bits(IEnumerable<LearningRateOptimizer> optimizers) =>
            optimizers.OfType<ArrayOptimizer>().Where(x => x.CanQuantize).SelectMany(x => x.QuantizedValues.ToArray()).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static int[] Masters(IEnumerable<LearningRateOptimizer> optimizers) =>
            optimizers.OfType<ArrayOptimizer>().Where(x => x.CanQuantize).SelectMany(x => x.MasterValues ?? Array.Empty<float>()).Select(BitConverter.SingleToInt32Bits).ToArray();

        private static T RoundTrip<T>(Action<Stream> save, Func<Stream, T> load)
        {
            using var stream = new MemoryStream();
            save(stream);
            stream.Position = 0;
            return load(stream);
        }

        private static void AssertResumes(IEnumerable<LearningRateOptimizer> original, IEnumerable<LearningRateOptimizer> loaded, QuantizationFormat format,
                                          Action trainOriginal, Action trainLoaded)
        {
            Assert.Equal(format, QuantizationAwareTraining.FormatOf(loaded));
            Assert.Equal(Bits(original), Bits(loaded));
            Assert.Equal(Masters(original), Masters(loaded));
            Assert.NotEqual(Bits(original), Masters(original));

            for (int step = 0; step < 3; step++)
            {
                trainOriginal();
                trainLoaded();
            }

            Assert.Equal(Bits(original), Bits(loaded));
            Assert.Equal(Masters(original), Masters(loaded));
        }

        [Theory]
        [InlineData(QuantizationFormat.Int8)]
        [InlineData(QuantizationFormat.Half)]
        [InlineData(QuantizationFormat.BFloat16)]
        public void MatrixNetwork_ResumesFromTheMasterWeights(QuantizationFormat format)
        {
            IMatrixNetwork Build() => NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = 1, IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = 4, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Adam }
            }, new RecurrentLayerSettings
            {
                NeuronsCount = 6, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam
            });

            IMatrixNetwork network = Build();
            Rate(network.Optimizers, 0.01f);
            QuantizationAwareTraining.Enable(network.Optimizers, format);
            Quad[][] inputs = Inputs(6, 4, 1);
            Quad[][] targets = inputs.Select(x => new Quad[] { x[0] > 0 ? 0.9f : 0.1f, x[1] > 0 ? 0.8f : 0.2f }).ToArray();
            for (int step = 0; step < 4; step++) network.TrainBatch(inputs, targets);

            var loaded = (IMatrixNetwork)RoundTrip(s => NetworkSerializer.Save(network, s, new SaveOptions { OptimizerState = true }), NetworkSerializer.Load);
            AssertResumes(network.Optimizers, loaded.Optimizers, format, () => network.TrainBatch(inputs, targets), () => loaded.TrainBatch(inputs, targets));

            // without the optimizer state the file holds the rounded weights only
            var plain = (IMatrixNetwork)RoundTrip(s => NetworkSerializer.Save(network, s), NetworkSerializer.Load);
            Assert.Equal(QuantizationFormat.None, QuantizationAwareTraining.FormatOf(plain.Optimizers));
            Assert.Equal(Bits(network.Optimizers), Bits(plain.Optimizers));
        }

        [Fact]
        public void ConvolutionalNetwork_ResumesFromTheMasterWeights()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 5, InputWidth = 5, OutputDimension = 2, OutputApplySoftMax = true, Seed = 2, OptimizerType = OptimizerTypes.Adam,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.RELU },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 4, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            });
            Rate(network.Optimizers, 0.01f);
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
            Quad[][] inputs = Inputs(4, 25, 2);
            Quad[][] targets = inputs.Select((_, i) => new Quad[] { i % 2, 1 - (i % 2) }).ToArray();
            for (int step = 0; step < 4; step++) network.TrainBatch(inputs, targets);

            var loaded = (IConvolutionalNetwork)RoundTrip(s => NetworkSerializer.Save(network, s, new SaveOptions { OptimizerState = true }), NetworkSerializer.Load);
            AssertResumes(network.Optimizers, loaded.Optimizers, QuantizationFormat.Int8, () => network.TrainBatch(inputs, targets), () => loaded.TrainBatch(inputs, targets));
        }

        [Fact]
        public void Transformer_ResumesFromTheMasterWeights()
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 1, OutputDimension = 4,
                MaxSequenceLength = 6, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Seed = 3
            });
            Rate(network.Optimizers, 0.01f);
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
            Quad[][][] sequences = Enumerable.Range(0, 3).Select(i => Inputs(5, 4, 20 + i)).ToArray();
            Quad[][][] targets = sequences.Select(s => s.Select(x => Enumerable.Range(0, 4).Select(j => (Quad)(x[j] > 0 ? 0.25f : 0)).ToArray()).ToArray()).ToArray();
            for (int step = 0; step < 3; step++) network.TrainBatch(sequences, targets);

            ISequenceNetwork loaded = RoundTrip(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true }), ModelSerializer.LoadSequence);
            AssertResumes(network.Optimizers, loaded.Optimizers, QuantizationFormat.Int8, () => network.TrainBatch(sequences, targets), () => loaded.TrainBatch(sequences, targets));
        }

        [Fact]
        public void RecurrentNetworkWithPlainGradientDescent_ResumesFromTheMasterWeights()
        {
            // plain gradient descent keeps no other state, so the state holds the master weights alone
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 5, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU, OptimizerType = OptimizerTypes.Normal, Seed = 3
            });
            Rate(network.Optimizers, 0.05f);
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.BFloat16);
            Quad[][] sequence = Inputs(4, 3, 30);
            Quad[][] targets = sequence.Select(x => new[] { x[0], x[1] }).ToArray();
            for (int step = 0; step < 3; step++) network.TrainBatch(new[] { sequence }, new[] { targets });

            var loaded = (IRecurrentNetwork)RoundTrip(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true }), ModelSerializer.LoadSequence);
            AssertResumes(network.Optimizers, loaded.Optimizers, QuantizationFormat.BFloat16,
                          () => network.TrainBatch(new[] { sequence }, new[] { targets }), () => loaded.TrainBatch(new[] { sequence }, new[] { targets }));
        }

        [Fact]
        public void ModelFilesOfTheFirstVersionStillLoad()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 4, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.LSTM, OptimizerType = OptimizerTypes.Adam, Seed = 4
            });
            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream);
            byte[] bytes = stream.ToArray();

            // without optimizer state the versions differ only in the number after the magic bytes
            int position = IndexOfVersion(bytes);
            BitConverter.GetBytes(1).CopyTo(bytes, position);
            var loaded = (IRecurrentNetwork)ModelSerializer.LoadSequence(new MemoryStream(bytes));

            Quad[][] sequence = Inputs(3, 3, 5);
            Assert.Equal(network.Propagate(sequence).SelectMany(x => x).Select(x => (float)x), loaded.Propagate(sequence).SelectMany(x => x).Select(x => (float)x));

            BitConverter.GetBytes(4).CopyTo(bytes, position);
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(new MemoryStream(bytes)));
        }

        private static int IndexOfVersion(byte[] bytes)
        {
            for (int i = 0; i + 4 <= bytes.Length; i++)
            {
                if (BitConverter.ToInt32(bytes, i) == 2) return i;
            }

            throw new InvalidOperationException("No version");
        }
    }
}
