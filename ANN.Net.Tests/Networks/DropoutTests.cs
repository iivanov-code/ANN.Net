using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Matrix;
using ANN.Net.Tests.Transformers;
using ANN.Net.Transformers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Inverted dropout of the convolutional, matrix and transformer networks
    /// </summary>
    public class DropoutTests
    {
        private static Quad[] Vector(int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();
        }

        private static int[] Bits(IEnumerable<Quad> values) => values.Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        [Fact]
        public void Dropout_DropsAboutTheRateAndScalesTheRest()
        {
            var dropout = new Dropout(0.3f, 42);
            Quad[] values = Enumerable.Repeat((Quad)2, 10000).ToArray();

            Quad[] dropped = dropout.Apply(values, true);
            Quad[] gradient = dropout.Backpropagate(Enumerable.Repeat((Quad)1, values.Length).ToArray());

            Assert.InRange(dropped.Count(x => (float)x == 0) / (double)values.Length, 0.28, 0.32);
            for (int i = 0; i < values.Length; i++)
            {
                bool kept = (float)dropped[i] != 0;
                Assert.Equal(kept ? 2 / 0.7f : 0, (float)dropped[i], 1e-6f);
                Assert.Equal(kept ? 1 / 0.7f : 0, (float)gradient[i], 1e-6f);
            }

            Assert.All(values, x => Assert.Equal(2f, (float)x));
        }

        [Fact]
        public void Dropout_PassesEverythingOutsideTraining()
        {
            var dropout = new Dropout(0.5f, 1);
            Quad[] values = Vector(20, 1);

            Assert.Same(values, dropout.Apply(values, false));
            Assert.Same(values, dropout.Backpropagate(values));
        }

        [Fact]
        public void Dropout_DrawsANewMaskEveryPropagationAndTheSameMasksForTheSameSeed()
        {
            Quad[] values = Enumerable.Repeat((Quad)1, 64).ToArray();
            var first = new Dropout(0.5f, 7);
            var second = new Dropout(0.5f, 7);

            Quad[] a = first.Apply(values, true);
            Quad[] b = first.Apply(values, true);

            Assert.NotEqual(Bits(a), Bits(b));
            Assert.Equal(Bits(a), Bits(second.Apply(values, true)));
            Assert.Equal(Bits(b), Bits(second.Apply(values, true)));
            Assert.NotEqual(Bits(a), Bits(new Dropout(0.5f, 8).Apply(values, true)));
        }

        [Theory]
        [InlineData(-0.1f)]
        [InlineData(1f)]
        [InlineData(float.NaN)]
        public void Dropout_RejectsRatesOutsideZeroToOne(float rate)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new Dropout(rate, 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => Dropout.Create(rate));
        }

        [Fact]
        public void DropoutOfZero_DrawsNoSeed()
        {
            Assert.Null(Dropout.Create(0));
        }

        private static IConvolutionalNetwork Convolutional(float rate = 0.4f)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
            InputChannels = 1, InputHeight = 6, InputWidth = 6, OutputDimension = 3, OutputActivationType = ActivationTypes.Identity, Seed = 4,
            OptimizerType = OptimizerTypes.Adam, InitializationType = WeightInitType.He,
            Layers =
            {
                new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.RELU },
                new DropoutLayerSettings(rate),
                new PoolingLayerSettings { Size = 2 },
                new DenseLayerSettings { NeuronsCount = 8, ActivationType = ActivationTypes.HyperbolicTangens },
                new DropoutLayerSettings(rate)
            }
            });
            Rate(network.Optimizers, 0.01f);
            return network;
        }

        private static Quad[][] Images(int count, int seed) => Enumerable.Range(0, count).Select(i => Vector(36, seed + i)).ToArray();

        [Fact]
        public void ConvolutionalDropout_IsOffOutsideTrainingAndInTheCompactAndOnnxNetworks()
        {
            IConvolutionalNetwork network = Convolutional();
            Quad[][] images = Images(3, 10);

            Quad[] trainingA = (Quad[])network.Propagate(images[0]).Clone();
            Quad[] trainingB = (Quad[])network.Propagate(images[0]).Clone();
            Assert.NotEqual(Bits(trainingA), Bits(trainingB));

            network.Training = false;
            ICompactNetwork compact = NetworkCompactor.Compact(network);
            float[][] onnx = OnnxExportTests.Run(OnnxExporter.Export(network), images.Select(x => x.Select(v => (float)v).ToArray()).ToArray());
            for (int i = 0; i < images.Length; i++)
            {
                Quad[] expected = (Quad[])network.Propagate(images[i]).Clone();
                Assert.Equal(Bits(expected), Bits(network.Propagate(images[i])));
                for (int j = 0; j < expected.Length; j++)
                {
                    Assert.Equal((float)expected[j], (float)compact.Propagate(images[i])[j], 1e-5f);
                    Assert.Equal((float)expected[j], onnx[i][j], 1e-5f);
                }
            }

            Assert.NotEqual(Bits(trainingA), Bits(network.Propagate(images[0])));
        }

        [Fact]
        public void ConvolutionalDropout_TrainBatchDoesNotDependOnTheThreads()
        {
            IConvolutionalNetwork one = Convolutional(), all = Convolutional();
            Quad[][] images = Images(10, 20);
            Quad[][] targets = Images(10, 40).Select(x => x.Take(3).ToArray()).ToArray();

            for (int step = 0; step < 3; step++)
            {
                Quad a = one.TrainBatch(images, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = 1 });
                Quad b = all.TrainBatch(images, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = -1 });
                Assert.Equal(BitConverter.SingleToInt32Bits(a), BitConverter.SingleToInt32Bits(b));
            }

            IConvolutionalNetwork untrained = Convolutional();
            one.Training = all.Training = untrained.Training = false;
            Assert.NotEqual(Bits(untrained.Propagate(images[0])), Bits(one.Propagate(images[0])));
            Assert.All(images, x => Assert.Equal(Bits(one.Propagate(x)), Bits(all.Propagate(x))));
        }

        /// <summary>
        /// Without the masks of the first pass the gradients would belong to other outputs than the loss saw
        /// </summary>
        [Fact]
        public void ConvolutionalDropout_TrainOutputsUsesTheMasksOfTheOutputsTheLossSaw()
        {
            IConvolutionalNetwork batch = Convolutional(), outputs = Convolutional();
            Quad[][] images = Images(6, 50);
            Quad[][] targets = Images(6, 60).Select(x => x.Take(3).ToArray()).ToArray();
            var options = new BatchOptions { ChunkSize = 2 };

            for (int step = 0; step < 3; step++)
            {
                batch.TrainBatch(images, targets, options);

                // the gradient of the mean of half the squared errors, which TrainBatch trains on
                outputs.TrainOutputs(images, (values, gradients) =>
                {
                    for (int i = 0; i < values.Count; i++)
                    {
                        gradients[i] = values[i].Select((v, j) => (v - targets[i][j]) / values.Count).ToArray();
                    }

                    return 0;
                }, options);
            }

            IConvolutionalNetwork untrained = Convolutional();
            batch.Training = outputs.Training = untrained.Training = false;
            Assert.NotEqual(Bits(untrained.Propagate(images[0])), Bits(batch.Propagate(images[0])));
            foreach (Quad[] image in images)
            {
                Quad[] expected = (Quad[])batch.Propagate(image).Clone();
                Quad[] actual = outputs.Propagate(image);
                for (int j = 0; j < expected.Length; j++) Assert.Equal((float)expected[j], (float)actual[j], 1e-5f);
            }
        }

        [Fact]
        public void ConvolutionalDropout_SavesItsRateAndSeed()
        {
            IConvolutionalNetwork network = Convolutional(0.25f);
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            stream.Position = 0;
            IConvolutionalNetwork loaded = NetworkSerializer.Load<IConvolutionalNetwork>(stream);

            Quad[] image = Vector(36, 3);
            Assert.Equal(Bits(network.Propagate(image)), Bits(loaded.Propagate(image)));

            network.Training = loaded.Training = false;
            Assert.Equal(Bits(network.Propagate(image)), Bits(loaded.Propagate(image)));
        }

        private static NetworkSettings MatrixSettings(int seed = 5) => new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = LossFunctionTypes.Squared,
            InputSettings = new InputLayerSettings { NeuronsCount = 4, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Normal }
        };

        private static RecurrentLayerSettings Hidden(float dropout, ushort neurons = 12) => new RecurrentLayerSettings
        {
            NeuronsCount = neurons, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Normal, Dropout = dropout
        };

        private static IMatrixNetwork Matrix(float dropout = 0.5f, int seed = 5)
        {
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(MatrixSettings(seed), Hidden(dropout));
            Rate(network.Optimizers, 0.1f);
            return network;
        }

        [Fact]
        public void MatrixDropout_DroppedNeuronsNeitherPassNorReceiveUpdates()
        {
            var network = (MatrixNetwork)Matrix();
            Rate(network.Optimizers, 0.5f);
            network.Propagate(Vector(4, 1));

            MatrixLayer hidden = network.Layers[0], next = network.Layers[1];
            int[] dropped = Enumerable.Range(0, hidden.Outputs).Where(j => (float)hidden.Values[j] == 0).ToArray();
            Assert.InRange(dropped.Length, 1, hidden.Outputs - 1);

            Quad[] hiddenWeights = (Quad[])hidden.Weights.Clone(), nextWeights = (Quad[])next.Weights.Clone();
            network.Backpropagate(0.9f, 0.1f);

            for (int j = 0; j < hidden.Outputs; j++)
            {
                bool changedIn = Enumerable.Range(0, hidden.Inputs).Any(i => hidden.Weights[(i * hidden.Outputs) + j] != hiddenWeights[(i * hidden.Outputs) + j]);
                bool changedOut = Enumerable.Range(0, next.Outputs).Any(k => next.Weights[(j * next.Outputs) + k] != nextWeights[(j * next.Outputs) + k]);
                Assert.Equal(!dropped.Contains(j), changedIn);
                Assert.Equal(!dropped.Contains(j), changedOut);
            }
        }

        /// <summary>
        /// The same seed builds the same weights and masks, so a fresh network per evaluation sees the masks of the
        /// gradient
        /// </summary>
        [Fact]
        public void MatrixDropout_InputGradientsMatchFiniteDifferences()
        {
            Quad[] upstream = Vector(2, 9);
            IMatrixNetwork current = null;
            Quad[][] Propagate(Quad[][] x)
            {
                current = Matrix(0.3f);
                Rate(current.Optimizers, 0);
                return new[] { current.Propagate(x[0]) };
            }

            GradientChecker.AssertInputGradients(Propagate, g => new[] { current.BackpropagateGradient(g[0]) }, new[] { Vector(4, 2) }, new[] { upstream });
        }

        [Fact]
        public void MatrixDropout_IsOffOutsideTrainingAndInTheCompactNetwork()
        {
            IMatrixNetwork network = Matrix();
            Quad[] input = Vector(4, 3);
            Assert.NotEqual(Bits((Quad[])network.Propagate(input).Clone()), Bits(network.Propagate(input)));

            network.Training = false;
            ICompactNetwork compact = NetworkCompactor.Compact(network);
            Quad[] expected = (Quad[])network.Propagate(input).Clone();
            Assert.Equal(Bits(expected), Bits(network.Propagate(input)));
            for (int j = 0; j < expected.Length; j++) Assert.Equal((float)expected[j], (float)compact.Propagate(input)[j], 1e-5f);
        }

        [Fact]
        public void MatrixDropout_TrainBatchDoesNotDependOnTheThreads()
        {
            IMatrixNetwork one = Matrix(), all = Matrix();
            Quad[][] inputs = Enumerable.Range(0, 9).Select(i => Vector(4, i)).ToArray();
            Quad[][] targets = Enumerable.Range(0, 9).Select(i => Vector(2, 100 + i).Select(x => (Quad)((x / 2) + 0.5f)).ToArray()).ToArray();

            for (int step = 0; step < 4; step++)
            {
                one.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = 1 });
                all.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = -1 });
            }

            one.Training = all.Training = false;
            Assert.All(inputs, x => Assert.Equal(Bits(one.Propagate(x)), Bits(all.Propagate(x))));
        }

        /// <summary>
        /// The replicas of a batch follow the network's training mode: a batch of one sample outside training trains
        /// exactly like Propagate and Backpropagate without dropout
        /// </summary>
        [Fact]
        public void Dropout_OfBatchReplicasFollowsTheTrainingModeOfTheNetwork()
        {
            IMatrixNetwork batch = Matrix(), single = Matrix();
            batch.Training = single.Training = false;
            Quad[] input = Vector(4, 2), target = { 0.8f, 0.3f };

            batch.TrainBatch(new[] { input }, new[] { target });
            single.Propagate(input);
            single.Backpropagate(target);
            Assert.Equal(Bits(single.Propagate(input)), Bits(batch.Propagate(input)));

            ISequenceNetwork batchTransformer = Transformer(), singleTransformer = Transformer();
            ((ITrainingMode)batchTransformer).Training = ((ITrainingMode)singleTransformer).Training = false;
            Quad[][] sequence = Sequence(1), targets = Sequence(2);

            batchTransformer.TrainBatch(new[] { sequence }, new[] { targets });
            singleTransformer.Propagate(sequence);
            singleTransformer.Backpropagate(targets);
            Assert.Equal(Bits(singleTransformer.Propagate(sequence).SelectMany(x => x)), Bits(batchTransformer.Propagate(sequence).SelectMany(x => x)));
        }

        [Fact]
        public void MatrixDropout_SavesItsRateAndSeed()
        {
            IMatrixNetwork network = Matrix(0.2f);
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            stream.Position = 0;
            var loaded = NetworkSerializer.Load<IMatrixNetwork>(stream);

            Assert.Equal(new float?[] { 0.2f, 0.2f }, ((MatrixNetwork)loaded).Layers.Take(2).Select(x => x.Dropout?.Rate));
            Assert.Null(((MatrixNetwork)loaded).Layers[2].Dropout);

            Quad[] input = Vector(4, 6);
            Assert.Equal(Bits(network.Propagate(input)), Bits(loaded.Propagate(input)));
        }

        [Fact]
        public void Dropout_IsRejectedWhereItIsNotSupported()
        {
            Assert.Throws<NotSupportedException>(() => NetworkFactory.BuildFFN(MatrixSettings(), Hidden(0.5f)));
            Assert.Throws<ArgumentOutOfRangeException>(() => Matrix(1));
            Assert.Throws<ArgumentException>(() => Transformer(-0.5f));
        }

        private static ISequenceNetwork Transformer(float dropout = 0.3f, int seed = 3)
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 2, OutputDimension = 4,
                MaxSequenceLength = 6, UseCausalMask = true, OptimizerType = OptimizerTypes.Adam, Seed = seed, Dropout = dropout
            });
            Rate(network.Optimizers, 0.01f);
            return network;
        }

        private static Quad[][] Sequence(int seed) => GradientChecker.RandomSequence(new Random(seed), 5, 4);

        [Fact]
        public void TransformerDropout_IsOffOutsideTrainingAndInTheCompactNetwork()
        {
            ISequenceNetwork network = Transformer();
            var modal = Assert.IsAssignableFrom<ITrainingMode>(network);
            Quad[][] sequence = Sequence(1);

            Assert.NotEqual(Bits(network.Propagate(sequence).SelectMany(x => x).ToArray()), Bits(network.Propagate(sequence).SelectMany(x => x)));

            modal.Training = false;
            Quad[] expected = network.Propagate(sequence).SelectMany(x => x).ToArray();
            Assert.Equal(Bits(expected), Bits(network.Propagate(sequence).SelectMany(x => x)));

            Quad[] compact = NetworkCompactor.CompactSequence(network).Propagate(sequence).SelectMany(x => x).ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal((float)expected[i], (float)compact[i], 1e-4f);
        }

        [Fact]
        public void TransformerDropout_TrainBatchDoesNotDependOnTheThreads()
        {
            ISequenceNetwork one = Transformer(), all = Transformer();
            Quad[][][] sequences = Enumerable.Range(0, 6).Select(Sequence).ToArray();
            Quad[][][] targets = Enumerable.Range(10, 6).Select(Sequence).ToArray();

            for (int step = 0; step < 3; step++)
            {
                one.TrainBatch(sequences, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = 1 });
                all.TrainBatch(sequences, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = -1 });
            }

            ((ITrainingMode)one).Training = ((ITrainingMode)all).Training = false;
            Assert.All(sequences, x => Assert.Equal(Bits(one.Propagate(x).SelectMany(v => v)), Bits(all.Propagate(x).SelectMany(v => v))));
        }

        [Fact]
        public void TransformerDropout_InputGradientsMatchFiniteDifferences()
        {
            TransformerEncoderBlock block = null;
            Quad[][] Propagate(Quad[][] x)
            {
                using IDisposable seed = NetworkUtils.SeedRandom(8);
                var optimizers = new List<LearningRateOptimizer>();
                block = new TransformerEncoderBlock(8, 2, 12, true, ActivationTypes.HyperbolicTangens, FeedForwardType.Matrix, OptimizerTypes.Normal,
                                                    WeightInitType.Xavier, optimizers, dropout: 0.3f);
                Rate(optimizers, 0);
                return block.Propagate(x);
            }

            var random = new Random(4);
            GradientChecker.AssertInputGradients(Propagate, g => block.Backpropagate(g), GradientChecker.RandomSequence(random, 4, 8),
                                                 GradientChecker.RandomSequence(random, 4, 8));
        }
    }
}
