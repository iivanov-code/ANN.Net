using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Tests.Transformers;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Gradient accumulation: the gradients of several mini-batches applied as one update give the weights of one
    /// batch of all their samples, for every kind of network that trains in batches
    /// </summary>
    public class GradientAccumulationTests
    {
        private const int Samples = 8;

        // float sums in another order: a few units in the last place, grown over a few steps
        private const double Tolerance = 1e-4;

        private static readonly BatchOptions Whole = new BatchOptions { ChunkSize = 2 };
        private static readonly BatchOptions Accumulate = new BatchOptions { ChunkSize = 2, AccumulateGradients = true };

        /// <summary>
        /// Three networks from the same seed: one trains on batches of all samples, one on the same samples in uneven
        /// micro-batches (3, 3 and 2 samples) of which only the last updates, and one on the last micro-batch alone. The
        /// first two must agree, and differ from the third, so the test sees the accumulated gradients
        /// </summary>
        private static void AssertOneLargeBatch<TNetwork>(Func<TNetwork> build, Func<TNetwork, IEnumerable<LearningRateOptimizer>> optimizers,
                                                          Func<TNetwork, int, int, BatchOptions, Quad> train, Func<TNetwork, float[]> outputs)
        {
            TNetwork whole = build(), accumulated = build(), partial = build();
            foreach (TNetwork network in new[] { whole, accumulated, partial })
            {
                foreach (LearningRateOptimizer optimizer in optimizers(network)) optimizer.LearningRate = 0.05f;
            }

            for (int round = 0; round < 3; round++)
            {
                Quad loss = train(whole, 0, Samples, Whole);
                Quad first = train(accumulated, 0, 3, Accumulate);
                Quad second = train(accumulated, 3, 3, Accumulate);
                Quad third = train(accumulated, 6, 2, Whole);
                train(partial, 6, 2, Whole);

                // the weights did not change within the group, so the losses are those of the whole batch
                Assert.Equal((float)loss, (float)(((first * 3) + (second * 3) + (third * 2)) / Samples), 4);
            }

            float[] expected = outputs(whole), actual = outputs(accumulated), other = outputs(partial);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance * Math.Max(1, Math.Abs(expected[i])), $"output {i}: {expected[i]} against {actual[i]}");
            }

            Assert.True(expected.Zip(other, (a, b) => Math.Abs(a - b)).Max() > 100 * Tolerance, "the last micro-batch alone trains the same weights");
        }

        private static Quad[] Vector(Random random, int length) => Enumerable.Range(0, length).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

        private static Quad[][] Sequence(Random random, int length, int dimension) => GradientChecker.RandomSequence(random, length, dimension);

        private static NetworkSettings Dense() => new NetworkSettings
        {
            Seed = 5,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = LossFunctionTypes.Squared,
            InputSettings = new InputLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Identity, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Momentum },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Momentum }
        };

        private static RecurrentLayerSettings Hidden() => new RecurrentLayerSettings
        {
            NeuronsCount = 5,
            LayersCount = 1,
            CellType = NeuronType.Normal,
            PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens,
            HasBiasNeuron = true,
            OptimizerType = OptimizerTypes.Momentum
        };

        [Fact]
        public void MatrixNetwork_AccumulatesLikeOneLargeBatch()
        {
            var random = new Random(1);
            Quad[][] inputs = Enumerable.Range(0, Samples).Select(_ => Vector(random, 3)).ToArray();
            Quad[][] targets = Enumerable.Range(0, Samples).Select(_ => Vector(random, 2)).ToArray();
            Quad[][] probes = Enumerable.Range(0, 4).Select(_ => Vector(random, 3)).ToArray();

            AssertOneLargeBatch(() => NetworkFactory.BuildMatrixFFN(Dense(), Hidden()), x => x.Optimizers,
                                (x, from, count, options) => x.TrainBatch(inputs.Skip(from).Take(count).ToList(), targets.Skip(from).Take(count).ToList(), options),
                                x => probes.SelectMany(p => x.Propagate(p)).Select(v => (float)v).ToArray());
        }

        [Fact]
        public void ConvolutionalNetwork_AccumulatesLikeOneLargeBatch()
        {
            var random = new Random(2);
            Quad[][] inputs = Enumerable.Range(0, Samples).Select(_ => Vector(random, 25)).ToArray();
            Quad[][] targets = Enumerable.Range(0, Samples).Select(_ => Vector(random, 2)).ToArray();
            Quad[][] probes = Enumerable.Range(0, 3).Select(_ => Vector(random, 25)).ToArray();

            IConvolutionalNetwork Build() => NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                Seed = 3, InputChannels = 1, InputHeight = 5, InputWidth = 5, OptimizerType = OptimizerTypes.Momentum,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, ActivationType = ActivationTypes.HyperbolicTangens },
                    new BatchNormalizationLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.HyperbolicTangens }
                },
                OutputDimension = 2
            });

            AssertOneLargeBatch(Build, x => x.Optimizers,
                                (x, from, count, options) => x.TrainBatch(inputs.Skip(from).Take(count).ToList(), targets.Skip(from).Take(count).ToList(), options),
                                x => probes.SelectMany(p => x.Propagate(p)).Select(v => (float)v).ToArray());
        }

        private static (Quad[][][] Sequences, Quad[][][] Targets, Quad[][][] Probes) SequenceData(int seed, int inputs, int outputs)
        {
            var random = new Random(seed);
            Quad[][][] sequences = Enumerable.Range(0, Samples).Select(i => Sequence(random, 3 + (i % 3), inputs)).ToArray();
            Quad[][][] targets = sequences.Select(x => Sequence(random, x.Length, outputs)).ToArray();
            Quad[][][] probes = Enumerable.Range(0, 2).Select(_ => Sequence(random, 4, inputs)).ToArray();
            return (sequences, targets, probes);
        }

        public static TheoryData<string> SequenceKinds() => new TheoryData<string> { "Transformer", "Recurrent" };

        [Theory]
        [MemberData(nameof(SequenceKinds))]
        public void SequenceNetwork_AccumulatesLikeOneLargeBatch(string kind)
        {
            var (sequences, targets, probes) = SequenceData(3, 4, 3);
            ISequenceNetwork Build() => kind == "Transformer"
                ? NetworkFactory.BuildTransformer(new TransformerSettings
                {
                    InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 2, OutputDimension = 3,
                    MaxSequenceLength = 8, UseCausalMask = true, OptimizerType = OptimizerTypes.Momentum, Seed = 3
                })
                : NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = 4, HiddenDimension = 6, LayersCount = 2, OutputDimension = 3, CellType = NeuronType.GRU,
                    OptimizerType = OptimizerTypes.Momentum, Seed = 4
                });

            AssertOneLargeBatch(Build, x => x.Optimizers,
                                (x, from, count, options) => x.TrainBatch(sequences.Skip(from).Take(count).ToList(), targets.Skip(from).Take(count).ToList(), options),
                                x => probes.SelectMany(p => x.Propagate(p)).SelectMany(v => v).Select(v => (float)v).ToArray());
        }

        [Fact]
        public void EncoderDecoderNetwork_AccumulatesLikeOneLargeBatch()
        {
            var (sources, _, probes) = SequenceData(4, 5, 3);
            var random = new Random(5);
            Quad[][][] decoderInputs = sources.Select(_ => Sequence(random, 3, 4)).ToArray();
            Quad[][][] targets = sources.Select(_ => Sequence(random, 3, 3)).ToArray();
            Quad[][] probeInputs = Sequence(random, 3, 4);

            IEncoderDecoderNetwork Build() => NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
            {
                SourceDimension = 5, DecoderInputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8,
                EncoderLayersCount = 1, DecoderLayersCount = 1, OutputDimension = 3, MaxSourceLength = 7, MaxTargetLength = 6,
                OptimizerType = OptimizerTypes.Momentum, Seed = 5
            });

            AssertOneLargeBatch(Build, x => x.Optimizers,
                                (x, from, count, options) => x.TrainBatch(sources.Skip(from).Take(count).ToList(), decoderInputs.Skip(from).Take(count).ToList(),
                                                                          targets.Skip(from).Take(count).ToList(), options),
                                x => probes.SelectMany(p => x.Propagate(p, probeInputs)).SelectMany(v => v).Select(v => (float)v).ToArray());
        }

        [Fact]
        public void GraphNeuralNetwork_AccumulatesLikeOneLargeBatch()
        {
            (int, int)[] edges = { (0, 1), (1, 2), (2, 0), (2, 3), (3, 4) };
            var random = new Random(6);
            GraphData[] graphs = Enumerable.Range(0, Samples).Select(_ => new GraphData(Sequence(random, 5, 3), edges)).ToArray();
            Quad[][][] targets = graphs.Select(_ => Sequence(random, 5, 2)).ToArray();
            GraphData probe = new GraphData(Sequence(random, 5, 3), edges);

            IGraphNeuralNetwork Build() => NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Attention, HeadsCount = 2,
                ActivationType = ActivationTypes.HyperbolicTangens, OptimizerType = OptimizerTypes.Momentum, Seed = 3
            });

            AssertOneLargeBatch(Build, x => x.Optimizers,
                                (x, from, count, options) => x.TrainBatch(graphs.Skip(from).Take(count).ToList(), targets.Skip(from).Take(count).ToList(), options),
                                x => x.Propagate(probe).SelectMany(v => v).Select(v => (float)v).ToArray());
        }

        private static (Quad[][] Inputs, Quad[][] Targets) Regression(int count, int seed = 7)
        {
            var random = new Random(seed);
            Quad[][] inputs = Enumerable.Range(0, count).Select(_ => Vector(random, 3)).ToArray();
            return (inputs, inputs.Select(x => new Quad[] { (x[0] * x[1]) + 0.5f, (float)Math.Tanh(x[2]) }).ToArray());
        }

        private static void AssertClose(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance * Math.Max(1, Math.Abs(expected[i])), $"value {i}: {expected[i]} against {actual[i]}");
            }
        }

        private static T Optimized<T>(T network, IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
            return network;
        }

        /// <summary>
        /// 10 samples in batches of 2 and groups of 3: every epoch two updates, of 6 samples and of the last 4, as the
        /// batches of 6 of the same loop give, with the same learning rate schedule and the clipping of the mean gradient
        /// </summary>
        [Fact]
        public void Fit_UpdatesOncePerGroup_AndAppliesTheLastGroupOfAnEpoch()
        {
            var (inputs, targets) = Regression(10);
            Quad[][] probes = Regression(4, 8).Inputs;
            (TrainingResult<IMatrixNetwork> Result, float[] Outputs) Fit(int batchSize, int steps)
            {
                IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(Dense(), Hidden());
                Optimized(network, network.Optimizers, 0.1f);
                TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
                {
                    Epochs = 4, BatchSize = batchSize, GradientAccumulationSteps = steps, Seed = 2, KeepBestNetwork = false,
                    Schedule = LearningRateSchedule.Exponential(0.8f),
                    BatchOptions = new BatchOptions { ChunkSize = 2, MaxGradientNorm = 0.05f }
                });
                return (result, probes.SelectMany(p => network.Propagate(p)).Select(x => (float)x).ToArray());
            }

            var large = Fit(6, 1);
            var accumulated = Fit(2, 3);
            var small = Fit(2, 1);

            // two updates per epoch: the schedule advanced 2, 4, 6 and 8 times
            AssertClose(new[] { 2, 4, 6, 8 }.Select(t => (float)Math.Pow(0.8, t)).ToArray(), accumulated.Result.History.Select(x => (float)x.LearningRateFactor).ToArray());
            AssertClose(large.Result.History.Select(x => (float)x.TrainingLoss).ToArray(), accumulated.Result.History.Select(x => (float)x.TrainingLoss).ToArray());
            AssertClose(large.Outputs, accumulated.Outputs);
            Assert.True(large.Outputs.Zip(small.Outputs, (a, b) => Math.Abs(a - b)).Max() > 100 * Tolerance);
        }

        [Fact]
        public void FitSequences_AccumulatesLikeLargerBatches()
        {
            var (sequences, targets, probes) = SequenceData(9, 4, 3);
            float[] Fit(int batchSize, int steps)
            {
                IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = 4, HiddenDimension = 5, LayersCount = 1, OutputDimension = 3, CellType = NeuronType.LSTM,
                    OptimizerType = OptimizerTypes.Momentum, Seed = 4
                });
                Optimized(network, network.Optimizers, 0.05f);
                NetworkTrainer.FitSequences(network, sequences, targets, new TrainingOptions
                {
                    Epochs = 3, BatchSize = batchSize, GradientAccumulationSteps = steps, Seed = 1, KeepBestNetwork = false,
                    BatchOptions = new BatchOptions { ChunkSize = 1 }
                });
                return probes.SelectMany(p => network.Propagate(p)).SelectMany(x => x).Select(x => (float)x).ToArray();
            }

            // 8 sequences: groups of 3 sequences, the last of 2, against batches of 3; one at a time trains otherwise
            AssertClose(Fit(3, 1), Fit(1, 3));
            Assert.True(Fit(3, 1).Zip(Fit(1, 1), (a, b) => Math.Abs(a - b)).Max() > 100 * Tolerance);
        }

        [Fact]
        public void Distillation_AccumulatesLikeLargerBatches()
        {
            var (inputs, _) = Regression(10);
            Quad[][] probes = Regression(4, 8).Inputs;
            float[] Distill(int batchSize, int steps)
            {
                IMatrixNetwork student = NetworkFactory.BuildMatrixFFN(Dense(), Hidden());
                Optimized(student, student.Optimizers, 0.1f);
                NetworkTrainer.Distill(student, x => new Quad[] { x[0] * x[1], (float)Math.Tanh(x[2]) }, inputs, null, new DistillationOptions
                {
                    Training = new TrainingOptions
                    {
                        Epochs = 3, BatchSize = batchSize, GradientAccumulationSteps = steps, Seed = 3, KeepBestNetwork = false,
                        BatchOptions = new BatchOptions { ChunkSize = 2 }
                    }
                });
                return probes.SelectMany(p => student.Propagate(p)).Select(x => (float)x).ToArray();
            }

            AssertClose(Distill(6, 1), Distill(2, 3));
        }

        [Fact]
        public void Accumulation_IsCheckedAndNeedsBatchTraining()
        {
            var (inputs, targets) = Regression(6);
            IMatrixNetwork matrix = NetworkFactory.BuildMatrixFFN(Dense(), Hidden());
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Fit(matrix, inputs, targets, new TrainingOptions { GradientAccumulationSteps = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Fit(matrix, inputs, targets, new TrainingOptions { BatchOptions = Accumulate }));

            // neuron networks train sample by sample, without gradients to collect
            INetwork neurons = NetworkFactory.BuildFFN(Dense(), Hidden());
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Fit(neurons, inputs, targets, new TrainingOptions { Epochs = 1, GradientAccumulationSteps = 2 }));
        }

        [Fact]
        public void PendingGradients_StayInTheReplicas()
        {
            // until the update the weights stay those of the last one, which is also what a checkpoint saves
            var (inputs, targets) = Regression(4);
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(Dense(), Hidden());
            Optimized(network, network.Optimizers, 0.1f);
            float[] before = inputs.SelectMany(x => network.Propagate(x)).Select(x => (float)x).ToArray();

            network.TrainBatch(inputs.Take(2).ToList(), targets.Take(2).ToList(), Accumulate);
            Assert.Equal(before, inputs.SelectMany(x => network.Propagate(x)).Select(x => (float)x).ToArray());

            network.TrainBatch(inputs.Skip(2).ToList(), targets.Skip(2).ToList(), Whole);
            Assert.NotEqual(before, inputs.SelectMany(x => network.Propagate(x)).Select(x => (float)x).ToArray());
        }
    }
}
