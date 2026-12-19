using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Data.Augmentation;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Checkpoints of the training loop on disk: a training that is interrupted and resumed from its latest checkpoint
    /// ends with the same weights, optimizer state, dropout positions and history as one that was not
    /// </summary>
    public class TrainingCheckpointTests
    {
        /// <summary>
        /// A unique directory under the temporary directory, deleted afterwards
        /// </summary>
        private sealed class TemporaryDirectory : IDisposable
        {
            private const string Prefix = "ann-checkpoints-";

            public TemporaryDirectory() => Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), Prefix + Guid.NewGuid().ToString("N"));

            public string Path { get; }

            public string File(string name) => System.IO.Path.Combine(Path, name);

            public string[] Files() => Directory.Exists(Path) ? Directory.GetFiles(Path).Select(System.IO.Path.GetFileName).OrderBy(x => x, StringComparer.Ordinal).ToArray() : Array.Empty<string>();

            public void Dispose()
            {
                if (System.IO.Path.GetFileName(Path).StartsWith(Prefix, StringComparison.Ordinal) && Directory.Exists(Path)) Directory.Delete(Path, recursive: true);
            }
        }

        private sealed class SimulatedCrashException : Exception
        {
        }

        private static Quad[][] Vectors(Random random, int count, int size) =>
            Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();

        private static Quad[][] OneHot(Random random, int count, int classes) =>
            Enumerable.Range(0, count).Select(_ =>
            {
                int hot = random.Next(classes);
                return Enumerable.Range(0, classes).Select(c => (Quad)(c == hot ? 1 : 0)).ToArray();
            }).ToArray();

        private static void Rates(IEnumerable<LearningRateOptimizer> optimizers, float rate, int lookahead = 0)
        {
            foreach (LearningRateOptimizer optimizer in optimizers)
            {
                optimizer.LearningRate = rate;
                optimizer.LookaheadSteps = lookahead;
            }
        }

        private static byte[] Saved(Action<Stream> save)
        {
            using var stream = new MemoryStream();
            save(stream);
            return stream.ToArray();
        }

        private static readonly SaveOptions Checkpoint = new SaveOptions { OptimizerState = true };

        /// <summary>
        /// Everything a network keeps: weights, optimizer state, dropout positions, running averages
        /// </summary>
        private static byte[] Fingerprint(object network) => network switch
        {
            ISequenceNetwork sequence => Saved(s => ModelSerializer.Save(sequence, s, Checkpoint)),
            IEncoderDecoderNetwork encoderDecoder => Saved(s => ModelSerializer.Save(encoderDecoder, s, Checkpoint)),
            IGraphNeuralNetwork graph => Saved(s => ModelSerializer.Save(graph, s, Checkpoint)),
            INetwork vector => Saved(s => NetworkSerializer.Save(vector, s, Checkpoint)),
            _ => throw new NotSupportedException()
        };

        private static int Bits(Quad? value) => value.HasValue ? BitConverter.SingleToInt32Bits(value.Value) : -1;

        private static void AssertSameResult<TNetwork>(TrainingResult<TNetwork> expected, TrainingResult<TNetwork> actual)
        {
            Assert.Equal(expected.History.Count, actual.History.Count);
            for (int i = 0; i < expected.History.Count; i++)
            {
                EpochResult x = expected.History[i], y = actual.History[i];
                Assert.Equal(x.Epoch, y.Epoch);
                Assert.Equal(Bits(x.TrainingLoss), Bits(y.TrainingLoss));
                Assert.Equal(Bits(x.ValidationLoss), Bits(y.ValidationLoss));
                Assert.Equal(Bits(x.TrainingAccuracy), Bits(y.TrainingAccuracy));
                Assert.Equal(Bits(x.ValidationAccuracy), Bits(y.ValidationAccuracy));
                Assert.Equal(x.Improved, y.Improved);
                Assert.Equal(x.LearningRateFactor, y.LearningRateFactor);
                Assert.Equal(x.ValidationMetrics?.OrderBy(m => m.Key).Select(m => (m.Key, Bits(m.Value))),
                             y.ValidationMetrics?.OrderBy(m => m.Key).Select(m => (m.Key, Bits(m.Value))));
            }

            Assert.Equal(expected.BestEpoch, actual.BestEpoch);
            Assert.Equal(Bits(expected.BestLoss), Bits(actual.BestLoss));
            Assert.Equal(Bits(expected.BestMetric), Bits(actual.BestMetric));
            Assert.Equal((expected.StoppedEarly, expected.Diverged, expected.Cancelled), (actual.StoppedEarly, actual.Diverged, actual.Cancelled));
            Assert.Equal(expected.BestNetwork == null, actual.BestNetwork == null);
            if (expected.BestNetwork != null) Assert.Equal(Fingerprint(expected.BestNetwork), Fingerprint(actual.BestNetwork));
        }

        /// <summary>
        /// Trains straight through; then trains again with checkpoints every 2 epochs and crashes after epoch
        /// <paramref name="crashAfter"/>; then resumes a new network from the latest checkpoint
        /// </summary>
        private static void AssertResumesExactly<TNetwork>(Func<TNetwork> build, Func<TNetwork, TrainingOptions, TrainingResult<TNetwork>> fit, Func<TrainingOptions> options,
                                                           int crashAfter = 3)
        {
            TNetwork straight = build();
            TrainingResult<TNetwork> expected = fit(straight, options());

            using var directory = new TemporaryDirectory();
            TrainingOptions crashing = options();
            crashing.Checkpoints = new CheckpointOptions { Directory = directory.Path, Every = 2 };
            crashing.EpochCompleted = x => x.Epoch < crashAfter ? true : throw new SimulatedCrashException();
            Assert.Throws<SimulatedCrashException>(() => fit(build(), crashing));
            Assert.Equal(directory.File($"checkpoint-{crashAfter / 2 * 2:D6}.json"), NetworkTrainer.FindLatestCheckpoint(directory.Path));
            Assert.DoesNotContain(directory.Files(), x => x.EndsWith(".tmp", StringComparison.Ordinal));

            TNetwork resumed = build();
            TrainingOptions resuming = options();
            resuming.Checkpoints = new CheckpointOptions { Directory = directory.Path, Every = 2 };
            resuming.ResumeFrom = directory.Path;
            TrainingResult<TNetwork> actual = fit(resumed, resuming);

            Assert.Equal(Fingerprint(straight), Fingerprint(resumed));
            AssertSameResult(expected, actual);
        }

        private static NetworkSettings MatrixSettings(int inputs, int outputs) => new NetworkSettings
        {
            Seed = 5,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = LossFunctionTypes.Squared,
            InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Adam }
        };

        private static IMatrixNetwork Matrix(float dropout = 0.3f, int lookahead = 3)
        {
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(MatrixSettings(3, 2), new RecurrentLayerSettings
            {
                NeuronsCount = 8, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam, Dropout = dropout
            });
            Rates(network.Optimizers, 0.05f, lookahead);
            return network;
        }

        private static readonly Quad[][] MatrixInputs = Vectors(new Random(1), 24, 3);
        private static readonly Quad[][] MatrixTargets = OneHot(new Random(2), 24, 2);

        private static TrainingOptions MatrixOptions() => new TrainingOptions
        {
            Epochs = 7, BatchSize = 4, GradientAccumulationSteps = 2, BatchOptions = new BatchOptions { ChunkSize = 2 }, Seed = 7, ValidationSplit = 0.25f,
            Patience = 20, Accuracy = true, Metrics = new[] { Metric.MeanSquaredError, Metric.Accuracy }, MonitorMetric = Metric.Accuracy,
            Schedule = LearningRateSchedule.Cosine(12, 0.1f)
        };

        [Fact]
        public void MatrixNetwork_ResumesExactlyWithDropoutAccumulationScheduleAndLookahead() =>
            AssertResumesExactly(() => Matrix(), (network, options) => NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options), MatrixOptions);

        [Fact]
        public void MatrixNetwork_ResumesExactlySampleBySample() =>
            AssertResumesExactly(() => Matrix(lookahead: 0), (network, options) => NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options),
                                 () => new TrainingOptions { Epochs = 5, Seed = 3, ValidationSplit = 0.25f, Schedule = LearningRateSchedule.StepDecay(20, 0.5f) });

        [Fact]
        public void ConvolutionalNetwork_ResumesExactlyWithBatchNormalizationAndDropout()
        {
            Quad[][] images = Vectors(new Random(3), 15, 16);
            Quad[][] labels = OneHot(new Random(4), 15, 3);
            IConvolutionalNetwork Build()
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
                {
                    InputChannels = 1, InputHeight = 4, InputWidth = 4, OutputDimension = 3, OutputApplySoftMax = true, Seed = 3, OptimizerType = OptimizerTypes.Adam,
                    Layers =
                    {
                        new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1 },
                        new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                        new DropoutLayerSettings(0.25f),
                        new DenseLayerSettings { NeuronsCount = 6, ActivationType = ActivationTypes.HyperbolicTangens }
                    }
                });
                Rates(network.Optimizers, 0.02f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.Fit(network, images, labels, options),
                                 () => new TrainingOptions { Epochs = 6, BatchSize = 3, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 2, ValidationSplit = 0.2f });
        }

        private static Quad[][][] Sequences(Random random, int count, int length, int size) =>
            Enumerable.Range(0, count).Select(_ => Vectors(random, length, size)).ToArray();

        [Fact]
        public void Transformer_ResumesExactlyWithDropout()
        {
            Quad[][][] sequences = Sequences(new Random(5), 10, 5, 4);
            Quad[][][] targets = Sequences(new Random(6), 10, 5, 4);
            ISequenceNetwork Build()
            {
                ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
                {
                    InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 2, OutputDimension = 4,
                    MaxSequenceLength = 6, UseCausalMask = true, OptimizerType = OptimizerTypes.Adam, Seed = 3, Dropout = 0.3f
                });
                Rates(network.Optimizers, 0.01f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitSequences(network, sequences, targets, options),
                                 () => new TrainingOptions
                                 {
                                     Epochs = 5, BatchSize = 3, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 4, ValidationSplit = 0.2f,
                                     Schedule = LearningRateSchedule.Linear(10, 0.2f)
                                 });
        }

        [Fact]
        public void Transformer_ResumesExactlySampleBySampleWithDropout()
        {
            Quad[][][] sequences = Sequences(new Random(15), 6, 4, 4);
            Quad[][][] targets = Sequences(new Random(16), 6, 4, 4);
            ISequenceNetwork Build()
            {
                ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
                {
                    InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 1, OutputDimension = 4,
                    MaxSequenceLength = 6, OptimizerType = OptimizerTypes.Adam, Seed = 9, Dropout = 0.2f
                });
                Rates(network.Optimizers, 0.01f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitSequences(network, sequences, targets, options),
                                 () => new TrainingOptions { Epochs = 4, Seed = 5 });
        }

        [Fact]
        public void RecurrentNetwork_ResumesExactly()
        {
            Quad[][][] sequences = Sequences(new Random(7), 9, 4, 3);
            Quad[][][] targets = Sequences(new Random(8), 9, 4, 2);
            IRecurrentNetwork Build()
            {
                IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 5, LayersCount = 2, OutputDimension = 2, CellType = NeuronType.LSTM, OptimizerType = OptimizerTypes.Adam, Seed = 4
                });
                Rates(network.Optimizers, 0.02f, lookahead: 2);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitSequences(network, sequences, targets, options),
                                 () => new TrainingOptions { Epochs = 6, BatchSize = 2, GradientAccumulationSteps = 2, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 1 },
                                 crashAfter: 5);
        }

        [Fact]
        public void EncoderDecoderNetwork_ResumesExactlyWithDropout()
        {
            Quad[][][] sources = Sequences(new Random(9), 8, 4, 5);
            Quad[][][] decoderInputs = Sequences(new Random(10), 8, 3, 4);
            Quad[][][] targets = Sequences(new Random(11), 8, 3, 3);
            IEncoderDecoderNetwork Build()
            {
                IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
                {
                    SourceDimension = 5, DecoderInputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8,
                    EncoderLayersCount = 1, DecoderLayersCount = 1, OutputDimension = 3, MaxSourceLength = 7, MaxTargetLength = 6,
                    OptimizerType = OptimizerTypes.Adam, Seed = 5, Dropout = 0.2f
                });
                Rates(network.Optimizers, 0.01f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitEncoderDecoder(network, sources, decoderInputs, targets, options),
                                 () => new TrainingOptions { Epochs = 5, BatchSize = 2, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 6, ValidationSplit = 0.25f });
        }

        [Fact]
        public void GraphNeuralNetwork_ResumesExactlyWithDropout()
        {
            (int, int)[] edges = { (0, 1), (1, 2), (2, 0), (2, 3), (3, 4) };
            var random = new Random(12);
            GraphData[] graphs = Enumerable.Range(0, 8).Select(_ => new GraphData(Vectors(random, 5, 3), edges)).ToArray();
            Quad[][][] targets = graphs.Select(_ => Vectors(random, 5, 2)).ToArray();
            IGraphNeuralNetwork Build()
            {
                IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Attention, HeadsCount = 2,
                    ActivationType = ActivationTypes.HyperbolicTangens, OptimizerType = OptimizerTypes.Adam, Seed = 3, Dropout = 0.2f
                });
                Rates(network.Optimizers, 0.02f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitGraphs(network, graphs, targets, options),
                                 () => new TrainingOptions { Epochs = 5, BatchSize = 3, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 8, ValidationSplit = 0.25f });
        }

        [Fact]
        public void ConvolutionalNetwork_ResumesExactlyWithDataAugmentation()
        {
            Quad[][] images = Vectors(new Random(21), 12, 16);
            Quad[][] labels = OneHot(new Random(22), 12, 2);
            IConvolutionalNetwork Build()
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
                {
                    InputChannels = 1, InputHeight = 4, InputWidth = 4, OutputDimension = 2, OutputApplySoftMax = true, Seed = 4, OptimizerType = OptimizerTypes.Adam,
                    Layers = { new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, Padding = 1 }, new DenseLayerSettings { NeuronsCount = 5 } }
                });
                Rates(network.Optimizers, 0.02f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.Fit(network, images, labels, options),
                                 () => new TrainingOptions
                                 {
                                     Epochs = 5, BatchSize = 3, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 3, ValidationSplit = 0.25f,
                                     Augmentation = new AugmentationPipeline(new SampleShape(1, 4, 4)) { new HorizontalFlip(), new GaussianNoise(0.05f) }
                                 });
        }

        [Fact]
        public void UNet_ResumesExactlyWithMaskAugmentationAccumulationAndLookahead()
        {
            // a U-Net (skip connections, batch normalization, dropout) segments 8x8 images; the flips and quarter turns
            // move the masks with the images, two batches are accumulated per update and Lion runs under Lookahead
            Quad[][] images = Vectors(new Random(31), 8, 64);
            Quad[][] masks = images.Select(x => x.Select(v => (Quad)((float)v > 0 ? 1 : 0)).ToArray()).ToArray();
            IConvolutionalNetwork Build()
            {
                IConvolutionalNetwork network = NetworkFactory.BuildUNet(new UNetSettings
                {
                    InputHeight = 8, InputWidth = 8, BaseFilters = 4, Depth = 2, ConvolutionsPerLevel = 1, DropoutRate = 0.1f,
                    OutputActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Lion, Seed = 5
                });
                Rates(network.Optimizers, 0.002f, lookahead: 2);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.Fit(network, images, masks, options),
                                 () => new TrainingOptions
                                 {
                                     Epochs = 5, BatchSize = 2, GradientAccumulationSteps = 2, Seed = 7, ValidationSplit = 0.25f,
                                     Metrics = new[] { Metric.MeanAbsoluteError }, MonitorMetric = Metric.MeanAbsoluteError,
                                     Augmentation = MaskAugmentation()
                                 });

            static AugmentationPipeline MaskAugmentation()
            {
                var pipeline = new AugmentationPipeline(new SampleShape(1, 8, 8)) { new HorizontalFlip(), new RandomRotation90() };
                pipeline.TargetShape = new SampleShape(1, 8, 8);
                return pipeline;
            }
        }

        [Fact]
        public void MatrixNetwork_ResumesExactlyWithDataAugmentationSampleBySample() =>
            AssertResumesExactly(() => Matrix(lookahead: 0), (network, options) => NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options),
                                 () => new TrainingOptions { Epochs = 5, Seed = 6, Augmentation = new AugmentationPipeline { new GaussianNoise(0.1f) } });

        [Fact]
        public void RecurrentNetwork_ResumesExactlyWithSequenceAugmentation()
        {
            Quad[][][] sequences = Sequences(new Random(23), 8, 6, 3);
            Quad[][][] targets = Sequences(new Random(24), 8, 6, 2);
            IRecurrentNetwork Build()
            {
                IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 4, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU, OptimizerType = OptimizerTypes.Adam, Seed = 6
                });
                Rates(network.Optimizers, 0.02f);
                return network;
            }

            AssertResumesExactly(Build, (network, options) => NetworkTrainer.FitSequences(network, sequences, targets, options),
                                 () => new TrainingOptions
                                 {
                                     Epochs = 5, BatchSize = 2, BatchOptions = new BatchOptions { ChunkSize = 1 }, Seed = 2,
                                     Augmentation = new AugmentationPipeline { new TimeMasking(2), new GaussianNoise(0.05f) }
                                 });
        }

        [Fact]
        public void Resume_RejectsAnotherAugmentationSetting()
        {
            using var directory = new TemporaryDirectory();
            NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions
            {
                Epochs = 2, Seed = 1, Augmentation = new AugmentationPipeline { new GaussianNoise(0.1f) }, Checkpoints = new CheckpointOptions { Directory = directory.Path }
            });
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));
        }

        [Fact]
        public void EarlyStopping_ContinuesAcrossTheResume()
        {
            // a learning rate that soon stops improving the validation loss, so patience ends the training
            AssertResumesExactly(() => Matrix(dropout: 0.1f, lookahead: 0), (network, options) => NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options),
                                 () => new TrainingOptions { Epochs = 40, BatchSize = 6, Seed = 2, ValidationSplit = 0.25f, Patience = 1, MinDelta = 0.01f }, crashAfter: 3);
        }

        [Fact]
        public void Checkpoints_KeepTheLatestOnesAndTheBestNetwork()
        {
            using var directory = new TemporaryDirectory();
            IMatrixNetwork network = Matrix();
            TrainingOptions options = MatrixOptions();
            options.MonitorMetric = null;

            // the learning rates go back to the starting ones after training; a checkpoint keeps those of the schedule
            options.Schedule = null;
            options.Checkpoints = new CheckpointOptions { Directory = directory.Path, Every = 2, KeepLast = 2 };
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options);

            // every second epoch and the last one; the two latest are kept
            Assert.Equal(new[] { "best.ann", "checkpoint-000006.ann", "checkpoint-000006.json", "checkpoint-000007.ann", "checkpoint-000007.json" }, directory.Files());
            Assert.Equal(Fingerprint(result.BestNetwork), Fingerprint(NetworkSerializer.Load<IMatrixNetwork>(directory.File("best.ann"))));

            // the network file of a checkpoint is a network file with optimizer state
            Assert.Equal(Fingerprint(network), Fingerprint(NetworkSerializer.Load<IMatrixNetwork>(directory.File("checkpoint-000007.ann"))));

            // resuming from the last epoch trains no more and gives the same result
            IMatrixNetwork resumed = Matrix();
            options.ResumeFrom = directory.File("checkpoint-000007.ann");
            options.Checkpoints = null;
            TrainingResult<IMatrixNetwork> again = NetworkTrainer.Fit(resumed, MatrixInputs, MatrixTargets, options);
            AssertSameResult(result, again);
            Assert.Equal(Fingerprint(network), Fingerprint(resumed));
        }

        [Fact]
        public void Checkpoints_AllAreKeptWithKeepLastZeroAndNoBestFileWithoutSaveBest()
        {
            using var directory = new TemporaryDirectory();
            TrainingOptions options = new TrainingOptions
            {
                Epochs = 3, Seed = 1, Checkpoints = new CheckpointOptions { Directory = directory.Path, KeepLast = 0, SaveBest = false, OptimizerState = false }
            };
            NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, options);
            Assert.Equal(new[] { "checkpoint-000001.ann", "checkpoint-000001.json", "checkpoint-000002.ann", "checkpoint-000002.json", "checkpoint-000003.ann", "checkpoint-000003.json" },
                         directory.Files());
        }

        [Fact]
        public void Resume_FromAnEarlierCheckpointReplacesTheLaterOnes()
        {
            using var directory = new TemporaryDirectory();
            IMatrixNetwork straight = Matrix();
            TrainingOptions options = MatrixOptions();
            options.Checkpoints = new CheckpointOptions { Directory = directory.Path, KeepLast = 0 };
            TrainingResult<IMatrixNetwork> expected = NetworkTrainer.Fit(straight, MatrixInputs, MatrixTargets, options);

            IMatrixNetwork resumed = Matrix();
            options.ResumeFrom = directory.File("checkpoint-000003.json");
            TrainingResult<IMatrixNetwork> actual = NetworkTrainer.Fit(resumed, MatrixInputs, MatrixTargets, options);
            AssertSameResult(expected, actual);
            Assert.Equal(Fingerprint(straight), Fingerprint(resumed));
            Assert.Equal(7, directory.Files().Count(x => x.EndsWith(".json", StringComparison.Ordinal)));
        }

        [Fact]
        public void Resume_FromADirectoryWithoutCheckpointsStartsAfresh()
        {
            using var directory = new TemporaryDirectory();
            IMatrixNetwork straight = Matrix();
            TrainingResult<IMatrixNetwork> expected = NetworkTrainer.Fit(straight, MatrixInputs, MatrixTargets, MatrixOptions());

            IMatrixNetwork network = Matrix();
            TrainingOptions options = MatrixOptions();
            options.Checkpoints = new CheckpointOptions { Directory = directory.Path };
            options.ResumeFrom = directory.Path;
            Assert.Null(NetworkTrainer.FindLatestCheckpoint(directory.Path));
            AssertSameResult(expected, NetworkTrainer.Fit(network, MatrixInputs, MatrixTargets, options));
            Assert.Equal(Fingerprint(straight), Fingerprint(network));
        }

        [Fact]
        public void Resume_RejectsMissingCheckpointsOtherNetworksAndOtherData()
        {
            using var directory = new TemporaryDirectory();
            Assert.Throws<FileNotFoundException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets,
                                                                          new TrainingOptions { Epochs = 2, ResumeFrom = directory.File("checkpoint-000001.json") }));

            NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 2, Checkpoints = new CheckpointOptions { Directory = directory.Path } });

            // another architecture
            IMatrixNetwork wider = NetworkFactory.BuildMatrixFFN(MatrixSettings(3, 2), new RecurrentLayerSettings
            {
                NeuronsCount = 9, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam, Dropout = 0.3f
            });
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(wider, MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));

            // other training samples
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs.Take(20).ToArray(), MatrixTargets.Take(20).ToArray(),
                                                                         new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));

            // another kind of network
            IConvolutionalNetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 1, InputWidth = 3, OutputDimension = 2, Seed = 2, Layers = { new DenseLayerSettings { NeuronsCount = 4 } }
            });
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(convolutional, MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));

            // a damaged checkpoint file
            File.WriteAllText(directory.File("checkpoint-000002.json"), "{ \"format\": ");
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));
            File.WriteAllText(directory.File("checkpoint-000002.json"), "{ \"format\": \"something else\" }");
            Assert.Throws<InvalidDataException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions { Epochs = 3, ResumeFrom = directory.Path }));
        }

        [Fact]
        public void Checkpoints_RejectInvalidOptionsAndUnsupportedNetworks()
        {
            using var directory = new TemporaryDirectory();
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets, new TrainingOptions { Checkpoints = new CheckpointOptions() }));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets,
                                                                                new TrainingOptions { Checkpoints = new CheckpointOptions { Directory = directory.Path, Every = 0 } }));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Fit(Matrix(), MatrixInputs, MatrixTargets,
                                                                                new TrainingOptions { Checkpoints = new CheckpointOptions { Directory = directory.Path, KeepLast = -1 } }));

            INetwork neurons = NetworkFactory.BuildFFN(MatrixSettings(3, 2), new RecurrentLayerSettings
            {
                NeuronsCount = 4, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam
            });
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Fit(neurons, MatrixInputs, MatrixTargets,
                                                                          new TrainingOptions { Epochs = 1, Checkpoints = new CheckpointOptions { Directory = directory.Path } }));
        }

        [Fact]
        public void Distillation_ResumesExactly()
        {
            IMatrixNetwork teacher = Matrix(dropout: 0, lookahead: 0);
            AssertResumesExactly(() => Matrix(lookahead: 0),
                                 (student, options) => NetworkTrainer.Distill(student, (INetwork)teacher, MatrixInputs, MatrixTargets,
                                                                              new DistillationOptions { Alpha = 0.5f, Training = options }),
                                 () => new TrainingOptions { Epochs = 5, BatchSize = 4, Seed = 9, ValidationSplit = 0.25f });
        }

        /// <summary>
        /// Saved with optimizer state, matrix, convolutional and transformer networks with dropout continue the masks of
        /// their mini-batch replicas exactly, also outside the training loop
        /// </summary>
        [Fact]
        public void SavedNetworksWithDropout_ContinueMiniBatchesExactly()
        {
            IMatrixNetwork matrix = Matrix();
            var batch = new BatchOptions { ChunkSize = 2 };
            matrix.TrainBatch(MatrixInputs.Take(8).ToList(), MatrixTargets.Take(8).ToList(), batch);
            IMatrixNetwork loaded = NetworkSerializer.Load<IMatrixNetwork>(new MemoryStream(Fingerprint(matrix)));
            matrix.TrainBatch(MatrixInputs.Skip(8).Take(8).ToList(), MatrixTargets.Skip(8).Take(8).ToList(), batch);
            loaded.TrainBatch(MatrixInputs.Skip(8).Take(8).ToList(), MatrixTargets.Skip(8).Take(8).ToList(), batch);
            Assert.Equal(Fingerprint(matrix), Fingerprint(loaded));

            IConvolutionalNetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 1, InputWidth = 3, OutputDimension = 2, Seed = 2, OptimizerType = OptimizerTypes.Adam,
                Layers = { new DenseLayerSettings { NeuronsCount = 6 }, new DropoutLayerSettings(0.4f) }
            });
            Rates(convolutional.Optimizers, 0.02f);
            convolutional.TrainBatch(MatrixInputs.Take(8).ToList(), MatrixTargets.Take(8).ToList(), batch);
            IConvolutionalNetwork reloaded = NetworkSerializer.Load<IConvolutionalNetwork>(new MemoryStream(Fingerprint(convolutional)));
            convolutional.TrainBatch(MatrixInputs.Skip(8).Take(8).ToList(), MatrixTargets.Skip(8).Take(8).ToList(), batch);
            reloaded.TrainBatch(MatrixInputs.Skip(8).Take(8).ToList(), MatrixTargets.Skip(8).Take(8).ToList(), batch);
            Assert.Equal(Fingerprint(convolutional), Fingerprint(reloaded));

            ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 1, OutputDimension = 4,
                MaxSequenceLength = 6, OptimizerType = OptimizerTypes.Adam, Seed = 3, Dropout = 0.3f
            });
            Rates(transformer.Optimizers, 0.01f);
            Quad[][][] sequences = Sequences(new Random(20), 4, 4, 4);
            transformer.TrainBatch(sequences, sequences, batch);
            ISequenceNetwork resumed = ModelSerializer.LoadSequence(new MemoryStream(Fingerprint(transformer)));
            transformer.TrainBatch(sequences, sequences, batch);
            resumed.TrainBatch(sequences, sequences, batch);
            Assert.Equal(Fingerprint(transformer), Fingerprint(resumed));
        }
    }
}
