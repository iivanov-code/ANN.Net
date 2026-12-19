using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Data.Augmentation;
using ANN.Net.IdentityGenerators;
using ANN.Net.Tests.Convolutional;
using ANN.Net.Tests.Transformers;
using ANN.Net.Utils;
using Xunit;
using Xunit.Abstractions;

namespace ANN.Net.Tests.Data
{
    /// <summary>
    /// Augmentation in the training loop: only training batches, new draws every epoch, seeded, with batches, gradient
    /// accumulation and early stopping, and a network that learns better with it
    /// </summary>
    public class AugmentationTrainingTests
    {
        private readonly ITestOutputHelper output;

        public AugmentationTrainingTests(ITestOutputHelper output) => this.output = output;

        private static readonly Quad[][] XorInputs = { new Quad[] { 0, 0 }, new Quad[] { 0, 1 }, new Quad[] { 1, 0 }, new Quad[] { 1, 1 } };
        private static readonly Quad[][] XorTargets = { new Quad[] { 0 }, new Quad[] { 1 }, new Quad[] { 1 }, new Quad[] { 0 } };

        private static IMatrixNetwork Matrix(int seed = 3)
        {
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = seed,
                IdentityGenerator = new IncrementalGenerator(),
                LossType = LossFunctionTypes.Squared,
                InputSettings = new InputLayerSettings { NeuronsCount = 2, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 1, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Adam }
            }, new RecurrentLayerSettings
            {
                NeuronsCount = 8, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam
            });
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.05f;
            return network;
        }

        private static float[] Losses<T>(TrainingResult<T> result) => result.History.SelectMany(x => new[] { (float)x.TrainingLoss, (float?)x.ValidationLoss ?? -1 }).ToArray();

        /// <summary>
        /// Passes batches to a pipeline and keeps what went in and what came out
        /// </summary>
        private sealed class Recorder : ITrainingAugmentation
        {
            private readonly AugmentationPipeline pipeline;

            public Recorder(AugmentationPipeline pipeline) => this.pipeline = pipeline;

            public List<Quad[]> Seen { get; } = new List<Quad[]>();

            public List<Quad[]> Made { get; } = new List<Quad[]>();

            public List<Quad[][]> SeenSequences { get; } = new List<Quad[][]>();

            public int? Seed => pipeline.Seed;

            public void AugmentBatch(Quad[][] inputs, Quad[][] targets, Random random)
            {
                Seen.AddRange(inputs);
                pipeline.AugmentBatch(inputs, targets, random);
                Made.AddRange(inputs);
            }

            public void AugmentSequenceBatch(Quad[][][] sequences, Quad[][][] targets, Random random)
            {
                SeenSequences.AddRange(sequences);
                pipeline.AugmentSequenceBatch(sequences, targets, random);
            }
        }

        [Fact]
        public void Fit_WithAnEmptyPipelineTrainsAsWithout()
        {
            foreach (int batchSize in new[] { 1, 2 })
            {
                TrainingOptions Options(ITrainingAugmentation augmentation) => new TrainingOptions
                {
                    Epochs = 15, BatchSize = batchSize, Seed = 4, ValidationInputs = XorInputs, ValidationTargets = XorTargets, Augmentation = augmentation
                };

                float[] without = Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, Options(null)));
                Assert.Equal(without, Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, Options(new AugmentationPipeline()))));

                // noise changes training, not the order of the samples, and the same seed gives the same history
                float[] noisy = Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, Options(new AugmentationPipeline { new GaussianNoise(0.1f) })));
                Assert.NotEqual(without, noisy);
                Assert.Equal(noisy, Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, Options(new AugmentationPipeline { new GaussianNoise(0.1f) }))));
                Assert.NotEqual(noisy, Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, Options(new AugmentationPipeline { new GaussianNoise(0.1f) }.WithSeed(9)))));
            }
        }

        [Fact]
        public void Fit_AugmentsTrainingBatchesOnlyWithNewDrawsEveryEpoch()
        {
            Quad[][] validation = { new Quad[] { 5, 5 }, new Quad[] { 6, 6 } };
            foreach (int batchSize in new[] { 1, 3 })
            {
                var recorder = new Recorder(new AugmentationPipeline { new GaussianNoise(0.1f) });
                NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, new TrainingOptions
                {
                    Epochs = 3, BatchSize = batchSize, Seed = 1, ValidationInputs = validation, ValidationTargets = new[] { new Quad[] { 0 }, new Quad[] { 1 } },
                    Augmentation = recorder
                });

                // every training sample once per epoch, never the validation samples
                Assert.Equal(12, recorder.Seen.Count);
                Assert.All(recorder.Seen, x => Assert.Contains(x, XorInputs));
                Assert.All(XorInputs, x => Assert.Equal(3, recorder.Seen.Count(y => ReferenceEquals(x, y))));

                // the data set is left as it was, and every epoch sees another noisy version of a sample
                Assert.Equal(new[] { 0f, 1f }, XorInputs[1].Select(x => (float)x));
                float[][] versions = recorder.Made.Where((_, i) => ReferenceEquals(recorder.Seen[i], XorInputs[0])).Select(x => x.Select(v => (float)v).ToArray()).ToArray();
                Assert.Equal(3, versions.Length);
                Assert.Equal(3, versions.Select(x => string.Join(",", x)).Distinct().Count());
            }

            // the validation split is not augmented either
            var split = new Recorder(new AugmentationPipeline());
            NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, new TrainingOptions { Epochs = 2, Seed = 1, ValidationSplit = 0.25f, Augmentation = split });
            Assert.Equal(6, split.Seen.Count);
            Assert.DoesNotContain(XorInputs[3], split.Seen);
        }

        [Fact]
        public void Fit_AugmentsConvolutionalBatchesWithAccumulationAndEarlyStopping()
        {
            var random = new Random(3);
            (Quad[] Image, int Label)[] samples = Enumerable.Range(0, 24).Select(_ => ConvolutionalNetworkTests.Bar(random)).ToArray();
            Quad[][] inputs = samples.Select(x => x.Image).ToArray();
            Quad[][] targets = samples.Select(x => x.Label == 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 }).ToArray();

            TrainingResult<IConvolutionalNetwork> Train() => NetworkTrainer.Fit(ConvolutionalNetworkTests.BarClassifier(OptimizerTypes.Adam, 0.01f), inputs, targets, new TrainingOptions
            {
                Epochs = 30, BatchSize = 4, GradientAccumulationSteps = 2, Patience = 2, ValidationSplit = 0.25f, Seed = 2, Accuracy = true,
                BatchOptions = new BatchOptions { MaxDegreeOfParallelism = 2 },
                Augmentation = new AugmentationPipeline(new SampleShape(1, 6, 6)) { new RandomRotation90(), new RandomCrop(1, PaddingMode.Wrap), new CutMix(probability: 0.5f), new Mixup(0.4f, 0.5f) }
            });

            TrainingResult<IConvolutionalNetwork> first = Train(), second = Train();
            Assert.All(first.History, x => Assert.True(float.IsFinite((float)x.TrainingLoss) && float.IsFinite((float)x.ValidationLoss)));
            Assert.Equal(Losses(first), Losses(second));
            Assert.NotNull(first.BestNetwork);
            Assert.True(first.StoppedEarly || first.History.Count == 30);
        }

        [Fact]
        public void Augmentation_RandomStateResumesExactly()
        {
            var options = new TrainingOptions { Seed = 3, Augmentation = new AugmentationPipeline { new GaussianNoise(1), new Mixup() } };
            Quad[][] Batch() => new[] { new Quad[] { 1, 2 }, new Quad[] { 3, 4 } };
            Quad[][] Targets() => new[] { new Quad[] { 1, 0 }, new Quad[] { 0, 1 } };

            TrainingAugmentation run = TrainingAugmentation.For(options);
            run.AugmentBatch(Batch(), Targets());
            ulong[] saved = run.State;
            Quad[][] next = Batch(), nextTargets = Targets();
            run.AugmentBatch(next, nextTargets);

            TrainingAugmentation resumed = TrainingAugmentation.For(new TrainingOptions { Seed = 77, Augmentation = options.Augmentation });
            resumed.State = saved;
            Quad[][] again = Batch(), againTargets = Targets();
            resumed.AugmentBatch(again, againTargets);
            Assert.Equal(next.SelectMany(x => x).Select(x => (float)x), again.SelectMany(x => x).Select(x => (float)x));
            Assert.Equal(nextTargets.SelectMany(x => x).Select(x => (float)x), againTargets.SelectMany(x => x).Select(x => (float)x));

            Assert.Null(TrainingAugmentation.For(new TrainingOptions()));
        }

        [Fact]
        public void FitSequences_AugmentsTrainingSequencesAndOtherLoopsRefuse()
        {
            var random = new Random(4);
            Quad[][][] sequences = Enumerable.Range(0, 12).Select(_ => GradientChecker.RandomSequence(random, 5, 3)).ToArray();
            Quad[][][] targets = sequences.Select(s => s.Select(x => (float)x[0] > 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 }).ToArray()).ToArray();
            Quad[][][] validation = sequences.Take(3).Select(s => s.Select(x => x.Select(v => (Quad)((float)v * 2)).ToArray()).ToArray()).ToArray();

            foreach (int batchSize in new[] { 1, 4 })
            {
                IRecurrentNetwork network;
                using (NetworkUtils.SeedRandom(4))
                {
                    network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                    {
                        InputDimension = 3, HiddenDimension = 5, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU, OptimizerType = OptimizerTypes.Adam,
                        Seed = 4, OutputApplySoftMax = true
                    });
                }

                foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
                var recorder = new Recorder(new AugmentationPipeline { new TimeMasking(2), new RandomTimeShift(1), new GaussianNoise(0.05f) });
                TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(network, sequences, targets,
                    new TrainingOptions { Epochs = 3, BatchSize = batchSize, Seed = 1, Augmentation = recorder }, validation, validation.Select((_, i) => targets[i]).ToArray());

                Assert.Equal(36, recorder.SeenSequences.Count);
                Assert.All(recorder.SeenSequences, x => Assert.Contains(x, sequences));
                Assert.All(result.History, x => Assert.True(float.IsFinite((float)x.TrainingLoss)));
            }

            IEncoderDecoderNetwork encoderDecoder;
            using (NetworkUtils.SeedRandom(5))
            {
                encoderDecoder = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
                {
                    SourceDimension = 3, DecoderInputDimension = 3, ModelDimension = 4, HeadsCount = 2, FeedForwardDimension = 4, EncoderLayersCount = 1,
                    DecoderLayersCount = 1, OutputDimension = 2, MaxSourceLength = 6, MaxTargetLength = 6, Seed = 5
                });
            }

            var refused = new TrainingOptions { Augmentation = new AugmentationPipeline { new TimeMasking(1) } };
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.FitEncoderDecoder(encoderDecoder, sequences, sequences, targets, refused));
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Distill(Matrix(), x => x, XorInputs, XorTargets,
                new Abstractions.Settings.DistillationOptions { Training = new TrainingOptions { Augmentation = new AugmentationPipeline() } }));
        }

        /// <summary>
        /// Bars that appear only in the first half of the image during training: a network that saw them shifted by
        /// augmentation recognizes them in the other half too
        /// </summary>
        [Fact]
        public void Fit_LearnsShiftedBarsBetterWithAugmentation()
        {
            static (Quad[] Image, Quad[] Target) BarAt(Random random, int low, int high)
            {
                var image = new Quad[36];
                int label = random.Next(2), position = random.Next(low, high);
                for (int i = 0; i < 6; i++) image[label == 0 ? (position * 6) + i : (i * 6) + position] = 1;
                for (int i = 0; i < 36; i++) image[i] += (Quad)((random.NextDouble() - 0.5) * 0.3);
                return (image, label == 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 });
            }

            var random = new Random(5);
            (Quad[] Image, Quad[] Target)[] training = Enumerable.Range(0, 80).Select(_ => BarAt(random, 0, 3)).ToArray();
            (Quad[] Image, Quad[] Target)[] test = Enumerable.Range(0, 200).Select(_ => BarAt(random, 3, 6)).ToArray();

            double Accuracy(ITrainingAugmentation augmentation)
            {
                IConvolutionalNetwork network = ConvolutionalNetworkTests.BarClassifier(OptimizerTypes.Adam, 0.01f);
                NetworkTrainer.Fit(network, training.Select(x => x.Image).ToArray(), training.Select(x => x.Target).ToArray(),
                                   new TrainingOptions { Epochs = 12, BatchSize = 4, Seed = 1, Augmentation = augmentation });
                return test.Count(x => ArgMax(network.Propagate(x.Image)) == ArgMax(x.Target)) / (double)test.Length;
            }

            double without = Accuracy(null);
            double with = Accuracy(new AugmentationPipeline(new SampleShape(1, 6, 6)) { new RandomTranslation(0.5f, PaddingMode.Wrap) });
            output.WriteLine($"without {without}, with {with}");
            Assert.True(with >= 0.95, $"with augmentation {with}");
            Assert.True(with > without + 0.1, $"without {without}, with {with}");
        }

        private static int ArgMax(Quad[] values) => Array.IndexOf(values, values.MaxBy(x => (float)x));
    }
}
