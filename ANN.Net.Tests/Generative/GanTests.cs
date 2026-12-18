using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Generative;
using ANN.Net.IdentityGenerators;
using ANN.Net.Matrix;
using ANN.Net.Optimizers;
using Xunit;

namespace ANN.Net.Tests.Generative
{
    /// <summary>
    /// Generative adversarial networks built by <see cref="NetworkFactory.BuildGan"/>
    /// </summary>
    public class GanTests
    {
        internal static IMatrixNetwork Dense(int inputs, int outputs, int seed, OptimizerTypes optimizer = OptimizerTypes.Normal, int hidden = 0,
                                             ActivationTypes hiddenActivation = ActivationTypes.HyperbolicTangens, int layers = 1)
        {
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(seed))
            {
                var settings = new NetworkSettings
                {
                    LossType = LossFunctionTypes.Squared,
                    IdentityGenerator = new IncrementalGenerator(),
                    InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                    OutputSettings = new OutputLayerSettings
                    {
                        NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Identity, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
                    }
                };

                if (hidden == 0) return NetworkFactory.BuildMatrixFFN(settings);
                return NetworkFactory.BuildMatrixFFN(settings, new RecurrentLayerSettings
                {
                    NeuronsCount = (ushort)hidden, LayersCount = (ushort)layers, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                    ActivationType = hiddenActivation, HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
                });
            }
        }

        private static GenerativeAdversarialNetwork TinyGan(GanLossType loss, int classes = 0, float smoothing = 0)
        {
            return (GenerativeAdversarialNetwork)NetworkFactory.BuildGan(new GanSettings
            {
                Generator = Dense(2 + classes, 2, 1, hidden: 3),
                Discriminator = Dense(2 + classes, 1, 2, hidden: 4),
                Classes = classes,
                LossType = loss,
                RealLabelSmoothing = smoothing,
                GeneratorLearningRate = 0.01f,
                DiscriminatorLearningRate = 0.01f,
                WeightClip = 10,
                Seed = 3,
            });
        }

        internal static List<Quad[]> Weights(IVectorNetwork network) =>
            GenerativeNetworks.Tensors(network).Select(x => x().ToArray()).ToList();

        private static double MaxDifference(IReadOnlyList<Quad[]> a, IReadOnlyList<Quad[]> b) =>
            a.Zip(b, (x, y) => x.Zip(y, (p, q) => Math.Abs((double)p - q)).Max()).Max();

        private static Quad[][] Vectors(int count, int size, int seed, double scale = 1)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)(scale * ((2 * random.NextDouble()) - 1))).ToArray()).ToArray();
        }

        /// <summary>
        /// The step of every weight of plain gradient descent, -rate · gradient, against central differences of the loss
        /// </summary>
        private static void CheckStep(IMatrixNetwork network, Func<double> loss, Action step, float rate)
        {
            var layers = ((MatrixNetwork)network).Layers;
            var expected = new List<double>();
            const float h = 1e-2f;
            foreach (Quad[] values in layers.SelectMany(x => x.Bias == null ? new[] { x.Weights } : new[] { x.Weights, x.Bias }))
            {
                for (int i = 0; i < values.Length; i++)
                {
                    Quad original = values[i];
                    values[i] = original + h;
                    double plus = loss();
                    values[i] = original - h;
                    double minus = loss();
                    values[i] = original;
                    expected.Add((plus - minus) / (2 * h));
                }
            }

            List<Quad[]> before = Weights(network);
            step();
            List<double> actual = before.Zip(Weights(network), (b, a) => b.Zip(a, (x, y) => ((double)x - y) / rate)).SelectMany(x => x).ToList();

            Assert.Equal(expected.Count, actual.Count);
            Assert.Contains(expected, x => Math.Abs(x) > 1e-3);
            for (int i = 0; i < expected.Count; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) < 2e-3 + (0.02 * Math.Abs(expected[i])), $"weight {i}: {actual[i]} instead of {expected[i]}");
            }
        }

        [Theory]
        [InlineData(GanLossType.NonSaturating, 0)]
        [InlineData(GanLossType.Minimax, 0)]
        [InlineData(GanLossType.LeastSquares, 0)]
        [InlineData(GanLossType.Hinge, 0)]
        [InlineData(GanLossType.Wasserstein, 0)]
        [InlineData(GanLossType.NonSaturating, 3)]
        public void GeneratorStepFollowsTheGradientThroughTheDiscriminator(GanLossType type, int classes)
        {
            GenerativeAdversarialNetwork gan = TinyGan(type, classes);
            Quad[][] latents = Vectors(5, 2, 4, 1.5);
            int?[] labels = Enumerable.Range(0, 5).Select(i => classes == 0 ? (int?)null : i % classes).ToArray();
            List<Quad[]> discriminator = Weights(gan.Discriminator);

            CheckStep((IMatrixNetwork)gan.Generator, () => gan.GeneratorLoss(latents, labels), () => gan.TrainGenerator(latents, labels), 0.01f);

            // the discriminator only passed the gradient on
            Assert.Equal(0, MaxDifference(discriminator, Weights(gan.Discriminator)));
        }

        [Theory]
        [InlineData(GanLossType.NonSaturating, 0, 0)]
        [InlineData(GanLossType.NonSaturating, 0, 0.1f)]
        [InlineData(GanLossType.Minimax, 0, 0)]
        [InlineData(GanLossType.LeastSquares, 0, 0.2f)]
        [InlineData(GanLossType.Hinge, 0, 0)]
        [InlineData(GanLossType.Wasserstein, 0, 0)]
        [InlineData(GanLossType.Hinge, 2, 0)]
        public void DiscriminatorStepFollowsTheGradientOfItsLoss(GanLossType type, int classes, float smoothing)
        {
            GenerativeAdversarialNetwork gan = TinyGan(type, classes, smoothing);
            Quad[][] real = Vectors(4, 2, 5, 2);
            Quad[][] fake = Vectors(4, 2, 6, 0.3);
            int?[] labels = Enumerable.Range(0, 4).Select(i => classes == 0 ? (int?)null : i % classes).ToArray();
            List<Quad[]> generator = Weights(gan.Generator);

            CheckStep((IMatrixNetwork)gan.Discriminator, () => gan.DiscriminatorLoss(real, fake, labels), () => gan.TrainDiscriminator(real, fake, labels), 0.01f);

            Assert.Equal(0, MaxDifference(generator, Weights(gan.Generator)));
        }

        [Fact]
        public void StepsLeaveTheOtherNetworkAndItsOptimizersUntouched()
        {
            GenerativeAdversarialNetwork Build() => (GenerativeAdversarialNetwork)NetworkFactory.BuildGan(new GanSettings
            {
                Generator = Dense(2, 2, 1, OptimizerTypes.Adam, hidden: 6),
                Discriminator = Dense(2, 1, 2, OptimizerTypes.Adam, hidden: 6),
                GeneratorLearningRate = 0.01f,
                DiscriminatorLearningRate = 0.02f,
                Seed = 4,
            });

            GenerativeAdversarialNetwork gan = Build(), twin = Build();
            Quad[][] real = Vectors(8, 2, 7), fake = Vectors(8, 2, 8), latents = Vectors(8, 2, 9);
            var labels = new int?[8];

            // a discriminator step first, so its Adam moments are not zero
            gan.TrainDiscriminator(real, fake, labels);
            twin.TrainDiscriminator(real, fake, labels);

            List<Quad[]> discriminator = Weights(gan.Discriminator);
            gan.TrainGenerator(latents, labels);
            gan.TrainGenerator(8);
            Assert.Equal(0, MaxDifference(discriminator, Weights(gan.Discriminator)));
            Assert.NotEqual(0, MaxDifference(Weights(twin.Generator), Weights(gan.Generator)));

            List<Quad[]> generator = Weights(gan.Generator);
            gan.TrainDiscriminator(real);
            Assert.Equal(0, MaxDifference(generator, Weights(gan.Generator)));

            // the twin's discriminator never passed a gradient to a generator: had the generator steps changed the
            // moments or step counts of the discriminator's optimizers, the same step would now move it differently
            gan = Build();
            twin = Build();
            gan.TrainDiscriminator(real, fake, labels);
            twin.TrainDiscriminator(real, fake, labels);
            gan.TrainGenerator(latents, labels);
            gan.TrainDiscriminator(real, fake, labels);
            twin.TrainDiscriminator(real, fake, labels);
            Assert.Equal(0, MaxDifference(Weights(twin.Discriminator), Weights(gan.Discriminator)));
        }

        internal static double Gaussian(Random random)
        {
            double u = 1 - random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble());
        }

        [Fact]
        public void LearnsAOneDimensionalGaussian()
        {
            var random = new Random(0);
            Quad[][] data = Enumerable.Range(0, 512).Select(_ => new[] { (Quad)(2 + (0.5 * Gaussian(random))) }).ToArray();

            // two time-scale update rule: the discriminator learns three times as fast
            IGenerativeAdversarialNetwork gan = NetworkFactory.BuildGan(new GanSettings
            {
                Generator = Dense(1, 1, 1, OptimizerTypes.RMSprop, hidden: 8),
                Discriminator = Dense(1, 1, 2, OptimizerTypes.RMSprop, hidden: 16, hiddenActivation: ActivationTypes.LeakyRELU),
                GeneratorLearningRate = 0.001f,
                DiscriminatorLearningRate = 0.003f,
                Seed = 5,
            });

            (double Mean, double Deviation) Statistics()
            {
                double[] values = gan.Generate(1000).Select(x => (double)x[0]).ToArray();
                double mean = values.Average();
                return (mean, Math.Sqrt(values.Select(x => (x - mean) * (x - mean)).Average()));
            }

            (double startMean, _) = Statistics();
            var seen = new List<GanEpochResult>();
            IReadOnlyList<GanEpochResult> history = gan.Fit(data, new GanTrainingOptions
            {
                Epochs = 80,
                BatchSize = 64,
                Seed = 6,
                EpochCompleted = x =>
                {
                    seen.Add(x);
                    return true;
                }
            });

            Assert.Equal(80, history.Count);
            Assert.Equal(history, seen);
            Assert.All(history, x => Assert.Equal(8, x.DiscriminatorSteps));
            Assert.All(history, x => Assert.Equal(8, x.GeneratorSteps));

            (double mean, double deviation) = Statistics();
            Assert.True(Math.Abs(startMean - 2) > 1, $"the generator starts at {startMean}");
            Assert.Equal(2, mean, 0.2);
            Assert.Equal(0.5, deviation, 0.15);

            // at the equilibrium the discriminator cannot tell: its loss is near 2 ln 2
            Assert.Equal(2 * Math.Log(2), history[^1].DiscriminatorLoss, 0.15);
        }

        [Fact]
        public void FitStopsWhenTheCallbackSaysSoAndCountsDiscriminatorSteps()
        {
            IGenerativeAdversarialNetwork gan = TinyGan(GanLossType.Wasserstein);
            gan.DiscriminatorSteps = 3;
            Quad[][] data = Vectors(20, 2, 3);
            IReadOnlyList<GanEpochResult> history = gan.Fit(data, new GanTrainingOptions { Epochs = 5, BatchSize = 4, EpochCompleted = x => x.Epoch < 2 });

            Assert.Equal(2, history.Count);
            Assert.Equal(5, history[0].DiscriminatorSteps);
            Assert.Equal(1, history[0].GeneratorSteps);   // after the third batch
            Assert.Equal(2, history[1].GeneratorSteps);   // after the sixth and the ninth
        }

        [Fact]
        public void WassersteinCriticWeightsAreClipped()
        {
            var gan = (GenerativeAdversarialNetwork)NetworkFactory.BuildGan(new GanSettings
            {
                Generator = Dense(2, 2, 1, hidden: 3),
                Discriminator = Dense(2, 1, 2, hidden: 4),
                LossType = GanLossType.Wasserstein,
                WeightClip = 0.05f,
                DiscriminatorLearningRate = 0.5f,
                Seed = 1,
            });

            gan.TrainDiscriminator(Vectors(6, 2, 2, 3));
            List<Quad[]> weights = Weights(gan.Discriminator);
            Assert.All(weights.SelectMany(x => x), x => Assert.InRange((float)x, -0.05f, 0.05f));
            Assert.Contains(weights.SelectMany(x => x), x => Math.Abs(x) == 0.05f);
        }

        internal static IConvolutionalNetwork Convolutional(ConvolutionalNetworkSettings settings, int seed, float rate)
        {
            settings.Seed = seed;
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
            return network;
        }

        [Fact]
        public void ConvolutionalDiscriminatorPassesExactGradientsWithoutChanging()
        {
            IConvolutionalNetwork discriminator = Convolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 4, InputWidth = 4,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.LeakyRELU },
                    new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, Stride = 2, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                },
                OutputDimension = 1,
                OptimizerType = OptimizerTypes.Adam,
            }, 3, 0.1f);

            IVectorNetwork probe = GenerativeNetworks.Probe(discriminator);
            Quad[] input = Vectors(1, 32, 4)[0];
            List<Quad[]> weights = Weights(discriminator);

            Quad output = probe.Propagate(input)[0];
            Assert.Equal(discriminator.Propagate(input)[0], output);
            Quad[] gradient = probe.BackpropagateGradient(new Quad[] { 1 });
            const float h = 1e-2f;
            for (int i = 0; i < input.Length; i++)
            {
                Quad[] plus = (Quad[])input.Clone(), minus = (Quad[])input.Clone();
                plus[i] += h;
                minus[i] -= h;
                double expected = ((double)discriminator.Propagate(plus)[0] - discriminator.Propagate(minus)[0]) / (2 * h);
                Assert.True(Math.Abs(expected - gradient[i]) < 2e-3 + (0.02 * Math.Abs(expected)), $"input {i}: {gradient[i]} instead of {expected}");
            }

            Assert.Equal(0, MaxDifference(weights, Weights(discriminator)));
        }

        [Fact]
        public void ConditionalConvolutionalGanTrainsSavesAndLoads()
        {
            const int latent = 4, classes = 2;

            // DCGAN: the generator enlarges a dense 8 × 2 × 2 image with a transposed convolution, the discriminator reads
            // the image with the label as two more channels
            IConvolutionalNetwork generator = Convolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = latent + classes, InputHeight = 1, InputWidth = 1,
                Layers =
                {
                    new DenseLayerSettings { NeuronsCount = 8 * 2 * 2, ActivationType = ActivationTypes.RELU },
                    new ReshapeLayerSettings(8, 2, 2),
                    new TransposedConvolutionLayerSettings { Filters = 1, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                },
                OutputDimension = 0,
                OptimizerType = OptimizerTypes.Adam,
            }, 1, 0.002f);
            IConvolutionalNetwork discriminator = Convolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1 + classes, InputHeight = 4, InputWidth = 4,
                Layers = { new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Stride = 2, Padding = 1, ActivationType = ActivationTypes.LeakyRELU } },
                OutputDimension = 1,
                OptimizerType = OptimizerTypes.Adam,
            }, 2, 0.002f);

            IGenerativeAdversarialNetwork gan = NetworkFactory.BuildGan(new GanSettings
            {
                Generator = generator, Discriminator = discriminator, Classes = classes, LossType = GanLossType.Hinge, RealLabelSmoothing = 0.1f, Seed = 7,
            });
            Assert.Equal(latent, gan.LatentSize);
            Assert.Equal(16, gan.SampleSize);

            // horizontal (label 0) and vertical (label 1) bars
            Quad[][] images = Enumerable.Range(0, 16).Select(i => Enumerable.Range(0, 16).Select(p => (Quad)((i % 2 == 0 ? p / 4 : p % 4) == (i / 2) % 4 ? 1 : -1)).ToArray()).ToArray();
            int[] labels = Enumerable.Range(0, 16).Select(i => i % 2).ToArray();
            IReadOnlyList<GanEpochResult> history = gan.Fit(images, new GanTrainingOptions { Epochs = 3, BatchSize = 8 }, labels);
            Assert.All(history, x => Assert.True(float.IsFinite(x.DiscriminatorLoss) && float.IsFinite(x.GeneratorLoss)));

            List<Quad[]> before = Weights(discriminator);
            gan.TrainGenerator(4, new[] { 0, 1, 1, 0 });
            Assert.Equal(0, MaxDifference(before, Weights(discriminator)));

            Quad[][] generated = gan.Generate(3, label: 1);
            Assert.All(generated, x => Assert.All(x, v => Assert.InRange((float)v, -1, 1)));
            Assert.Throws<ArgumentException>(() => gan.Generate(gan.SampleLatent()));
            Assert.Throws<ArgumentOutOfRangeException>(() => gan.Generate(1, label: 2));

            using var stream = new MemoryStream();
            ModelSerializer.Save(gan, stream, new SaveOptions { OptimizerState = true });
            stream.Position = 0;
            IGenerativeAdversarialNetwork loaded = ModelSerializer.LoadGan(stream);

            Assert.Equal(GanLossType.Hinge, loaded.LossType);
            Assert.Equal(classes, loaded.Classes);
            Assert.Equal(0.1f, loaded.RealLabelSmoothing);
            Assert.IsAssignableFrom<IConvolutionalNetwork>(loaded.Generator);
            Quad[] z = Vectors(1, latent, 9)[0];
            Assert.Equal(gan.Generate(z, 1), loaded.Generate(z, 1));
            Assert.Equal(gan.Discriminate(images[0], 0), loaded.Discriminate(images[0], 0));

            // the random numbers continue where they were, and so does training with the saved optimizer state
            Assert.Equal(gan.Generate(2, 0), loaded.Generate(2, 0));
            gan.TrainDiscriminator(images.Take(4).ToArray(), labels.Take(4).ToArray());
            loaded.TrainDiscriminator(images.Take(4).ToArray(), labels.Take(4).ToArray());
            Assert.Equal(0, MaxDifference(Weights(gan.Discriminator), Weights(loaded.Discriminator)));
        }

        [Fact]
        public void RejectsNetworksThatDoNotFit()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGan(new GanSettings { Generator = Dense(2, 2, 1), Discriminator = Dense(2, 2, 2) }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGan(new GanSettings { Generator = Dense(2, 3, 1), Discriminator = Dense(2, 1, 2) }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildGan(new GanSettings { Generator = Dense(2, 2, 1), Discriminator = Dense(3, 1, 2), Classes = 2 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkFactory.BuildGan(new GanSettings { Generator = Dense(2, 2, 1), Discriminator = Dense(2, 1, 2), RealLabelSmoothing = 1 }));

            // a neuron network cannot pass a gradient without learning
            INetwork neurons = NetworkFactory.BuildFFN(new NetworkSettings
            {
                IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 1, ActivationType = ActivationTypes.Identity },
            }, (RecurrentLayerSettings)null);
            Assert.Throws<NotSupportedException>(() => NetworkFactory.BuildGan(new GanSettings { Generator = Dense(2, 2, 1), Discriminator = NetworkFactory.AsVectorNetwork(neurons) }));

            IGenerativeAdversarialNetwork gan = TinyGan(GanLossType.NonSaturating, classes: 2);
            Assert.Throws<ArgumentException>(() => gan.TrainDiscriminator(Vectors(2, 2, 1)));
            Assert.Throws<ArgumentException>(() => gan.Fit(Vectors(2, 2, 1)));
        }
    }
}
