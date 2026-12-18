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
using Xunit;

namespace ANN.Net.Tests.Generative
{
    /// <summary>
    /// Noise schedules, DDPM and DDIM sampling and diffusion models built by <see cref="NetworkFactory.BuildDiffusion"/>
    /// </summary>
    public class DiffusionTests
    {
        private static (double Mean, double Deviation) Statistics(double[] values)
        {
            double mean = values.Average();
            return (mean, Math.Sqrt(values.Select(x => (x - mean) * (x - mean)).Average()));
        }

        private static double Normal(Random random)
        {
            double u = 1 - random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble());
        }

        [Fact]
        public void LinearScheduleMatchesItsClosedForm()
        {
            DiffusionSchedule schedule = DiffusionSchedule.Linear(1000, 1e-4, 0.02);

            Assert.Equal(1000, schedule.Steps);
            Assert.Equal(1e-4, schedule.Betas[0], 12);
            Assert.Equal(0.02, schedule.Betas[999], 12);
            Assert.Equal(1e-4 + (0.0199 * 500 / 999), schedule.Betas[500], 12);

            double product = 1;
            for (int t = 0; t < 1000; t++)
            {
                double beta = 1e-4 + ((0.02 - 1e-4) * t / 999);
                double previous = product;
                product *= 1 - beta;
                Assert.Equal(1 - beta, schedule.Alphas[t], 12);
                Assert.Equal(product, schedule.AlphaBars[t], 12);
                Assert.Equal(beta * (1 - previous) / (1 - product), schedule.PosteriorVariances[t], 12);
            }

            // the first step has no posterior noise, and ᾱ of DDPM's schedule ends near 4·10⁻⁵
            Assert.Equal(0, schedule.PosteriorVariances[0]);
            Assert.InRange(schedule.AlphaBars[999], 3e-5, 5e-5);
            Assert.Equal(Math.Exp(Enumerable.Range(0, 1000).Sum(t => Math.Log(1 - (1e-4 + ((0.02 - 1e-4) * t / 999))))), schedule.AlphaBars[999], 12);
        }

        [Fact]
        public void CosineScheduleFollowsTheSquaredCosine()
        {
            const int steps = 200;
            const double s = 0.008;
            DiffusionSchedule schedule = DiffusionSchedule.Cosine(steps, s);

            static double F(double t) => Math.Pow(Math.Cos(((t / steps) + s) / (1 + s) * Math.PI / 2), 2);

            // ᾱ_t = f(t + 1) / f(0) wherever β is not clipped (every step but the last)
            for (int t = 0; t < steps - 1; t++)
            {
                Assert.True(schedule.Betas[t] < DiffusionSchedule.MaxCosineBeta);
                Assert.Equal(F(t + 1) / F(0), schedule.AlphaBars[t], 10);
                Assert.Equal(1 - (schedule.AlphaBars[t] / (t == 0 ? 1 : schedule.AlphaBars[t - 1])), schedule.Betas[t], 10);
            }

            Assert.Equal(DiffusionSchedule.MaxCosineBeta, schedule.Betas[steps - 1]);
            Assert.True(schedule.AlphaBars[steps - 1] < 1e-6);

            // ᾱ falls by about half at the middle, as the cosine is designed to
            Assert.InRange(schedule.AlphaBars[(steps / 2) - 1], 0.45, 0.55);
        }

        [Fact]
        public void ForwardNoisingHasTheMomentsOfTheMarginal()
        {
            IDiffusionModel model = NetworkFactory.BuildDiffusion(new DiffusionSettings
            {
                Denoiser = GanTests.Dense(2 + 4, 2, 1),
                Steps = 100,
                TimeEmbeddingSize = 4,
                Seed = 1,
            });

            var random = new Random(2);
            Quad[] sample = { 1.5f, -2 };
            foreach (int step in new[] { 0, 30, 99 })
            {
                double alphaBar = model.Schedule.AlphaBars[step];
                Quad[][] noisy = Enumerable.Range(0, 20000)
                                           .Select(_ => model.AddNoise(sample, step, new[] { (Quad)Normal(random), (Quad)Normal(random) }))
                                           .ToArray();
                for (int i = 0; i < 2; i++)
                {
                    (double mean, double deviation) = Statistics(noisy.Select(x => (double)x[i]).ToArray());
                    double expectedDeviation = Math.Sqrt(1 - alphaBar);
                    Assert.Equal(Math.Sqrt(alphaBar) * sample[i], mean, 0.03 * Math.Max(expectedDeviation, 0.01) * 3);
                    Assert.Equal(expectedDeviation, deviation, 0.03 * expectedDeviation + 1e-4);
                }
            }

            // exactly √ᾱ x₀ + √(1 - ᾱ) ε
            Quad[] one = model.AddNoise(sample, 50, new Quad[] { 0.5f, -1 });
            double a = model.Schedule.AlphaBars[50];
            Assert.Equal((Math.Sqrt(a) * 1.5) + (Math.Sqrt(1 - a) * 0.5), one[0], 5);
            Assert.Equal((Math.Sqrt(a) * -2) - Math.Sqrt(1 - a), one[1], 5);
        }

        [Fact]
        public void TimeEmbeddingIsSinusoidal()
        {
            Quad[] embedding = DiffusionModel.SinusoidalEmbedding(37, 8);
            for (int i = 0; i < 4; i++)
            {
                double frequency = Math.Pow(10000, -i / 4.0);
                Assert.Equal(Math.Sin(37 * frequency), embedding[i], 5);
                Assert.Equal(Math.Cos(37 * frequency), embedding[4 + i], 5);
            }

            Assert.Equal(new Quad[] { 0, 0, 1, 1 }, DiffusionModel.SinusoidalEmbedding(0, 4));
        }

        /// <summary>
        /// For data that is always <c>point</c>, the noise in x_t is exactly (x_t - √ᾱ point) / √(1 - ᾱ)
        /// </summary>
        private static NoisePredictor PointOracle(DiffusionSchedule schedule, double[] point) => (x, t) =>
        {
            double a = schedule.AlphaBars[t];
            return x.Select((v, i) => (v - (Math.Sqrt(a) * point[i])) / Math.Sqrt(1 - a)).ToArray();
        };

        /// <summary>
        /// For data from N(m, s²) in every dimension, E[ε | x_t] = √(1 - ᾱ) (x_t - √ᾱ m) / (ᾱ s² + 1 - ᾱ)
        /// </summary>
        private static NoisePredictor GaussianOracle(DiffusionSchedule schedule, double mean, double deviation) => (x, t) =>
        {
            double a = schedule.AlphaBars[t];
            return x.Select(v => Math.Sqrt(1 - a) * (v - (Math.Sqrt(a) * mean)) / ((a * deviation * deviation) + 1 - a)).ToArray();
        };

        [Theory]
        [InlineData(NoiseScheduleType.Linear)]
        [InlineData(NoiseScheduleType.Cosine)]
        public void PerfectNoisePredictorReconstructsTheData(NoiseScheduleType type)
        {
            DiffusionSchedule schedule = DiffusionSchedule.Create(type, 100, 1e-4, 0.1, 0.008);
            double[] point = { 0.7, -1.2, 2.5 };
            var random = new Random(3);

            double[] ddpm = DiffusionSampler.Ddpm(schedule, 3, PointOracle(schedule, point), random, 0);
            double[] ddim = DiffusionSampler.Ddim(schedule, 3, 10, 0, PointOracle(schedule, point), random, 0);
            double[] noisyDdim = DiffusionSampler.Ddim(schedule, 3, 7, 1, PointOracle(schedule, point), random, 0);

            for (int i = 0; i < 3; i++)
            {
                Assert.Equal(point[i], ddpm[i], 9);
                Assert.Equal(point[i], ddim[i], 9);
                Assert.Equal(point[i], noisyDdim[i], 9);
            }
        }

        [Fact]
        public void PerfectNoisePredictorSamplesTheDistribution()
        {
            DiffusionSchedule schedule = DiffusionSchedule.Linear(1000, 1e-4, 0.02);
            NoisePredictor oracle = GaussianOracle(schedule, 1.5, 0.4);
            var random = new Random(4);

            foreach (Func<double[]> sampler in new Func<double[]>[]
            {
                () => DiffusionSampler.Ddpm(schedule, 4, oracle, random, 0),
                () => DiffusionSampler.Ddim(schedule, 4, 100, 0, oracle, random, 0),
                () => DiffusionSampler.Ddim(schedule, 4, 1000, 0, oracle, random, 0),
            })
            {
                double[] values = Enumerable.Range(0, 500).SelectMany(_ => sampler()).ToArray();
                (double mean, double deviation) = Statistics(values);
                Assert.Equal(1.5, mean, 0.04);
                Assert.Equal(0.4, deviation, 0.03);
            }
        }

        [Fact]
        public void DdimOverEveryStepWithEtaOneIsDdpm()
        {
            DiffusionSchedule schedule = DiffusionSchedule.Cosine(60, 0.008);
            NoisePredictor predictor = (x, t) => x.Select((v, i) => Math.Sin(v + t + i) / 2).ToArray();

            double[] ddpm = DiffusionSampler.Ddpm(schedule, 3, predictor, new Random(5), 0);
            double[] ddim = DiffusionSampler.Ddim(schedule, 3, 60, 1, predictor, new Random(5), 0);
            for (int i = 0; i < 3; i++) Assert.Equal(ddpm[i], ddim[i], 9);

            // clipping keeps the predicted clean samples, and so the last step, within the clip
            double[] clipped = DiffusionSampler.Ddpm(schedule, 3, (x, _) => x.Select(v => -10 * v).ToArray(), new Random(6), 0.5);
            Assert.All(clipped, x => Assert.InRange(x, -0.5, 0.5));
        }

        [Fact]
        public void DdimVisitsEvenlySpacedStepsEndingAtTheLast()
        {
            Assert.Equal(new[] { 9, 19, 29, 39, 49 }, DiffusionSampler.DdimSteps(50, 5));
            Assert.Equal(Enumerable.Range(0, 10).ToArray(), DiffusionSampler.DdimSteps(10, 10));
            Assert.Equal(new[] { 999 }, DiffusionSampler.DdimSteps(1000, 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => DiffusionSampler.DdimSteps(10, 11));
        }

        private static IDiffusionModel Model(DiffusionPrediction prediction, int classes = 0, int seed = 3)
        {
            IDiffusionModel model = NetworkFactory.BuildDiffusion(new DiffusionSettings
            {
                // 1 noisy value, 8 of the step embedding and the one-hot label
                Denoiser = GanTests.Dense(1 + 8 + classes, 1, 1, OptimizerTypes.Adam, hidden: 16, layers: 2),
                Steps = 50,
                BetaEnd = 0.2f,                  // ᾱ of the last step is 5·10⁻⁵ with 50 steps
                TimeEmbeddingSize = 8,
                Classes = classes,
                ConditionDropout = 0.2f,
                Prediction = prediction,
                Seed = seed,
            });
            foreach (LearningRateOptimizer optimizer in model.Denoiser.Optimizers) optimizer.LearningRate = 0.01f;
            return model;
        }

        private static (double Mean, double Deviation) Statistics(Quad[][] samples) => Statistics(samples.Select(x => (double)x[0]).ToArray());

        [Theory]
        [InlineData(DiffusionPrediction.Noise)]
        [InlineData(DiffusionPrediction.Velocity)]
        public void LearnsAOneDimensionalGaussian(DiffusionPrediction prediction)
        {
            var random = new Random(0);
            Quad[][] data = Enumerable.Range(0, 512).Select(_ => new[] { (Quad)(2 + (0.5 * Normal(random))) }).ToArray();
            IDiffusionModel model = Model(prediction);
            (double startMean, _) = Statistics(model.SampleDdim(300, 10));

            IReadOnlyList<DiffusionEpochResult> history = model.Fit(data, new DiffusionTrainingOptions { Epochs = 60, BatchSize = 64, Seed = 6 });
            Assert.Equal(60, history.Count);
            Assert.All(history, x => Assert.Equal(8, x.Steps));
            Assert.True(history[^1].Loss < history[0].Loss * 0.6f, $"loss {history[0].Loss} -> {history[^1].Loss}");

            (double mean, double deviation) = Statistics(model.Sample(500));
            Assert.True(Math.Abs(startMean - 2) > 1, $"sampling starts at {startMean}");
            Assert.Equal(2, mean, 0.15);
            Assert.Equal(0.5, deviation, 0.1);

            if (prediction != DiffusionPrediction.Velocity) return;

            // deterministic DDIM over half the steps; v-prediction keeps the clean sample well estimated at high noise
            (mean, deviation) = Statistics(model.SampleDdim(500, 25));
            Assert.Equal(2, mean, 0.2);
            Assert.Equal(0.5, deviation, 0.12);
        }

        [Fact]
        public void ClassifierFreeGuidanceFollowsTheLabel()
        {
            var random = new Random(1);
            int[] labels = Enumerable.Range(0, 512).Select(i => i % 2).ToArray();
            Quad[][] data = labels.Select(x => new[] { (Quad)((x == 0 ? -2 : 2) + (0.3 * Normal(random))) }).ToArray();
            IDiffusionModel model = Model(DiffusionPrediction.Velocity, classes: 2);

            model.Fit(data, new DiffusionTrainingOptions { Epochs = 40, BatchSize = 64, Seed = 2 }, labels);

            (double first, _) = Statistics(model.SampleDdim(200, 25, label: 0));
            (double second, _) = Statistics(model.SampleDdim(200, 25, label: 1, guidanceScale: 2));
            Assert.Equal(-2, first, 0.35);
            Assert.Equal(2, second, 0.35);

            // without a label the model samples both classes
            double[] unconditional = model.SampleDdim(200, 25).Select(x => (double)x[0]).ToArray();
            Assert.InRange(unconditional.Count(x => x < 0), 50, 150);
        }

        [Theory]
        [InlineData(DiffusionPrediction.Noise)]
        [InlineData(DiffusionPrediction.Velocity)]
        [InlineData(DiffusionPrediction.Sample)]
        public void PredictionsConvertToNoise(DiffusionPrediction prediction)
        {
            IDiffusionModel model = Model(prediction, classes: 3);
            Quad[] noisy = { 0.8f };
            const int step = 20;
            double a = model.Schedule.AlphaBars[step];
            Quad[] embedding = model.TimeEmbedding(step);

            double Output(int? label) => model.Denoiser.Propagate(noisy.Concat(embedding).Concat(Enumerable.Range(0, 3).Select(i => (Quad)(i == label ? 1 : 0))).ToArray())[0];

            double Noise(double output) => prediction switch
            {
                DiffusionPrediction.Noise => output,
                DiffusionPrediction.Velocity => (Math.Sqrt(1 - a) * 0.8f) + (Math.Sqrt(a) * output),
                _ => (0.8f - (Math.Sqrt(a) * output)) / Math.Sqrt(1 - a)
            };

            Assert.Equal(Noise(Output(null)), model.PredictNoise(noisy, step)[0], 5);
            Assert.Equal(Noise(Output(1)), model.PredictNoise(noisy, step, 1)[0], 5);

            // guidance: unconditional + w (conditional - unconditional)
            double expected = Noise(Output(null)) + (3 * (Noise(Output(2)) - Noise(Output(null))));
            Assert.Equal(expected, model.PredictNoise(noisy, step, 2, guidanceScale: 3)[0], 4);
        }

        [Fact]
        public void ConvolutionalDenoiserTrainsSavesAndLoads()
        {
            // 4 × 4 images; the 4 values of the step embedding are 4 more input channels
            IConvolutionalNetwork denoiser = GanTests.Convolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1 + 4, InputHeight = 4, InputWidth = 4,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new ConvolutionLayerSettings { Filters = 1, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity },
                },
                OutputDimension = 0,
                OptimizerType = OptimizerTypes.Adam,
            }, 4, 0.01f);

            IDiffusionModel model = NetworkFactory.BuildDiffusion(new DiffusionSettings
            {
                Denoiser = denoiser, Steps = 20, Schedule = NoiseScheduleType.Cosine, TimeEmbeddingSize = 4, SampleClip = 1, Seed = 5,
            });
            Assert.Equal(16, model.SampleSize);

            Quad[][] images = Enumerable.Range(0, 16).Select(i => Enumerable.Range(0, 16).Select(p => (Quad)(p / 4 == i % 4 ? 1 : -1)).ToArray()).ToArray();
            IReadOnlyList<DiffusionEpochResult> history = model.Fit(images, new DiffusionTrainingOptions { Epochs = 4, BatchSize = 8 });
            Assert.All(history, x => Assert.True(float.IsFinite(x.Loss)));

            Quad[][] samples = model.SampleDdim(2, 5);
            Assert.All(samples, x => Assert.Equal(16, x.Length));
            Assert.All(samples.SelectMany(x => x), x => Assert.InRange((float)x, -1, 1));

            using var stream = new MemoryStream();
            ModelSerializer.Save(model, stream, new SaveOptions { OptimizerState = true });
            stream.Position = 0;
            IDiffusionModel loaded = ModelSerializer.LoadDiffusion(stream);

            Assert.Equal(NoiseScheduleType.Cosine, loaded.Schedule.Type);
            Assert.Equal(model.Schedule.AlphaBars, loaded.Schedule.AlphaBars);
            Assert.Equal(1, loaded.SampleClip);
            Assert.Equal(model.PredictNoise(images[1], 7), loaded.PredictNoise(images[1], 7));

            // the random numbers and the optimizers continue where they were
            Assert.Equal(model.SampleDdim(1, 4), loaded.SampleDdim(1, 4));
            Assert.Equal(model.TrainBatch(images.Take(4).ToArray()), loaded.TrainBatch(images.Take(4).ToArray()));
            Assert.Equal(model.PredictNoise(images[2], 3), loaded.PredictNoise(images[2], 3));
        }

        [Fact]
        public void RejectsDenoisersThatDoNotFit()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildDiffusion(new DiffusionSettings { Denoiser = GanTests.Dense(1 + 16, 2, 1) }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildDiffusion(new DiffusionSettings { Denoiser = GanTests.Dense(2, 1, 1), TimeEmbeddingSize = 1 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildDiffusion(new DiffusionSettings { Denoiser = GanTests.Dense(1 + 16, 1, 1), BetaEnd = 2 }));

            IDiffusionModel model = Model(DiffusionPrediction.Noise);
            Assert.Throws<ArgumentException>(() => model.PredictNoise(new Quad[] { 0 }, 3, label: 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.SampleDdim(1, 51));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.AddNoise(new Quad[] { 0 }, 50, new Quad[] { 0 }));
        }
    }
}
