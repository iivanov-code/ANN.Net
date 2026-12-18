using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Utils;

namespace ANN.Net.Generative
{
    /// <summary>
    /// A denoiser with its noise schedule. The denoiser reads x_t, the step embedding and the one-hot label (all 0 for
    /// none), each conditioning value repeated over a channel; it learns from <see cref="IVectorNetwork.TrainOutputs"/>
    /// with the mean squared error of its prediction
    /// </summary>
    internal sealed class DiffusionModel : IDiffusionModel
    {
        private readonly DiffusionSchedule schedule;
        private readonly Quad[][] embeddings;
        private readonly int repeat;
        private float conditionDropout;
        private float sampleClip;

        public DiffusionModel(DiffusionSettings settings, ReplayableRandom random = null)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Denoiser == null) throw new ArgumentException("A denoiser is required", nameof(settings));
            if (settings.Steps < 1) throw new ArgumentException("At least one diffusion step is required", nameof(settings));
            if (settings.TimeEmbeddingSize < 2 || settings.TimeEmbeddingSize % 2 != 0)
                throw new ArgumentException("The time embedding needs an even number of values, at least 2", nameof(settings));
            if (settings.Classes < 0) throw new ArgumentException("The number of classes must not be negative", nameof(settings));
            if (!Enum.IsDefined(settings.Prediction)) throw new ArgumentException("Invalid prediction", nameof(settings));

            try
            {
                schedule = DiffusionSchedule.Create(settings.Schedule, settings.Steps, settings.BetaStart, settings.BetaEnd, settings.CosineOffset);
            }
            catch (ArgumentOutOfRangeException exception)
            {
                throw new ArgumentException($"Invalid noise schedule: {exception.Message}", nameof(settings), exception);
            }

            Denoiser = settings.Denoiser;
            BetaStart = settings.BetaStart;
            BetaEnd = settings.BetaEnd;
            CosineOffset = settings.CosineOffset;
            TimeEmbeddingSize = settings.TimeEmbeddingSize;
            Classes = settings.Classes;
            Prediction = settings.Prediction;
            SampleSize = Denoiser.OutputSize;

            int conditioning = TimeEmbeddingSize + Classes;
            int extra = Denoiser.InputSize - SampleSize;
            repeat = extra / conditioning;
            if (extra <= 0 || extra % conditioning != 0 || SampleSize % repeat != 0)
            {
                throw new ArgumentException(
                    $"The denoiser takes {Denoiser.InputSize} values and gives {SampleSize}, so it cannot read a sample of {SampleSize} values with " +
                    $"{conditioning} conditioning values ({TimeEmbeddingSize} of the step and {Classes} of the label), each once or over a whole channel", nameof(settings));
            }

            ConditionDropout = settings.ConditionDropout;
            SampleClip = settings.SampleClip;
            BatchOptions = settings.BatchOptions;
            embeddings = Enumerable.Range(0, settings.Steps).Select(t => SinusoidalEmbedding(t, TimeEmbeddingSize)).ToArray();
            Random = random ?? ReplayableRandom.Create(settings.Seed);
        }

        // the settings of the schedule, for saving
        internal float BetaStart { get; }

        internal float BetaEnd { get; }

        internal float CosineOffset { get; }

        internal ReplayableRandom Random { get; }

        internal DiffusionSchedule ScheduleValues => schedule;

        public IVectorNetwork Denoiser { get; }

        public IDiffusionSchedule Schedule => schedule;

        public int SampleSize { get; }

        public int TimeEmbeddingSize { get; }

        public int Classes { get; }

        public DiffusionPrediction Prediction { get; }

        public float ConditionDropout
        {
            get => conditionDropout;
            set
            {
                if (!(value >= 0 && value <= 1)) throw new ArgumentOutOfRangeException(nameof(value), value, "Must be in [0, 1]");
                conditionDropout = value;
            }
        }

        public float SampleClip
        {
            get => sampleClip;
            set
            {
                if (!(value >= 0) || float.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(value), value, "Must be 0 or a positive number");
                sampleClip = value;
            }
        }

        public BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// sin(t ω_i) for i below half, then cos(t ω_i), with ω_i = 10000^(-i / half)
        /// </summary>
        internal static Quad[] SinusoidalEmbedding(int step, int size)
        {
            int half = size / 2;
            var values = new Quad[size];
            for (int i = 0; i < half; i++)
            {
                double angle = step * Math.Exp(-Math.Log(10000) * i / half);
                values[i] = (Quad)Math.Sin(angle);
                values[half + i] = (Quad)Math.Cos(angle);
            }

            return values;
        }

        public Quad[] TimeEmbedding(int step)
        {
            CheckStep(step);
            return (Quad[])embeddings[step].Clone();
        }

        private void CheckStep(int step)
        {
            if (step < 0 || step >= schedule.Steps) throw new ArgumentOutOfRangeException(nameof(step), step, $"Steps are from 0 to {schedule.Steps - 1}");
        }

        public Quad[] AddNoise(Quad[] sample, int step, Quad[] noise)
        {
            GradientUtils.CheckLength(sample, SampleSize, nameof(sample));
            GradientUtils.CheckLength(noise, SampleSize, nameof(noise));
            CheckStep(step);

            double alphaBar = schedule.AlphaBars[step];
            double scale = Math.Sqrt(alphaBar), deviation = Math.Sqrt(1 - alphaBar);
            return sample.Select((x, i) => (Quad)((scale * x) + (deviation * noise[i]))).ToArray();
        }

        /// <summary>
        /// What the denoiser learns for a clean sample and its noise at step t
        /// </summary>
        private Quad[] Target(Quad[] sample, Quad[] noise, int step)
        {
            double alphaBar = schedule.AlphaBars[step];
            return Prediction switch
            {
                DiffusionPrediction.Noise => noise,
                DiffusionPrediction.Sample => sample,
                _ => sample.Select((x, i) => (Quad)((Math.Sqrt(alphaBar) * noise[i]) - (Math.Sqrt(1 - alphaBar) * x))).ToArray()
            };
        }

        private Quad[] DenoiserInput(ReadOnlySpan<Quad> noisy, int step, int? label)
        {
            Quad[] conditioning = Classes == 0 ? embeddings[step] : embeddings[step].Concat(GenerativeNetworks.OneHot(label, Classes)).ToArray();
            return GenerativeNetworks.Append(noisy, conditioning, repeat);
        }

        public Quad[] PredictNoise(Quad[] noisy, int step, int? label = null, float guidanceScale = 1)
        {
            GradientUtils.CheckLength(noisy, SampleSize, nameof(noisy));
            CheckStep(step);
            GenerativeNetworks.CheckLabel(label, Classes, nameof(label));
            if (!float.IsFinite(guidanceScale)) throw new ArgumentOutOfRangeException(nameof(guidanceScale), guidanceScale, "Must be a finite number");

            double[] x = noisy.Select(v => (double)v).ToArray();
            return Predict(x, step, label, guidanceScale).Select(v => (Quad)v).ToArray();
        }

        /// <summary>
        /// The noise in x_t, with classifier-free guidance for a label and a scale other than 1
        /// </summary>
        private double[] Predict(double[] noisy, int step, int? label, double guidanceScale)
        {
            Quad[] input = noisy.Select(v => (Quad)v).ToArray();
            double[] noise = NoiseOf(Denoiser.Propagate(DenoiserInput(input, step, label)), noisy, step);
            if (label == null || guidanceScale == 1) return noise;

            double[] unconditional = NoiseOf(Denoiser.Propagate(DenoiserInput(input, step, null)), noisy, step);
            for (int i = 0; i < noise.Length; i++) noise[i] = unconditional[i] + (guidanceScale * (noise[i] - unconditional[i]));
            return noise;
        }

        /// <summary>
        /// ε from the output of the denoiser: v gives ε = √(1 - ᾱ) x_t + √ᾱ v, and x₀ gives ε = (x_t - √ᾱ x₀) / √(1 - ᾱ)
        /// </summary>
        private double[] NoiseOf(Quad[] output, double[] noisy, int step)
        {
            double alphaBar = schedule.AlphaBars[step], scale = Math.Sqrt(alphaBar), deviation = Math.Sqrt(1 - alphaBar);
            var noise = new double[SampleSize];
            for (int i = 0; i < noise.Length; i++)
            {
                noise[i] = Prediction switch
                {
                    DiffusionPrediction.Noise => output[i],
                    DiffusionPrediction.Velocity => (deviation * noisy[i]) + (scale * output[i]),
                    _ => (noisy[i] - (scale * output[i])) / deviation
                };
            }

            return noise;
        }

        public Quad TrainBatch(IReadOnlyList<Quad[]> samples, IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(samples);
            if (samples.Count == 0) throw new ArgumentException("At least one sample is required", nameof(samples));
            if (labels != null && labels.Count != samples.Count) throw new ArgumentException("Every sample needs a label", nameof(labels));

            int n = samples.Count;
            var inputs = new Quad[n][];
            var targets = new Quad[n][];
            for (int s = 0; s < n; s++)
            {
                GradientUtils.CheckLength(samples[s], SampleSize, nameof(samples));
                int? label = labels?[s];
                GenerativeNetworks.CheckLabel(label, Classes, nameof(labels));

                int step = Random.Next(schedule.Steps);
                var noise = new Quad[SampleSize];
                for (int i = 0; i < noise.Length; i++) noise[i] = (Quad)GenerativeNetworks.NextNormal(Random);
                if (Classes > 0 && label != null && Random.NextDouble() < conditionDropout) label = null;

                inputs[s] = DenoiserInput(AddNoise(samples[s], step, noise), step, label);
                targets[s] = Target(samples[s], noise, step);
            }

            double divisor = (double)n * SampleSize;
            return Denoiser.TrainOutputs(inputs, (outputs, gradients) =>
            {
                double total = 0;
                for (int s = 0; s < outputs.Count; s++)
                {
                    var gradient = new Quad[SampleSize];
                    for (int i = 0; i < gradient.Length; i++)
                    {
                        double error = outputs[s][i] - (double)targets[s][i];
                        total += error * error;
                        gradient[i] = (Quad)(2 * error / divisor);
                    }

                    gradients[s] = gradient;
                }

                return (Quad)(total / divisor);
            }, BatchOptions);
        }

        public IReadOnlyList<DiffusionEpochResult> Fit(IReadOnlyList<Quad[]> data, DiffusionTrainingOptions options = null, IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(data);
            options ??= new DiffusionTrainingOptions();
            GenerativeNetworks.CheckTraining(data.Count, labels, options);

            Random shuffle = options.Seed is int seed ? new Random(seed) : Random;
            int[] order = Enumerable.Range(0, data.Count).ToArray();
            var history = new List<DiffusionEpochResult>();
            for (int epoch = 1; epoch <= options.Epochs; epoch++)
            {
                if (options.Shuffle) GenerativeNetworks.Shuffle(order, shuffle);

                double loss = 0;
                int steps = 0;
                for (int start = 0; start < order.Length; start += options.BatchSize)
                {
                    int[] batch = order.Skip(start).Take(options.BatchSize).ToArray();
                    loss += TrainBatch(batch.Select(i => data[i]).ToArray(), labels == null ? null : batch.Select(i => labels[i]).ToArray());
                    steps++;
                }

                var result = new DiffusionEpochResult { Epoch = epoch, Loss = (Quad)(loss / steps), Steps = steps };
                history.Add(result);
                if (options.EpochCompleted?.Invoke(result) == false) break;
            }

            return history;
        }

        public Quad[][] Sample(int count, int? label = null, float guidanceScale = 1)
        {
            CheckSampling(count, label, guidanceScale);
            return Enumerable.Range(0, count)
                             .Select(_ => ToQuads(DiffusionSampler.Ddpm(schedule, SampleSize, (x, t) => Predict(x, t, label, guidanceScale), Random, sampleClip)))
                             .ToArray();
        }

        public Quad[][] SampleDdim(int count, int steps, float eta = 0, int? label = null, float guidanceScale = 1)
        {
            CheckSampling(count, label, guidanceScale);
            if (steps < 1 || steps > schedule.Steps) throw new ArgumentOutOfRangeException(nameof(steps), steps, $"Between 1 and the {schedule.Steps} steps of the schedule");
            if (!(eta >= 0) || float.IsInfinity(eta)) throw new ArgumentOutOfRangeException(nameof(eta), eta, "Must not be negative");

            return Enumerable.Range(0, count)
                             .Select(_ => ToQuads(DiffusionSampler.Ddim(schedule, SampleSize, steps, eta, (x, t) => Predict(x, t, label, guidanceScale), Random, sampleClip)))
                             .ToArray();
        }

        private void CheckSampling(int count, int? label, float guidanceScale)
        {
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
            GenerativeNetworks.CheckLabel(label, Classes, nameof(label));
            if (!float.IsFinite(guidanceScale)) throw new ArgumentOutOfRangeException(nameof(guidanceScale), guidanceScale, "Must be a finite number");
        }

        private static Quad[] ToQuads(double[] values) => values.Select(v => (Quad)v).ToArray();
    }
}
