using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Generative
{
    /// <summary>
    /// A generator and a discriminator trained against each other. The discriminator learns from
    /// <see cref="IVectorNetwork.TrainOutputs"/> on real and generated samples together; the generator learns from
    /// <see cref="IVectorNetwork.TrainOutputs"/> on its latent vectors, whose loss passes every generated sample through
    /// a <see cref="GradientProbe"/> of the discriminator to get the gradient of the generator loss with respect to the
    /// sample, so the discriminator does not change in the generator step
    /// </summary>
    internal sealed class GenerativeAdversarialNetwork : IGenerativeAdversarialNetwork
    {
        private readonly IVectorNetwork probe;
        private readonly int repeat;
        private int discriminatorSteps;
        private float smoothing;
        private float clip;

        public GenerativeAdversarialNetwork(GanSettings settings, ReplayableRandom random = null)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Generator == null || settings.Discriminator == null)
                throw new ArgumentException("A generator and a discriminator are required", nameof(settings));
            if (ReferenceEquals(settings.Generator, settings.Discriminator))
                throw new ArgumentException("The generator and the discriminator must be different networks", nameof(settings));
            if (settings.Classes < 0) throw new ArgumentException("The number of classes must not be negative", nameof(settings));
            if (!Enum.IsDefined(settings.LossType)) throw new ArgumentException("Invalid loss type", nameof(settings));
            if (!Enum.IsDefined(settings.LatentDistribution)) throw new ArgumentException("Invalid latent distribution", nameof(settings));

            Generator = settings.Generator;
            Discriminator = settings.Discriminator;
            Classes = settings.Classes;
            LossType = settings.LossType;
            LatentDistribution = settings.LatentDistribution;
            LatentSize = Generator.InputSize - Classes;
            SampleSize = Generator.OutputSize;
            if (LatentSize < 1)
                throw new ArgumentException($"The generator takes {Generator.InputSize} values, which leaves no latent values besides the {Classes} of the label", nameof(settings));
            if (Discriminator.OutputSize != 1)
                throw new ArgumentException($"The discriminator must give one score, not {Discriminator.OutputSize}", nameof(settings));

            int extra = Discriminator.InputSize - SampleSize;
            repeat = Classes == 0 ? 0 : extra / Classes;
            bool fits = Classes == 0 ? extra == 0 : extra > 0 && extra % Classes == 0 && SampleSize % repeat == 0;
            if (!fits)
            {
                throw new ArgumentException(
                    $"The discriminator takes {Discriminator.InputSize} values but the samples have {SampleSize}" +
                    (Classes == 0 ? string.Empty : $" and the label {Classes} values (each once, or over a whole channel)"), nameof(settings));
            }

            DiscriminatorSteps = settings.DiscriminatorSteps;
            RealLabelSmoothing = settings.RealLabelSmoothing;
            WeightClip = settings.WeightClip;
            BatchOptions = settings.BatchOptions;
            probe = GenerativeNetworks.Probe(Discriminator);
            if (LossType == GanLossType.Wasserstein) _ = GenerativeNetworks.Tensors(Discriminator).Count();

            SetLearningRate(Generator, settings.GeneratorLearningRate, nameof(settings.GeneratorLearningRate));
            SetLearningRate(Discriminator, settings.DiscriminatorLearningRate, nameof(settings.DiscriminatorLearningRate));
            Random = random ?? ReplayableRandom.Create(settings.Seed);
        }

        private static void SetLearningRate(IVectorNetwork network, float? rate, string name)
        {
            if (rate is not float value) return;
            if (!float.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(name, value, "Must be a finite number, not negative");
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = value;
        }

        internal ReplayableRandom Random { get; }

        public IVectorNetwork Generator { get; }

        public IVectorNetwork Discriminator { get; }

        public int LatentSize { get; }

        public int SampleSize { get; }

        public int Classes { get; }

        public GanLossType LossType { get; }

        public LatentDistribution LatentDistribution { get; }

        public int DiscriminatorSteps
        {
            get => discriminatorSteps;
            set
            {
                if (value < 1) throw new ArgumentOutOfRangeException(nameof(value), value, "At least one discriminator step");
                discriminatorSteps = value;
            }
        }

        public float RealLabelSmoothing
        {
            get => smoothing;
            set
            {
                if (!(value >= 0 && value < 1)) throw new ArgumentOutOfRangeException(nameof(value), value, "Must be in [0, 1)");
                smoothing = value;
            }
        }

        public float WeightClip
        {
            get => clip;
            set
            {
                if (!(value > 0) || float.IsInfinity(value)) throw new ArgumentOutOfRangeException(nameof(value), value, "Must be a positive number");
                clip = value;
            }
        }

        public BatchOptions BatchOptions { get; set; }

        public Quad[] SampleLatent()
        {
            var latent = new Quad[LatentSize];
            for (int i = 0; i < latent.Length; i++)
            {
                latent[i] = (Quad)(LatentDistribution == LatentDistribution.Uniform ? (2 * Random.NextDouble()) - 1 : GenerativeNetworks.NextNormal(Random));
            }

            return latent;
        }

        public Quad[] Generate(Quad[] latent, int? label = null)
        {
            Quad[] input = GeneratorInput(latent, label, nameof(latent));
            return (Quad[])Generator.Propagate(input).Clone();
        }

        public Quad[][] Generate(int count, int? label = null)
        {
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
            GenerativeNetworks.CheckLabel(label, Classes, nameof(label));
            return Enumerable.Range(0, count).Select(_ => Generate(SampleLatent(), label ?? RandomLabel())).ToArray();
        }

        public Quad Discriminate(Quad[] sample, int? label = null)
        {
            return Discriminator.Propagate(DiscriminatorInput(sample, label, nameof(sample)))[0];
        }

        private int? RandomLabel() => Classes == 0 ? null : Random.Next(Classes);

        private Quad[] GeneratorInput(Quad[] latent, int? label, string name)
        {
            GradientUtils.CheckLength(latent, LatentSize, name);
            CheckConditional(label, name);
            return Classes == 0 ? (Quad[])latent.Clone() : GenerativeNetworks.Append(latent, GenerativeNetworks.OneHot(label, Classes), 1);
        }

        private Quad[] DiscriminatorInput(Quad[] sample, int? label, string name)
        {
            GradientUtils.CheckLength(sample, SampleSize, name);
            CheckConditional(label, name);
            return Classes == 0 ? (Quad[])sample.Clone() : GenerativeNetworks.Append(sample, GenerativeNetworks.OneHot(label, Classes), repeat);
        }

        private void CheckConditional(int? label, string name)
        {
            GenerativeNetworks.CheckLabel(label, Classes, name);
            if (Classes > 0 && label == null) throw new ArgumentException("A conditional GAN needs a label", name);
        }

        private int?[] Labels(IReadOnlyList<int> labels, int count, bool draw, string name)
        {
            if (labels == null)
            {
                if (Classes > 0 && !draw) throw new ArgumentException("A conditional GAN needs the labels of the samples", name);
                return Enumerable.Range(0, count).Select(_ => RandomLabel()).ToArray();
            }

            if (labels.Count != count) throw new ArgumentException($"Expected {count} labels but found {labels.Count}", name);
            foreach (int label in labels) GenerativeNetworks.CheckLabel(label, Classes, name);
            return labels.Select(x => (int?)x).ToArray();
        }

        public Quad TrainDiscriminator(IReadOnlyList<Quad[]> real, IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(real);
            if (real.Count == 0) throw new ArgumentException("At least one real sample is required", nameof(real));
            int?[] classes = Labels(labels, real.Count, draw: false, nameof(labels));
            Quad[][] fake = classes.Select(x => Generate(SampleLatent(), x)).ToArray();
            return TrainDiscriminator(real, fake, classes);
        }

        /// <summary>
        /// One discriminator step on real and generated samples, with the same labels
        /// </summary>
        internal Quad TrainDiscriminator(IReadOnlyList<Quad[]> real, IReadOnlyList<Quad[]> fake, IReadOnlyList<int?> labels)
        {
            int n = real.Count;
            Quad[][] inputs = real.Concat(fake).Select((x, i) => DiscriminatorInput(x, labels[i % n], nameof(real))).ToArray();
            double label = 1.0 - smoothing;
            Quad loss = Discriminator.TrainOutputs(inputs, (outputs, gradients) =>
            {
                double total = 0;
                for (int i = 0; i < outputs.Count; i++)
                {
                    (double value, double gradient) = i < n ? GanLosses.Real(LossType, outputs[i][0], label) : GanLosses.Fake(LossType, outputs[i][0]);
                    total += value / n;
                    gradients[i] = new[] { (Quad)(gradient / n) };
                }

                return (Quad)total;
            }, BatchOptions);

            if (LossType == GanLossType.Wasserstein) ClipWeights();
            return loss;
        }

        /// <summary>
        /// The discriminator loss of real and generated samples, without training
        /// </summary>
        internal double DiscriminatorLoss(IReadOnlyList<Quad[]> real, IReadOnlyList<Quad[]> fake, IReadOnlyList<int?> labels)
        {
            double total = 0, label = 1.0 - smoothing;
            for (int i = 0; i < real.Count; i++)
            {
                total += GanLosses.Real(LossType, Discriminate(real[i], labels[i]), label).Loss;
                total += GanLosses.Fake(LossType, Discriminate(fake[i], labels[i])).Loss;
            }

            return total / real.Count;
        }

        private void ClipWeights()
        {
            foreach (TensorValues tensor in GenerativeNetworks.Tensors(Discriminator))
            {
                Span<Quad> values = tensor();
                for (int i = 0; i < values.Length; i++) values[i] = Math.Clamp(values[i], -clip, clip);
            }
        }

        public Quad TrainGenerator(int count, IReadOnlyList<int> labels = null)
        {
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one sample");
            int?[] classes = Labels(labels, count, draw: true, nameof(labels));
            return TrainGenerator(Enumerable.Range(0, count).Select(_ => SampleLatent()).ToArray(), classes);
        }

        /// <summary>
        /// One generator step on the given latent vectors
        /// </summary>
        internal Quad TrainGenerator(IReadOnlyList<Quad[]> latents, IReadOnlyList<int?> labels)
        {
            int n = latents.Count;
            Quad[][] inputs = latents.Select((x, i) => GeneratorInput(x, labels[i], nameof(latents))).ToArray();
            return Generator.TrainOutputs(inputs, (outputs, gradients) =>
            {
                double total = 0;
                for (int i = 0; i < n; i++)
                {
                    Quad d = probe.Propagate(DiscriminatorInput(outputs[i], labels[i], nameof(latents)))[0];
                    (double value, double gradient) = GanLosses.Generator(LossType, d);
                    total += value / n;
                    Quad[] input = probe.BackpropagateGradient(new[] { (Quad)(gradient / n) });
                    gradients[i] = input.AsSpan(0, SampleSize).ToArray();
                }

                return (Quad)total;
            }, BatchOptions);
        }

        /// <summary>
        /// The mean generator loss of the latent vectors, without training
        /// </summary>
        internal double GeneratorLoss(IReadOnlyList<Quad[]> latents, IReadOnlyList<int?> labels)
        {
            double total = 0;
            for (int i = 0; i < latents.Count; i++)
            {
                total += GanLosses.Generator(LossType, Discriminate(Generate(latents[i], labels[i]), labels[i])).Loss;
            }

            return total / latents.Count;
        }

        public IReadOnlyList<GanEpochResult> Fit(IReadOnlyList<Quad[]> data, GanTrainingOptions options = null, IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(data);
            options ??= new GanTrainingOptions();
            GenerativeNetworks.CheckTraining(data.Count, labels, options);
            if (Classes > 0 && labels == null) throw new ArgumentException("A conditional GAN needs the labels of the samples", nameof(labels));

            Random shuffle = options.Seed is int seed ? new Random(seed) : Random;
            int[] order = Enumerable.Range(0, data.Count).ToArray();
            var history = new List<GanEpochResult>();
            int step = 0;
            for (int epoch = 1; epoch <= options.Epochs; epoch++)
            {
                if (options.Shuffle) GenerativeNetworks.Shuffle(order, shuffle);

                double discriminatorLoss = 0, generatorLoss = 0;
                int discriminatorCount = 0, generatorCount = 0;
                for (int start = 0; start < order.Length; start += options.BatchSize)
                {
                    int[] batch = order.Skip(start).Take(options.BatchSize).ToArray();
                    int[] batchLabels = labels == null ? null : batch.Select(i => labels[i]).ToArray();
                    discriminatorLoss += TrainDiscriminator(batch.Select(i => data[i]).ToArray(), batchLabels);
                    discriminatorCount++;

                    if (++step % DiscriminatorSteps != 0) continue;
                    generatorLoss += TrainGenerator(batch.Length, batchLabels);
                    generatorCount++;
                }

                var result = new GanEpochResult
                {
                    Epoch = epoch,
                    DiscriminatorLoss = (Quad)(discriminatorLoss / discriminatorCount),
                    GeneratorLoss = generatorCount == 0 ? 0 : (Quad)(generatorLoss / generatorCount),
                    DiscriminatorSteps = discriminatorCount,
                    GeneratorSteps = generatorCount
                };
                history.Add(result);
                if (options.EpochCompleted?.Invoke(result) == false) break;
            }

            return history;
        }
    }
}
