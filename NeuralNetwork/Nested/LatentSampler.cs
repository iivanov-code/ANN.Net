using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Nested
{
    /// <summary>
    /// Reparameterization of a variational autoencoder: z = μ + σ · ε with σ = e^(ln σ² / 2) and ε from N(0, 1), so the
    /// gradient reaches μ and ln σ² through a fixed ε. Log-variances are clipped to ±<see cref="LogVarianceLimit"/>
    /// before e^ is taken; a clipped value gets no gradient
    /// </summary>
    internal sealed class LatentSampler : ILatentSampler
    {
        internal const double LogVarianceLimit = 30;

        private readonly List<LearningRateOptimizer> optimizers = new List<LearningRateOptimizer>();
        private readonly Random random;
        private readonly Quad[] mean;
        private readonly Quad[] logVariance;
        private readonly Quad[] deviation;
        private readonly Quad[] noise;
        private readonly bool[] clipped;
        private bool propagated;
        private float weight;

        public LatentSampler(int latentSize, float kullbackLeiblerWeight, int? seed)
        {
            if (latentSize < 1) throw new ArgumentException("At least one latent value is required", nameof(latentSize));

            LatentSize = latentSize;
            KullbackLeiblerWeight = kullbackLeiblerWeight;
            random = seed.HasValue ? new Random(seed.Value) : new Random(NetworkUtils.Rand.Next());
            mean = new Quad[latentSize];
            logVariance = new Quad[latentSize];
            deviation = new Quad[latentSize];
            noise = new Quad[latentSize];
            clipped = new bool[latentSize];
        }

        public int LatentSize { get; }

        public float KullbackLeiblerWeight
        {
            get => weight;
            set
            {
                if (!float.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(nameof(value), "The weight must be finite and not negative");
                weight = value;
            }
        }

        public bool Sampling { get; set; } = true;

        public Quad LastKullbackLeibler { get; private set; }

        public int InputSize => 2 * LatentSize;

        public int OutputSize => LatentSize;

        public long ParameterCount => 0;

        public ICollection<LearningRateOptimizer> Optimizers => optimizers;

        public Quad[] Propagate(params Quad[] values)
        {
            GradientUtils.CheckLength(values, InputSize, nameof(values));

            var latent = new Quad[LatentSize];
            double divergence = 0;
            for (int i = 0; i < LatentSize; i++)
            {
                double value = values[LatentSize + i];
                clipped[i] = Math.Abs(value) > LogVarianceLimit;
                value = Math.Clamp(value, -LogVarianceLimit, LogVarianceLimit);

                double sigma = Math.Exp(value / 2);
                double epsilon = Sampling ? NextNormal() : 0;
                mean[i] = values[i];
                logVariance[i] = (Quad)value;
                deviation[i] = (Quad)sigma;
                noise[i] = (Quad)epsilon;
                latent[i] = (Quad)(values[i] + (sigma * epsilon));
                divergence += ((double)values[i] * values[i]) + (sigma * sigma) - value - 1;
            }

            LastKullbackLeibler = (Quad)(divergence / 2);
            propagated = true;
            return latent;
        }

        /// <summary>
        /// ∂/∂μ = g + w μ and ∂/∂ln σ² = g ε σ / 2 + w (σ² - 1) / 2, with g the gradient of z and w the weight of KL
        /// </summary>
        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputSize, nameof(outputGradients));
            if (!propagated) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            var gradients = new Quad[InputSize];
            for (int i = 0; i < LatentSize; i++)
            {
                double sigma = deviation[i];
                gradients[i] = (Quad)(outputGradients[i] + ((double)weight * mean[i]));
                gradients[LatentSize + i] = clipped[i]
                    ? 0
                    : (Quad)((outputGradients[i] * (double)noise[i] * sigma / 2) + (weight * ((sigma * sigma) - 1) / 2));
            }

            return gradients;
        }

        public Quad[] StandardNormal(int count)
        {
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count));
            var values = new Quad[count];
            for (int i = 0; i < count; i++) values[i] = (Quad)NextNormal();
            return values;
        }

        private double NextNormal()
        {
            // Box-Muller
            double u = 1 - random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble());
        }
    }
}
