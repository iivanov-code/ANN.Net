using System;
using System.Collections.Generic;

namespace ANN.Net.Generative
{
    /// <summary>
    /// Predicts the noise ε in the noisy sample x_t of step t
    /// </summary>
    internal delegate double[] NoisePredictor(double[] noisy, int step);

    /// <summary>
    /// DDPM and DDIM sampling with any noise predictor, in double precision
    /// </summary>
    internal static class DiffusionSampler
    {
        /// <summary>
        /// DDPM ancestral sampling (Ho et al. 2020) from x_T ~ N(0, I): x̂₀ = (x_t - √(1 - ᾱ_t) ε̂) / √ᾱ_t (clipped to
        /// ±<paramref name="clip"/> unless it is 0), then x_(t-1) = μ̃_t + √β̃_t z with the posterior mean
        /// μ̃_t = β_t √ᾱ_(t-1) / (1 - ᾱ_t) x̂₀ + (1 - ᾱ_(t-1)) √α_t / (1 - ᾱ_t) x_t, and no noise in the last step
        /// </summary>
        public static double[] Ddpm(DiffusionSchedule schedule, int size, NoisePredictor predict, Random random, double clip)
        {
            double[] x = Noise(size, random);
            for (int t = schedule.Steps - 1; t >= 0; t--)
            {
                double alphaBar = schedule.AlphaBar(t), previous = schedule.AlphaBar(t - 1);
                double[] sample = PredictSample(x, alphaBar, predict(x, t), clip);

                double sampleWeight = schedule.Betas[t] * Math.Sqrt(previous) / (1 - alphaBar);
                double noisyWeight = (1 - previous) * Math.Sqrt(schedule.Alphas[t]) / (1 - alphaBar);
                double deviation = Math.Sqrt(schedule.PosteriorVariances[t]);
                var next = new double[size];
                for (int i = 0; i < size; i++)
                {
                    next[i] = (sampleWeight * sample[i]) + (noisyWeight * x[i]);
                    if (t > 0) next[i] += deviation * GenerativeNetworks.NextNormal(random);
                }

                x = next;
            }

            return x;
        }

        /// <summary>
        /// The steps DDIM visits, in increasing order: round((i + 1) · T / n) - 1 for i from 0 to n - 1, so the last is T - 1
        /// </summary>
        public static int[] DdimSteps(int steps, int count)
        {
            if (count < 1 || count > steps) throw new ArgumentOutOfRangeException(nameof(count), count, $"Between 1 and the {steps} steps of the schedule");

            var result = new int[count];
            for (int i = 0; i < count; i++) result[i] = (int)Math.Round((i + 1) * (double)steps / count, MidpointRounding.AwayFromZero) - 1;
            return result;
        }

        /// <summary>
        /// DDIM (Song et al. 2021) over <paramref name="count"/> steps from x_T ~ N(0, I): from step t to the previous
        /// visited step s (ᾱ_s = 1 after the first), x_s = √ᾱ_s x̂₀ + √(1 - ᾱ_s - σ²) ε̂ + σ z with
        /// σ = η √((1 - ᾱ_s) / (1 - ᾱ_t)) √(1 - ᾱ_t / ᾱ_s)
        /// </summary>
        public static double[] Ddim(DiffusionSchedule schedule, int size, int count, double eta, NoisePredictor predict, Random random, double clip)
        {
            if (!(eta >= 0) || double.IsInfinity(eta)) throw new ArgumentOutOfRangeException(nameof(eta), eta, "Must not be negative");

            IReadOnlyList<int> steps = DdimSteps(schedule.Steps, count);
            double[] x = Noise(size, random);
            for (int i = steps.Count - 1; i >= 0; i--)
            {
                int t = steps[i];
                double alphaBar = schedule.AlphaBar(t), previous = schedule.AlphaBar(i > 0 ? steps[i - 1] : -1);
                double[] noise = predict(x, t);
                double[] sample = PredictSample(x, alphaBar, noise, clip);
                if (clip > 0)
                {
                    // the noise that goes with the clipped sample
                    for (int k = 0; k < size; k++) noise[k] = (x[k] - (Math.Sqrt(alphaBar) * sample[k])) / Math.Sqrt(1 - alphaBar);
                }

                double sigma = eta * Math.Sqrt((1 - previous) / (1 - alphaBar)) * Math.Sqrt(1 - (alphaBar / previous));
                double direction = Math.Sqrt(Math.Max(0, 1 - previous - (sigma * sigma)));
                var next = new double[size];
                for (int k = 0; k < size; k++)
                {
                    next[k] = (Math.Sqrt(previous) * sample[k]) + (direction * noise[k]);
                    if (sigma > 0) next[k] += sigma * GenerativeNetworks.NextNormal(random);
                }

                x = next;
            }

            return x;
        }

        private static double[] PredictSample(double[] x, double alphaBar, double[] noise, double clip)
        {
            var sample = new double[x.Length];
            double noiseWeight = Math.Sqrt(1 - alphaBar), scale = Math.Sqrt(alphaBar);
            for (int i = 0; i < x.Length; i++)
            {
                sample[i] = (x[i] - (noiseWeight * noise[i])) / scale;
                if (clip > 0) sample[i] = Math.Clamp(sample[i], -clip, clip);
            }

            return sample;
        }

        private static double[] Noise(int size, Random random)
        {
            var x = new double[size];
            for (int i = 0; i < size; i++) x[i] = GenerativeNetworks.NextNormal(random);
            return x;
        }
    }
}
