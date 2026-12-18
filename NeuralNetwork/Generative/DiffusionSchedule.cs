using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Generative
{
    /// <summary>
    /// β, α, ᾱ and the posterior variances of every step, computed in double precision
    /// </summary>
    internal sealed class DiffusionSchedule : IDiffusionSchedule
    {
        /// <summary>
        /// Largest β of the cosine schedule, as in Nichol and Dhariwal
        /// </summary>
        internal const double MaxCosineBeta = 0.999;

        private readonly double[] betas;
        private readonly double[] alphas;
        private readonly double[] alphaBars;
        private readonly double[] posteriorVariances;

        private DiffusionSchedule(NoiseScheduleType type, double[] betas)
        {
            Type = type;
            this.betas = betas;
            int steps = betas.Length;
            alphas = new double[steps];
            alphaBars = new double[steps];
            posteriorVariances = new double[steps];

            double product = 1;
            for (int t = 0; t < steps; t++)
            {
                alphas[t] = 1 - betas[t];
                double previous = product;
                product *= alphas[t];
                alphaBars[t] = product;
                posteriorVariances[t] = betas[t] * (1 - previous) / (1 - product);
            }
        }

        public static DiffusionSchedule Create(NoiseScheduleType type, int steps, double betaStart, double betaEnd, double cosineOffset)
        {
            if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step");
            return type switch
            {
                NoiseScheduleType.Linear => Linear(steps, betaStart, betaEnd),
                NoiseScheduleType.Cosine => Cosine(steps, cosineOffset),
                _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unknown schedule")
            };
        }

        /// <summary>
        /// β_t = start + (end - start) · t / (T - 1)
        /// </summary>
        public static DiffusionSchedule Linear(int steps, double start, double end)
        {
            if (!(start > 0 && start <= end && end < 1)) throw new ArgumentOutOfRangeException(nameof(start), "Need 0 < start ≤ end < 1");

            var betas = new double[steps];
            for (int t = 0; t < steps; t++) betas[t] = steps == 1 ? start : start + ((end - start) * t / (steps - 1));
            return new DiffusionSchedule(NoiseScheduleType.Linear, betas);
        }

        /// <summary>
        /// β_t = min(1 - f(t + 1) / f(t), 0.999) with f(t) = cos²((t / T + s) / (1 + s) · π / 2), so that ᾱ_t = f(t + 1) / f(0)
        /// wherever β is not clipped
        /// </summary>
        public static DiffusionSchedule Cosine(int steps, double offset)
        {
            if (!(offset >= 0) || double.IsInfinity(offset)) throw new ArgumentOutOfRangeException(nameof(offset), offset, "Must not be negative");

            var betas = new double[steps];
            for (int t = 0; t < steps; t++)
            {
                betas[t] = Math.Min(1 - (CosineF(t + 1, steps, offset) / CosineF(t, steps, offset)), MaxCosineBeta);
            }

            return new DiffusionSchedule(NoiseScheduleType.Cosine, betas);
        }

        internal static double CosineF(double t, int steps, double offset)
        {
            double angle = ((t / steps) + offset) / (1 + offset) * Math.PI / 2;
            return Math.Cos(angle) * Math.Cos(angle);
        }

        public int Steps => betas.Length;

        public NoiseScheduleType Type { get; }

        public IReadOnlyList<double> Betas => betas;

        public IReadOnlyList<double> Alphas => alphas;

        public IReadOnlyList<double> AlphaBars => alphaBars;

        public IReadOnlyList<double> PosteriorVariances => posteriorVariances;

        /// <summary>
        /// ᾱ of step t, and 1 for t = -1 (before the first step)
        /// </summary>
        public double AlphaBar(int t) => t < 0 ? 1 : alphaBars[t];
    }
}
