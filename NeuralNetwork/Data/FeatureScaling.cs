using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Data
{
    /// <summary>
    /// A per-column transformation learned from training data (<see cref="Fit"/>) and applied to any data later, such as
    /// validation and test data, so all of them are scaled the same way
    /// </summary>
    public interface IFeatureScaler
    {
        /// <summary>
        /// Number of columns the scaler was fitted to; 0 before <see cref="Fit"/>
        /// </summary>
        int Columns { get; }

        void Fit(IReadOnlyList<Quad[]> samples);

        Quad[] Transform(Quad[] sample);

        Quad[] InverseTransform(Quad[] sample);
    }

    public static class FeatureScalerExtensions
    {
        public static Quad[][] Transform(this IFeatureScaler scaler, IReadOnlyList<Quad[]> samples)
        {
            ArgumentNullException.ThrowIfNull(scaler);
            ArgumentNullException.ThrowIfNull(samples);
            return samples.Select(scaler.Transform).ToArray();
        }

        public static Quad[][] InverseTransform(this IFeatureScaler scaler, IReadOnlyList<Quad[]> samples)
        {
            ArgumentNullException.ThrowIfNull(scaler);
            ArgumentNullException.ThrowIfNull(samples);
            return samples.Select(scaler.InverseTransform).ToArray();
        }

        /// <summary>
        /// <see cref="IFeatureScaler.Fit"/> and then <see cref="IFeatureScaler.Transform"/> of the same samples
        /// </summary>
        public static Quad[][] FitTransform(this IFeatureScaler scaler, IReadOnlyList<Quad[]> samples)
        {
            ArgumentNullException.ThrowIfNull(scaler);
            scaler.Fit(samples);
            return scaler.Transform(samples);
        }

        internal static int CheckSamples(IReadOnlyList<Quad[]> samples)
        {
            ArgumentNullException.ThrowIfNull(samples);
            if (samples.Count == 0) throw new ArgumentException("At least one sample is needed", nameof(samples));

            int columns = samples[0]?.Length ?? throw new ArgumentException("Sample 0 is null", nameof(samples));
            for (int i = 1; i < samples.Count; i++)
            {
                if (samples[i] == null || samples[i].Length != columns)
                    throw new ArgumentException($"Sample {i} does not have {columns} values", nameof(samples));
            }

            return columns;
        }

        internal static void CheckSample(Quad[] sample, int columns)
        {
            ArgumentNullException.ThrowIfNull(sample);
            if (columns == 0) throw new InvalidOperationException("Fit the scaler first");
            if (sample.Length != columns) throw new ArgumentException($"Expected {columns} values but found {sample.Length}", nameof(sample));
        }
    }

    /// <summary>
    /// Standardization: every column gets mean 0 and standard deviation 1 (z = (x - mean) / deviation). A constant
    /// column keeps deviation 1, so it becomes 0
    /// </summary>
    public sealed class Standardizer : IFeatureScaler
    {
        public Standardizer()
        {
        }

        /// <summary>
        /// A standardizer with known means and deviations, such as saved ones
        /// </summary>
        public Standardizer(IReadOnlyList<float> means, IReadOnlyList<float> deviations)
        {
            ArgumentNullException.ThrowIfNull(means);
            ArgumentNullException.ThrowIfNull(deviations);
            if (means.Count != deviations.Count) throw new ArgumentException("Every mean needs a deviation", nameof(deviations));
            if (deviations.Any(x => !(x > 0) || float.IsInfinity(x))) throw new ArgumentException("Deviations must be positive numbers", nameof(deviations));

            Means = means.ToArray();
            Deviations = deviations.ToArray();
        }

        public float[] Means { get; private set; } = Array.Empty<float>();

        public float[] Deviations { get; private set; } = Array.Empty<float>();

        public int Columns => Means.Length;

        public void Fit(IReadOnlyList<Quad[]> samples)
        {
            int columns = FeatureScalerExtensions.CheckSamples(samples);
            var means = new double[columns];
            foreach (Quad[] sample in samples)
            {
                for (int c = 0; c < columns; c++) means[c] += sample[c];
            }

            for (int c = 0; c < columns; c++) means[c] /= samples.Count;

            var variances = new double[columns];
            foreach (Quad[] sample in samples)
            {
                for (int c = 0; c < columns; c++)
                {
                    double centred = sample[c] - means[c];
                    variances[c] += centred * centred;
                }
            }

            Means = means.Select(x => (float)x).ToArray();
            Deviations = variances.Select(x => Math.Sqrt(x / samples.Count)).Select(x => x > 1e-12 ? (float)x : 1f).ToArray();
        }

        public Quad[] Transform(Quad[] sample)
        {
            FeatureScalerExtensions.CheckSample(sample, Columns);
            var result = new Quad[sample.Length];
            for (int c = 0; c < sample.Length; c++) result[c] = (sample[c] - Means[c]) / Deviations[c];
            return result;
        }

        public Quad[] InverseTransform(Quad[] sample)
        {
            FeatureScalerExtensions.CheckSample(sample, Columns);
            var result = new Quad[sample.Length];
            for (int c = 0; c < sample.Length; c++) result[c] = (sample[c] * Deviations[c]) + Means[c];
            return result;
        }
    }

    /// <summary>
    /// Min-max scaling: every column is mapped linearly from its smallest and largest training value to
    /// [<see cref="Low"/>, <see cref="High"/>]. A constant column maps to the middle of the range
    /// </summary>
    public sealed class MinMaxScaler : IFeatureScaler
    {
        public MinMaxScaler(float low = 0, float high = 1)
        {
            if (!float.IsFinite(low) || !float.IsFinite(high) || !(high > low)) throw new ArgumentException("The range must be finite and not empty", nameof(high));

            Low = low;
            High = high;
        }

        public float Low { get; }

        public float High { get; }

        public float[] Minimums { get; private set; } = Array.Empty<float>();

        public float[] Maximums { get; private set; } = Array.Empty<float>();

        public int Columns => Minimums.Length;

        public void Fit(IReadOnlyList<Quad[]> samples)
        {
            int columns = FeatureScalerExtensions.CheckSamples(samples);
            Minimums = Enumerable.Range(0, columns).Select(c => samples.Min(x => (float)x[c])).ToArray();
            Maximums = Enumerable.Range(0, columns).Select(c => samples.Max(x => (float)x[c])).ToArray();
        }

        public Quad[] Transform(Quad[] sample)
        {
            FeatureScalerExtensions.CheckSample(sample, Columns);
            var result = new Quad[sample.Length];
            for (int c = 0; c < sample.Length; c++)
            {
                float range = Maximums[c] - Minimums[c];
                result[c] = range > 0 ? Low + ((sample[c] - Minimums[c]) / range * (High - Low)) : (Low + High) / 2;
            }

            return result;
        }

        public Quad[] InverseTransform(Quad[] sample)
        {
            FeatureScalerExtensions.CheckSample(sample, Columns);
            var result = new Quad[sample.Length];
            for (int c = 0; c < sample.Length; c++)
            {
                float range = Maximums[c] - Minimums[c];
                result[c] = range > 0 ? Minimums[c] + ((sample[c] - Low) / (High - Low) * range) : Minimums[c];
            }

            return result;
        }
    }
}
