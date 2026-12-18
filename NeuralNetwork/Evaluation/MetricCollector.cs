using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Evaluation
{
    /// <summary>
    /// Outputs and targets gathered while a network is evaluated, for the metrics of the helpers of <see cref="Metrics"/>
    /// and of the validation data of <c>NetworkTrainer.Fit</c>
    /// </summary>
    internal sealed class MetricCollector
    {
        private readonly List<double[]> outputs = new List<double[]>();
        private readonly List<double[]> targets = new List<double[]>();
        private readonly Metric[] metrics;
        private readonly float threshold;
        private readonly int topK;

        internal MetricCollector(Metric[] metrics = null, float threshold = 0.5f, int topK = 5)
        {
            this.metrics = metrics ?? Array.Empty<Metric>();
            this.threshold = threshold;
            this.topK = topK;
        }

        /// <summary>
        /// The metrics <paramref name="options"/> asks for on the validation data, checked; null when it asks for none
        /// </summary>
        internal static MetricCollector For(TrainingOptions options)
        {
            IEnumerable<Metric> named = options.Metrics ?? Enumerable.Empty<Metric>();
            if (options.MonitorMetric.HasValue) named = named.Append(options.MonitorMetric.Value);
            Metric[] metrics = named.Distinct().ToArray();
            if (metrics.Length == 0) return null;

            foreach (Metric metric in metrics)
            {
                if (!Metrics.IsDefined(metric)) throw new ArgumentOutOfRangeException(nameof(options), metric, "Unknown metric");
            }

            if (options.TopK < 1) throw new ArgumentOutOfRangeException(nameof(options), options.TopK, "TopK must be at least 1");
            if (!float.IsFinite(options.MetricThreshold)) throw new ArgumentOutOfRangeException(nameof(options), options.MetricThreshold, "The threshold must be a finite number");

            return new MetricCollector(metrics, options.MetricThreshold, options.TopK);
        }

        internal void Clear()
        {
            outputs.Clear();
            targets.Clear();
        }

        internal void Add(Quad[] output, Quad[] target)
        {
            ArgumentNullException.ThrowIfNull(output);
            if (target == null) throw new ArgumentException("A target is null", nameof(target));
            if (output.Length != target.Length) throw new ArgumentException($"{output.Length} outputs but {target.Length} targets", nameof(target));

            outputs.Add(Array.ConvertAll(output, x => (double)(float)x));
            targets.Add(Array.ConvertAll(target, x => (double)(float)x));
        }

        /// <summary>
        /// The positions of one sample that have targets
        /// </summary>
        internal void AddSequence(Quad[][] output, Quad[][] target, int sample)
        {
            if (target == null) throw new ArgumentException($"Sample {sample} has no targets", nameof(target));
            if (output.Length != target.Length) throw new ArgumentException($"Sample {sample} has {output.Length} outputs but {target.Length} targets", nameof(target));
            for (int t = 0; t < output.Length; t++)
            {
                if (target[t] != null) Add(output[t], target[t]);
            }
        }

        internal ClassificationReport Classification(float classThreshold)
        {
            CheckCollected();
            return new ClassificationReport(outputs.ToArray(), targets.Select(Metrics.Label).ToArray(), Metrics.ClassCount(outputs[0].Length), classThreshold);
        }

        internal RegressionReport Regression()
        {
            CheckCollected();
            return new RegressionReport(outputs.ToArray(), targets.ToArray());
        }

        /// <summary>
        /// The value of every requested metric over what was gathered since <see cref="Clear"/>
        /// </summary>
        internal IReadOnlyDictionary<Metric, Quad> Compute()
        {
            ClassificationReport classification = metrics.Any(x => !Metrics.IsRegression(x)) ? Classification(threshold) : null;
            RegressionReport regression = metrics.Any(Metrics.IsRegression) ? Regression() : null;

            var values = new Dictionary<Metric, Quad>(metrics.Length);
            foreach (Metric metric in metrics)
            {
                values[metric] = Metrics.IsRegression(metric) ? regression.Value(metric) : classification.Value(metric, topK);
            }

            return values;
        }

        private void CheckCollected()
        {
            if (outputs.Count == 0) throw new InvalidOperationException("No outputs with targets were measured");
            int width = outputs[0].Length;
            if (outputs.Any(x => x.Length != width)) throw new InvalidOperationException("The outputs are not all equally wide");
            if (width == 0) throw new InvalidOperationException("The outputs are empty");
        }
    }
}
