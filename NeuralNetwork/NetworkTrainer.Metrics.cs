using System;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Evaluation;

namespace ANN.Net
{
    public static partial class NetworkTrainer
    {
        /// <summary>
        /// A monitored metric needs validation data whose outputs are gathered
        /// </summary>
        private static void CheckMonitor(TrainingOptions options, bool measured)
        {
            if (options.MonitorMetric.HasValue && !measured)
                throw new ArgumentException($"Monitoring {options.MonitorMetric.Value} needs validation data (ValidationInputs, validation samples or ValidationSplit)", nameof(options));
        }

        /// <summary>
        /// Whether <paramref name="value"/> improves on <paramref name="best"/> by more than <c>MinDelta</c>: a lower
        /// loss, or a better value of the monitored metric in its direction. A NaN metric never improves
        /// </summary>
        private static bool IsImprovement(Quad value, Quad? best, TrainingOptions options)
        {
            if (!options.MonitorMetric.HasValue) return best == null || (float)value < (float)best.Value - options.MinDelta;

            Metric metric = options.MonitorMetric.Value;
            if (float.IsNaN((float)value)) return false;
            if (best == null) return true;

            return Metrics.HigherIsBetter(metric)
                ? (float)value > (float)best.Value + options.MinDelta
                : (float)value < (float)best.Value - options.MinDelta;
        }
    }
}
