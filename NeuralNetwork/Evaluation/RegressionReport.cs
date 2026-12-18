using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Evaluation
{
    /// <summary>
    /// Regression metrics of predictions against targets: MAE, MSE, RMSE, R² and MAPE of every output, and their
    /// unweighted means over the outputs (scikit-learn's multioutput="uniform_average"). Made by
    /// <see cref="Metrics.Regression(IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]})"/> and the network helpers of
    /// <see cref="Metrics"/>.
    /// <para>
    /// Degenerate cases: the R² of an output whose targets are all equal is 1 when it is predicted exactly and 0
    /// otherwise (scikit-learn's force_finite). The MAPE skips zero targets; it is NaN for an output whose targets are
    /// all zero, and its mean leaves such outputs out (NaN when none is left).
    /// </para>
    /// </summary>
    public sealed class RegressionReport
    {
        internal RegressionReport(double[][] predictions, double[][] targets)
        {
            int n = targets.Length, outputs = targets[0].Length;
            var mae = new double[outputs];
            var mse = new double[outputs];
            var rmse = new double[outputs];
            var r2 = new double[outputs];
            var mape = new double[outputs];
            for (int o = 0; o < outputs; o++)
            {
                double absolute = 0, squared = 0, percentage = 0, mean = 0;
                int nonZero = 0;
                for (int i = 0; i < n; i++)
                {
                    double target = targets[i][o], error = predictions[i][o] - target;
                    absolute += Math.Abs(error);
                    squared += error * error;
                    mean += target;
                    if (target != 0)
                    {
                        percentage += Math.Abs(error / target);
                        nonZero++;
                    }
                }

                mean /= n;
                double total = 0;
                for (int i = 0; i < n; i++) total += (targets[i][o] - mean) * (targets[i][o] - mean);

                mae[o] = absolute / n;
                mse[o] = squared / n;
                rmse[o] = Math.Sqrt(mse[o]);
                r2[o] = total == 0 ? (squared == 0 ? 1 : 0) : 1 - (squared / total);
                mape[o] = nonZero == 0 ? double.NaN : percentage / nonZero;
            }

            SampleCount = n;
            OutputCount = outputs;
            MeanAbsoluteErrorPerOutput = Quads(mae);
            MeanSquaredErrorPerOutput = Quads(mse);
            RootMeanSquaredErrorPerOutput = Quads(rmse);
            R2PerOutput = Quads(r2);
            MeanAbsolutePercentageErrorPerOutput = Quads(mape);
            MeanAbsoluteError = (Quad)mae.Average();
            MeanSquaredError = (Quad)mse.Average();
            RootMeanSquaredError = (Quad)rmse.Average();
            R2 = (Quad)r2.Average();
            double[] definedMape = mape.Where(x => !double.IsNaN(x)).ToArray();
            MeanAbsolutePercentageError = (Quad)(definedMape.Length == 0 ? double.NaN : definedMape.Average());
        }

        public int SampleCount { get; }

        public int OutputCount { get; }

        /// <summary>
        /// Mean of |prediction - target|, averaged over the outputs
        /// </summary>
        public Quad MeanAbsoluteError { get; }

        /// <summary>
        /// Mean of (prediction - target)², averaged over the outputs
        /// </summary>
        public Quad MeanSquaredError { get; }

        /// <summary>
        /// Square root of the mean squared error of every output, averaged over the outputs (for several outputs not
        /// the square root of <see cref="MeanSquaredError"/>)
        /// </summary>
        public Quad RootMeanSquaredError { get; }

        /// <summary>
        /// 1 - (sum of squared errors) / (sum of squared deviations of the targets from their mean), averaged over the outputs
        /// </summary>
        public Quad R2 { get; }

        /// <summary>
        /// Mean of |prediction - target| / |target| over the non-zero targets, as a fraction (0.1 is 10%), averaged over
        /// the outputs where it is defined
        /// </summary>
        public Quad MeanAbsolutePercentageError { get; }

        public IReadOnlyList<Quad> MeanAbsoluteErrorPerOutput { get; }

        public IReadOnlyList<Quad> MeanSquaredErrorPerOutput { get; }

        public IReadOnlyList<Quad> RootMeanSquaredErrorPerOutput { get; }

        public IReadOnlyList<Quad> R2PerOutput { get; }

        public IReadOnlyList<Quad> MeanAbsolutePercentageErrorPerOutput { get; }

        /// <summary>
        /// The value of a regression <paramref name="metric"/>
        /// </summary>
        public Quad Value(Metric metric) => metric switch
        {
            Metric.MeanAbsoluteError => MeanAbsoluteError,
            Metric.MeanSquaredError => MeanSquaredError,
            Metric.RootMeanSquaredError => RootMeanSquaredError,
            Metric.R2 => R2,
            Metric.MeanAbsolutePercentageError => MeanAbsolutePercentageError,
            _ => throw new ArgumentException($"{metric} is not a regression metric", nameof(metric))
        };

        private static Quad[] Quads(double[] values) => values.Select(x => (Quad)x).ToArray();
    }
}
