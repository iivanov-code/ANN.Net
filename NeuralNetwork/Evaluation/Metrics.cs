using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Evaluation
{
    /// <summary>
    /// Evaluation metrics beyond loss and accuracy: classification reports (confusion matrix, precision, recall, F1,
    /// top-k accuracy, ROC-AUC, average precision, log loss) and regression reports (MAE, MSE, RMSE, R², MAPE), from
    /// predictions or from a network propagated over a data set outside training mode
    /// </summary>
    public static class Metrics
    {
        /// <summary>
        /// Classification metrics of score rows (probabilities or other scores, one per class, or one score of class 1
        /// for a binary problem) against target classes. For rows of one score, a score of at least
        /// <paramref name="threshold"/> predicts class 1
        /// </summary>
        public static ClassificationReport Classification(IReadOnlyList<Quad[]> scores, IReadOnlyList<int> labels, float threshold = 0.5f)
        {
            ArgumentNullException.ThrowIfNull(labels);
            double[][] rows = Rows(scores, nameof(scores));
            if (labels.Count != rows.Length) throw new ArgumentException("Every score row needs a label", nameof(labels));
            int classCount = ClassCount(rows[0].Length);
            var values = new int[labels.Count];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = labels[i];
                if (values[i] < 0 || values[i] >= classCount) throw new ArgumentOutOfRangeException(nameof(labels), values[i], $"Label {i} is not a class from 0 to {classCount - 1}");
            }

            return new ClassificationReport(rows, values, classCount, CheckThreshold(threshold));
        }

        /// <summary>
        /// Classification metrics of score rows against target rows as the networks train on them: the target class is
        /// the largest target (the first of equal ones; a one-hot row gives its class), or for one target whether it is
        /// at least 0.5. See <see cref="Classification(IReadOnlyList{Quad[]}, IReadOnlyList{int}, float)"/>
        /// </summary>
        public static ClassificationReport Classification(IReadOnlyList<Quad[]> scores, IReadOnlyList<Quad[]> targets, float threshold = 0.5f)
        {
            double[][] rows = Rows(scores, nameof(scores));
            double[][] targetRows = Rows(targets, nameof(targets));
            if (targetRows.Length != rows.Length) throw new ArgumentException("Every score row needs a target row", nameof(targets));
            if (targetRows[0].Length != rows[0].Length) throw new ArgumentException("Score and target rows must be equally wide", nameof(targets));

            return new ClassificationReport(rows, targetRows.Select(Label).ToArray(), ClassCount(rows[0].Length), CheckThreshold(threshold));
        }

        /// <summary>
        /// Regression metrics of predictions against targets, rows of equal width
        /// </summary>
        public static RegressionReport Regression(IReadOnlyList<Quad[]> predictions, IReadOnlyList<Quad[]> targets)
        {
            double[][] rows = Rows(predictions, nameof(predictions));
            double[][] targetRows = Rows(targets, nameof(targets));
            if (targetRows.Length != rows.Length) throw new ArgumentException("Every prediction needs a target", nameof(targets));
            if (targetRows[0].Length != rows[0].Length) throw new ArgumentException("Prediction and target rows must be equally wide", nameof(targets));

            return new RegressionReport(rows, targetRows);
        }

        /// <summary>
        /// Area under the ROC curve of binary scores: the probability that a random positive scores higher than a random
        /// negative, ties counting half (the Mann-Whitney statistic with average ranks, equal to the trapezoids over the
        /// distinct thresholds). NaN without positives or without negatives
        /// </summary>
        public static Quad RocAuc(IReadOnlyList<Quad> scores, IReadOnlyList<bool> positives)
        {
            (double[] values, bool[] flags) = Binary(scores, positives);
            return (Quad)RocAuc(values, flags);
        }

        /// <summary>
        /// Average precision of binary scores, the area under the precision-recall curve without interpolation: over the
        /// distinct thresholds from the highest score down, the recall gained times the precision there. NaN without positives
        /// </summary>
        public static Quad AveragePrecision(IReadOnlyList<Quad> scores, IReadOnlyList<bool> positives)
        {
            (double[] values, bool[] flags) = Binary(scores, positives);
            return (Quad)AveragePrecision(values, flags);
        }

        /// <summary>
        /// Whether a larger value of <paramref name="metric"/> is better: false for the log loss and the errors
        /// </summary>
        public static bool HigherIsBetter(Metric metric) => metric switch
        {
            Metric.LogLoss or Metric.MeanAbsoluteError or Metric.MeanSquaredError or Metric.RootMeanSquaredError or Metric.MeanAbsolutePercentageError => false,
            _ => IsDefined(metric) ? true : throw new ArgumentOutOfRangeException(nameof(metric), metric, "Unknown metric")
        };

        /// <summary>
        /// Whether <paramref name="metric"/> is a regression metric, computed by <see cref="RegressionReport"/>
        /// </summary>
        public static bool IsRegression(Metric metric) => metric >= Metric.MeanAbsoluteError;

        /// <summary>
        /// Classification metrics of a network (matrix, convolutional, neuron, graph or any other <see cref="INetwork"/>)
        /// propagated over <paramref name="inputs"/> outside training mode; see
        /// <see cref="Classification(IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]}, float)"/>
        /// </summary>
        public static ClassificationReport Classify(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, float threshold = 0.5f) =>
            Collect(network, inputs, targets).Classification(CheckThreshold(threshold));

        /// <summary>
        /// Regression metrics of a network propagated over <paramref name="inputs"/> outside training mode
        /// </summary>
        public static RegressionReport Regress(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets) =>
            Collect(network, inputs, targets).Regression();

        /// <summary>
        /// Classification metrics of a sequence network (transformer, recurrent or nested network) over the positions
        /// that have targets (null positions are skipped)
        /// </summary>
        public static ClassificationReport ClassifySequences(ISequenceNetwork network, IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets,
                                                             float threshold = 0.5f)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            return CollectSequences(network, sequences, targets, network.Propagate).Classification(CheckThreshold(threshold));
        }

        /// <summary>
        /// Regression metrics of a sequence network over the positions that have targets
        /// </summary>
        public static RegressionReport RegressSequences(ISequenceNetwork network, IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            return CollectSequences(network, sequences, targets, network.Propagate).Regression();
        }

        /// <summary>
        /// Classification metrics of an encoder-decoder network, propagated with teacher forcing, over the target positions
        /// </summary>
        public static ClassificationReport ClassifyEncoderDecoder(IEncoderDecoderNetwork network, IReadOnlyList<Quad[][]> sources, IReadOnlyList<Quad[][]> decoderInputs,
                                                                  IReadOnlyList<Quad[][]> targets, float threshold = 0.5f) =>
            CollectEncoderDecoder(network, sources, decoderInputs, targets).Classification(CheckThreshold(threshold));

        /// <summary>
        /// Regression metrics of an encoder-decoder network, propagated with teacher forcing, over the target positions
        /// </summary>
        public static RegressionReport RegressEncoderDecoder(IEncoderDecoderNetwork network, IReadOnlyList<Quad[][]> sources, IReadOnlyList<Quad[][]> decoderInputs,
                                                             IReadOnlyList<Quad[][]> targets) =>
            CollectEncoderDecoder(network, sources, decoderInputs, targets).Regression();

        /// <summary>
        /// Classification metrics of a graph neural network over the nodes (or graphs) that have targets
        /// </summary>
        public static ClassificationReport ClassifyGraphs(IGraphNeuralNetwork network, IReadOnlyList<GraphData> graphs, IReadOnlyList<Quad[][]> targets, float threshold = 0.5f)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            return CollectSequences(network, graphs, targets, network.Propagate).Classification(CheckThreshold(threshold));
        }

        /// <summary>
        /// Regression metrics of a graph neural network over the nodes (or graphs) that have targets
        /// </summary>
        public static RegressionReport RegressGraphs(IGraphNeuralNetwork network, IReadOnlyList<GraphData> graphs, IReadOnlyList<Quad[][]> targets)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            return CollectSequences(network, graphs, targets, network.Propagate).Regression();
        }

        internal static double RocAuc(double[] scores, bool[] positives)
        {
            int count = scores.Length, positive = positives.Count(x => x), negative = count - positive;
            if (positive == 0 || negative == 0) return double.NaN;

            int[] order = Enumerable.Range(0, count).ToArray();
            Array.Sort(scores.ToArray(), order);

            // the sum of the (1-based, averaged over ties) ranks of the positives
            double rankSum = 0;
            for (int start = 0; start < count;)
            {
                int end = start + 1;
                while (end < count && scores[order[end]].Equals(scores[order[start]])) end++;

                double rank = (start + 1 + end) / 2.0;
                for (int k = start; k < end; k++)
                {
                    if (positives[order[k]]) rankSum += rank;
                }

                start = end;
            }

            return (rankSum - (positive * (positive + 1.0) / 2)) / ((double)positive * negative);
        }

        internal static double AveragePrecision(double[] scores, bool[] positives)
        {
            int count = scores.Length, positive = positives.Count(x => x);
            if (positive == 0) return double.NaN;

            int[] order = Enumerable.Range(0, count).ToArray();
            Array.Sort(scores.Select(x => -x).ToArray(), order);

            double sum = 0, recalled = 0;
            int truePositives = 0;
            for (int start = 0; start < count;)
            {
                int end = start;
                while (end < count && scores[order[end]].Equals(scores[order[start]]))
                {
                    if (positives[order[end]]) truePositives++;
                    end++;
                }

                double recall = (double)truePositives / positive, precision = (double)truePositives / end;
                sum += (recall - recalled) * precision;
                recalled = recall;
                start = end;
            }

            return sum;
        }

        /// <summary>
        /// The class of a target row: the largest target, or for one target whether it is at least 0.5
        /// </summary>
        internal static int Label(double[] target)
        {
            if (target.Length == 1) return target[0] >= 0.5 ? 1 : 0;

            int best = 0;
            for (int c = 1; c < target.Length; c++)
            {
                if (target[c] > target[best]) best = c;
            }

            return best;
        }

        internal static int ClassCount(int width) => width == 1 ? 2 : width;

        internal static float CheckThreshold(float threshold) =>
            float.IsFinite(threshold) ? threshold : throw new ArgumentOutOfRangeException(nameof(threshold), threshold, "The threshold must be a finite number");

        internal static bool IsDefined(Metric metric) => metric >= Metric.Accuracy && metric <= Metric.MeanAbsolutePercentageError;

        /// <summary>
        /// Runs <paramref name="action"/> outside training mode and puts the network's mode back afterwards
        /// </summary>
        internal static void WithoutTraining(object network, Action action)
        {
            ITrainingMode modal = network as ITrainingMode;
            bool training = modal?.Training ?? false;
            if (modal != null) modal.Training = false;
            try
            {
                action();
            }
            finally
            {
                if (modal != null) modal.Training = training;
            }
        }

        private static MetricCollector Collect(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));

            var collector = new MetricCollector();
            WithoutTraining(network, () =>
            {
                for (int i = 0; i < inputs.Count; i++) collector.Add(network.Propagate(inputs[i]), targets[i]);
            });
            return collector;
        }

        private static MetricCollector CollectSequences<TSample>(object network, IReadOnlyList<TSample> samples, IReadOnlyList<Quad[][]> targets, Func<TSample, Quad[][]> propagate)
        {
            ArgumentNullException.ThrowIfNull(samples);
            ArgumentNullException.ThrowIfNull(targets);
            if (samples.Count != targets.Count) throw new ArgumentException("Every sample needs targets", nameof(targets));

            var collector = new MetricCollector();
            WithoutTraining(network, () =>
            {
                for (int s = 0; s < samples.Count; s++) collector.AddSequence(propagate(samples[s]), targets[s], s);
            });
            return collector;
        }

        private static MetricCollector CollectEncoderDecoder(IEncoderDecoderNetwork network, IReadOnlyList<Quad[][]> sources, IReadOnlyList<Quad[][]> decoderInputs,
                                                             IReadOnlyList<Quad[][]> targets)
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            ArgumentNullException.ThrowIfNull(sources);
            ArgumentNullException.ThrowIfNull(decoderInputs);
            if (decoderInputs.Count != sources.Count) throw new ArgumentException("Every source needs decoder inputs", nameof(decoderInputs));

            return CollectSequences(network, Enumerable.Range(0, sources.Count).ToArray(), targets, i => network.Propagate(sources[i], decoderInputs[i]));
        }

        private static double[][] Rows(IReadOnlyList<Quad[]> rows, string name)
        {
            if (rows == null) throw new ArgumentNullException(name);
            if (rows.Count == 0) throw new ArgumentException("At least one sample is needed", name);

            var values = new double[rows.Count][];
            for (int i = 0; i < values.Length; i++)
            {
                if (rows[i] == null || rows[i].Length == 0) throw new ArgumentException($"Row {i} is empty", name);
                if (rows[i].Length != rows[0].Length) throw new ArgumentException($"Row {i} has {rows[i].Length} values, not {rows[0].Length}", name);
                values[i] = Array.ConvertAll(rows[i], x => (double)(float)x);
            }

            return values;
        }

        private static (double[] Scores, bool[] Positives) Binary(IReadOnlyList<Quad> scores, IReadOnlyList<bool> positives)
        {
            ArgumentNullException.ThrowIfNull(scores);
            ArgumentNullException.ThrowIfNull(positives);
            if (scores.Count != positives.Count) throw new ArgumentException("Every score needs a label", nameof(positives));
            if (scores.Count == 0) throw new ArgumentException("At least one sample is needed", nameof(scores));

            return (scores.Select(x => (double)(float)x).ToArray(), positives.ToArray());
        }
    }
}
