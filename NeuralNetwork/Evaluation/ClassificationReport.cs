using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Evaluation
{
    /// <summary>
    /// Classification metrics of class scores against target classes: the confusion matrix, precision, recall and F1
    /// per class with their macro, micro and weighted averages, top-k accuracy, ROC-AUC, average precision and log loss.
    /// Made by <see cref="Metrics.Classification(IReadOnlyList{Quad[]}, IReadOnlyList{int}, float)"/> and the network
    /// helpers of <see cref="Metrics"/>.
    /// <para>
    /// A row of one score is a binary problem: the score is the probability of class 1, and the predicted class is 1
    /// when it is at least <see cref="Threshold"/>. Wider rows predict the class with the highest score (the first of
    /// equal ones).
    /// </para>
    /// <para>
    /// Degenerate cases: a precision, recall or F1 score whose denominator is 0 is 0 (scikit-learn's zero_division=0).
    /// The macro averages take the classes that occur in the targets or the predictions; the weighted ones weigh every
    /// class by its support. The ROC-AUC of a class without positives or without negatives, and the average precision
    /// of a class without positives, are NaN; the macro averages of ROC-AUC and average precision leave those classes
    /// out, and are NaN when no class is left.
    /// </para>
    /// </summary>
    public sealed class ClassificationReport
    {
        /// <summary>
        /// Probabilities are clipped to [Epsilon, 1 - Epsilon] for the log loss, as the library's cross entropy does
        /// </summary>
        private const double Epsilon = 1e-7;

        private readonly double[][] scores;
        private readonly int[] labels;
        private readonly int[] predicted;
        private readonly Lazy<double[]> rocAuc;
        private readonly Lazy<double[]> averagePrecision;

        internal ClassificationReport(double[][] scores, int[] labels, int classCount, float threshold)
        {
            this.scores = scores;
            this.labels = labels;
            ClassCount = classCount;
            Threshold = threshold;
            predicted = scores.Select(Predict).ToArray();
            ConfusionMatrix = new ConfusionMatrix(classCount, labels, predicted);

            int n = labels.Length;
            var precision = new Quad[classCount];
            var recall = new Quad[classCount];
            var f1 = new Quad[classCount];
            var support = new int[classCount];
            double macroPrecision = 0, macroRecall = 0, macroF1 = 0, weightedPrecision = 0, weightedRecall = 0, weightedF1 = 0;
            int present = 0, truePositives = 0;
            for (int c = 0; c < classCount; c++)
            {
                int tp = ConfusionMatrix.TruePositives(c), actual = ConfusionMatrix.Actual(c), predictedCount = ConfusionMatrix.Predicted(c);
                double p = Ratio(tp, predictedCount), r = Ratio(tp, actual), f = Ratio(2.0 * tp, actual + predictedCount);
                precision[c] = (Quad)p;
                recall[c] = (Quad)r;
                f1[c] = (Quad)f;
                support[c] = actual;
                truePositives += tp;
                weightedPrecision += p * actual;
                weightedRecall += r * actual;
                weightedF1 += f * actual;
                if (actual == 0 && predictedCount == 0) continue;

                present++;
                macroPrecision += p;
                macroRecall += r;
                macroF1 += f;
            }

            Precision = precision;
            Recall = recall;
            F1 = f1;
            Support = support;
            MacroPrecision = (Quad)(macroPrecision / present);
            MacroRecall = (Quad)(macroRecall / present);
            MacroF1 = (Quad)(macroF1 / present);
            WeightedPrecision = (Quad)(weightedPrecision / n);
            WeightedRecall = (Quad)(weightedRecall / n);
            WeightedF1 = (Quad)(weightedF1 / n);
            Accuracy = (Quad)((double)truePositives / n);
            LogLoss = (Quad)ComputeLogLoss();

            rocAuc = new Lazy<double[]>(() => PerClass(Metrics.RocAuc));
            averagePrecision = new Lazy<double[]>(() => PerClass(Metrics.AveragePrecision));
        }

        /// <summary>
        /// Number of classes: the width of the score rows, or 2 for rows of one score
        /// </summary>
        public int ClassCount { get; }

        public int SampleCount => labels.Length;

        /// <summary>
        /// Least score of class 1 for rows of one score
        /// </summary>
        public float Threshold { get; }

        /// <summary>
        /// Target class of every sample
        /// </summary>
        public IReadOnlyList<int> Labels => labels;

        /// <summary>
        /// Predicted class of every sample
        /// </summary>
        public IReadOnlyList<int> Predictions => predicted;

        public ConfusionMatrix ConfusionMatrix { get; }

        /// <summary>
        /// Fraction of samples whose predicted class is the target class
        /// </summary>
        public Quad Accuracy { get; }

        /// <summary>
        /// True positives over predicted positives, per class; 0 for a class that is never predicted
        /// </summary>
        public IReadOnlyList<Quad> Precision { get; }

        /// <summary>
        /// True positives over actual positives, per class; 0 for a class without targets
        /// </summary>
        public IReadOnlyList<Quad> Recall { get; }

        /// <summary>
        /// Harmonic mean of precision and recall, 2 TP / (2 TP + FP + FN), per class; 0 when both are 0
        /// </summary>
        public IReadOnlyList<Quad> F1 { get; }

        /// <summary>
        /// Number of targets of every class
        /// </summary>
        public IReadOnlyList<int> Support { get; }

        public Quad MacroPrecision { get; }

        public Quad MacroRecall { get; }

        public Quad MacroF1 { get; }

        /// <summary>
        /// Pooled precision; every sample has exactly one target and one predicted class, so it is the accuracy
        /// </summary>
        public Quad MicroPrecision => Accuracy;

        public Quad MicroRecall => Accuracy;

        public Quad MicroF1 => Accuracy;

        public Quad WeightedPrecision { get; }

        public Quad WeightedRecall { get; }

        public Quad WeightedF1 { get; }

        /// <summary>
        /// Area under the ROC curve of every class against the rest (ties count half, as with average ranks); NaN for a
        /// class without positives or without negatives
        /// </summary>
        public IReadOnlyList<Quad> RocAucPerClass => rocAuc.Value.Select(x => (Quad)x).ToArray();

        /// <summary>
        /// ROC-AUC of class 1 for two classes; for more, the mean over the classes where it is defined
        /// </summary>
        public Quad RocAuc => (Quad)Summary(rocAuc.Value);

        /// <summary>
        /// Average precision of every class against the rest, the sum over the distinct score thresholds of the recall
        /// gained times the precision; NaN for a class without positives
        /// </summary>
        public IReadOnlyList<Quad> AveragePrecisionPerClass => averagePrecision.Value.Select(x => (Quad)x).ToArray();

        /// <summary>
        /// Average precision of class 1 for two classes; for more, the mean over the classes where it is defined
        /// </summary>
        public Quad AveragePrecision => (Quad)Summary(averagePrecision.Value);

        /// <summary>
        /// Mean negative natural logarithm of the probability of the target class, the probabilities clipped to
        /// [1e-7, 1 - 1e-7]. The scores must be probabilities (soft-max or sigmoid outputs); they are not normalized
        /// </summary>
        public Quad LogLoss { get; }

        /// <summary>
        /// Fraction of samples whose target class is among the <paramref name="k"/> highest scores; of equal scores,
        /// the lower class ranks first, as for the predicted class. A row of one score counts k ≥ 2 as always right
        /// </summary>
        public Quad TopKAccuracy(int k)
        {
            if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "k must be at least 1");

            int correct = 0;
            for (int i = 0; i < labels.Length; i++)
            {
                if (scores[i].Length == 1)
                {
                    if (k >= 2 || predicted[i] == labels[i]) correct++;
                    continue;
                }

                double[] row = scores[i];
                int label = labels[i], rank = 0;
                for (int c = 0; c < row.Length && rank < k; c++)
                {
                    if (row[c] > row[label] || (row[c].Equals(row[label]) && c < label)) rank++;
                }

                if (rank < k) correct++;
            }

            return (Quad)((double)correct / labels.Length);
        }

        /// <summary>
        /// The value of a classification <paramref name="metric"/>; <paramref name="topK"/> is the k of
        /// <see cref="Metric.TopKAccuracy"/>. The binary metrics need two classes
        /// </summary>
        public Quad Value(Metric metric, int topK = 5) => metric switch
        {
            Metric.Accuracy => Accuracy,
            Metric.TopKAccuracy => TopKAccuracy(topK),
            Metric.MacroPrecision => MacroPrecision,
            Metric.MacroRecall => MacroRecall,
            Metric.MacroF1 => MacroF1,
            Metric.MicroPrecision => MicroPrecision,
            Metric.MicroRecall => MicroRecall,
            Metric.MicroF1 => MicroF1,
            Metric.WeightedPrecision => WeightedPrecision,
            Metric.WeightedRecall => WeightedRecall,
            Metric.WeightedF1 => WeightedF1,
            Metric.BinaryPrecision => Precision[PositiveClass(metric)],
            Metric.BinaryRecall => Recall[PositiveClass(metric)],
            Metric.BinaryF1 => F1[PositiveClass(metric)],
            Metric.RocAuc => RocAuc,
            Metric.AveragePrecision => AveragePrecision,
            Metric.LogLoss => LogLoss,
            _ => throw new ArgumentException($"{metric} is not a classification metric", nameof(metric))
        };

        private int PositiveClass(Metric metric) =>
            ClassCount == 2 ? 1 : throw new InvalidOperationException($"{metric} needs two classes, not {ClassCount}");

        private int Predict(double[] row)
        {
            if (row.Length == 1) return row[0] >= Threshold ? 1 : 0;

            int best = 0;
            for (int c = 1; c < row.Length; c++)
            {
                if (row[c] > row[best]) best = c;
            }

            return best;
        }

        private double ComputeLogLoss()
        {
            double sum = 0;
            for (int i = 0; i < labels.Length; i++)
            {
                double p = scores[i].Length == 1 ? (labels[i] == 1 ? scores[i][0] : 1 - scores[i][0]) : scores[i][labels[i]];
                sum -= Math.Log(Math.Clamp(p, Epsilon, 1 - Epsilon));
            }

            return sum / labels.Length;
        }

        /// <summary>
        /// A binary measure of every class against the rest
        /// </summary>
        private double[] PerClass(Func<double[], bool[], double> measure)
        {
            var values = new double[ClassCount];
            var classScores = new double[labels.Length];
            var positives = new bool[labels.Length];
            for (int c = 0; c < ClassCount; c++)
            {
                for (int i = 0; i < labels.Length; i++)
                {
                    classScores[i] = scores[i].Length == 1 ? (c == 1 ? scores[i][0] : 1 - scores[i][0]) : scores[i][c];
                    positives[i] = labels[i] == c;
                }

                values[c] = measure(classScores, positives);
            }

            return values;
        }

        private double Summary(double[] values)
        {
            if (ClassCount == 2) return values[1];

            double[] defined = values.Where(x => !double.IsNaN(x)).ToArray();
            return defined.Length == 0 ? double.NaN : defined.Average();
        }

        private static double Ratio(double numerator, double denominator) => denominator == 0 ? 0 : numerator / denominator;
    }
}
