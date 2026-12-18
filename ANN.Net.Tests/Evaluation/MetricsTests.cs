using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Evaluation;
using Xunit;

namespace ANN.Net.Tests.Evaluation
{
    /// <summary>
    /// Classification and regression metrics against hand-computed values and the documented results of scikit-learn
    /// </summary>
    public class MetricsTests
    {
        private static Quad[] OneHot(int label, int classes)
        {
            var row = new Quad[classes];
            row[label] = 1;
            return row;
        }

        private static Quad[][] Rows(params float[][] rows) => rows.Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();

        private static void Near(double expected, Quad actual, int precision = 5) =>
            Assert.True(Math.Abs(expected - (float)actual) <= Math.Pow(10, -precision), $"expected {expected}, got {(float)actual}");

        [Fact]
        public void Classification_MatchesScikitLearnPrecisionRecallAndF1()
        {
            // scikit-learn's precision_recall_fscore_support example: y_true = [0, 1, 2, 0, 1, 2], y_pred = [0, 2, 1, 0, 0, 1]
            int[] labels = { 0, 1, 2, 0, 1, 2 };
            Quad[][] scores = new[] { 0, 2, 1, 0, 0, 1 }.Select(x => OneHot(x, 3)).ToArray();

            ClassificationReport report = Metrics.Classification(scores, labels);

            Assert.Equal(new[] { new[] { 2, 0, 0 }, new[] { 1, 0, 1 }, new[] { 0, 2, 0 } }, report.ConfusionMatrix.ToArray());
            Assert.Equal(new[] { 2.0 / 3, 0, 0 }, report.Precision.Select(x => (double)(float)x), new Close());
            Assert.Equal(new[] { 1.0, 0, 0 }, report.Recall.Select(x => (double)(float)x), new Close());
            Assert.Equal(new[] { 0.8, 0, 0 }, report.F1.Select(x => (double)(float)x), new Close());
            Assert.Equal(new[] { 2, 2, 2 }, report.Support);

            // precision_score(average=...) 0.22 / 0.33 / 0.22, recall 0.33, f1_score 0.267 / 0.33 / 0.267
            Near(2.0 / 9, report.MacroPrecision);
            Near(1.0 / 3, report.MacroRecall);
            Near(0.8 / 3, report.MacroF1);
            Near(1.0 / 3, report.MicroPrecision);
            Near(1.0 / 3, report.MicroRecall);
            Near(1.0 / 3, report.MicroF1);
            Near(2.0 / 9, report.WeightedPrecision);
            Near(1.0 / 3, report.WeightedRecall);
            Near(0.8 / 3, report.WeightedF1);
            Near(1.0 / 3, report.Accuracy);
            Assert.Equal(new[] { 0, 2, 1, 0, 0, 1 }, report.Predictions);
        }

        [Fact]
        public void ConfusionMatrix_MatchesScikitLearnAndCountsPerClass()
        {
            // confusion_matrix([2, 0, 2, 2, 0, 1], [0, 0, 2, 2, 0, 2]) = [[2, 0, 0], [0, 0, 1], [1, 0, 2]], from one-hot targets
            Quad[][] targets = new[] { 2, 0, 2, 2, 0, 1 }.Select(x => OneHot(x, 3)).ToArray();
            Quad[][] scores = new[] { 0, 0, 2, 2, 0, 2 }.Select(x => OneHot(x, 3)).ToArray();

            ConfusionMatrix matrix = Metrics.Classification(scores, targets).ConfusionMatrix;

            Assert.Equal(new[] { new[] { 2, 0, 0 }, new[] { 0, 0, 1 }, new[] { 1, 0, 2 } }, matrix.ToArray());
            Assert.Equal(6, matrix.Total);
            Assert.Equal(1, matrix[2, 0]);
            Assert.Equal(3, matrix.Actual(2));
            Assert.Equal(3, matrix.Predicted(2));
            Assert.Equal(2, matrix.TruePositives(2));
            Assert.Equal(1, matrix.FalsePositives(2));
            Assert.Equal(1, matrix.FalseNegatives(2));
            Assert.Equal(2, matrix.TrueNegatives(2));
            Assert.Throws<ArgumentOutOfRangeException>(() => matrix[3, 0]);
        }

        [Fact]
        public void Binary_SingleOutputUsesTheThreshold()
        {
            // scikit-learn's roc_auc_score / average_precision_score example: y = [0, 0, 1, 1], scores [0.1, 0.4, 0.35, 0.8]
            int[] labels = { 0, 0, 1, 1 };
            Quad[][] scores = Rows(new[] { 0.1f }, new[] { 0.4f }, new[] { 0.35f }, new[] { 0.8f });

            ClassificationReport half = Metrics.Classification(scores, labels);
            Assert.Equal(2, half.ClassCount);
            Assert.Equal(new[] { 0, 0, 0, 1 }, half.Predictions);
            Near(1, half.Value(Metric.BinaryPrecision));
            Near(0.5, half.Value(Metric.BinaryRecall));
            Near(2.0 / 3, half.Value(Metric.BinaryF1));
            Near(0.75, half.RocAuc);
            Near(0.75, half.Value(Metric.RocAuc));
            Near(5.0 / 6, half.AveragePrecision);

            // a lower threshold predicts class 1 for 0.4, 0.35 and 0.8: precision 2/3, recall 1, F1 0.8
            ClassificationReport low = Metrics.Classification(scores, labels, 0.3f);
            Assert.Equal(new[] { 0, 1, 1, 1 }, low.Predictions);
            Near(2.0 / 3, low.Precision[1]);
            Near(1, low.Recall[1]);
            Near(0.8, low.F1[1]);
            Assert.Equal(0.3f, low.Threshold);
            Near(0.75, low.RocAuc);

            // the same through targets of one value: at least 0.5 is class 1
            ClassificationReport fromTargets = Metrics.Classification(scores, Rows(new[] { 0f }, new[] { 0.2f }, new[] { 1f }, new[] { 0.5f }), 0.3f);
            Assert.Equal(labels, fromTargets.Labels);
            Assert.Equal(low.Predictions, fromTargets.Predictions);
        }

        [Fact]
        public void RocAuc_AveragesTiedRanks()
        {
            // all scores tied: chance
            Near(0.5, Metrics.RocAuc(new Quad[] { 0.5f, 0.5f, 0.5f, 0.5f }, new[] { false, true, false, true }));
            Near(0.5, Metrics.AveragePrecision(new Quad[] { 0.5f, 0.5f, 0.5f, 0.5f }, new[] { false, true, false, true }));

            // positives 0.6, 0.6, 0.9 against negatives 0.2, 0.6: each 0.6 beats one negative and ties one (1.5), 0.9 beats
            // both (2), so 5 of 6 pairs. Average precision: at 0.9 recall 1/3 with precision 1, at 0.6 recall 1 with
            // precision 3/4, so 1/3 + 2/3 * 3/4 = 5/6
            Quad[] scores = { 0.2f, 0.6f, 0.6f, 0.6f, 0.9f };
            bool[] positives = { false, false, true, true, true };
            Near(5.0 / 6, Metrics.RocAuc(scores, positives));
            Near(5.0 / 6, Metrics.AveragePrecision(scores, positives));

            // perfect and reversed rankings
            Near(1, Metrics.RocAuc(new Quad[] { 0.1f, 0.9f }, new[] { false, true }));
            Near(0, Metrics.RocAuc(new Quad[] { 0.9f, 0.1f }, new[] { false, true }));
        }

        [Fact]
        public void RocAuc_EqualsThePairwiseProbabilityWithTies()
        {
            var random = new Random(7);
            for (int round = 0; round < 20; round++)
            {
                int count = random.Next(2, 40);

                // one decimal, so many scores are tied
                Quad[] scores = Enumerable.Range(0, count).Select(_ => (Quad)(random.Next(0, 11) / 10.0)).ToArray();
                bool[] positives = Enumerable.Range(0, count).Select(_ => random.NextDouble() < 0.4).ToArray();
                positives[0] = true;
                positives[1] = false;

                double pairs = 0, wins = 0;
                for (int i = 0; i < count; i++)
                {
                    for (int j = 0; j < count; j++)
                    {
                        if (!positives[i] || positives[j]) continue;
                        pairs++;
                        wins += (float)scores[i] > (float)scores[j] ? 1 : (float)scores[i] == (float)scores[j] ? 0.5 : 0;
                    }
                }

                Near(wins / pairs, Metrics.RocAuc(scores, positives));
                Near(AveragePrecisionByThresholds(scores, positives), Metrics.AveragePrecision(scores, positives));
            }
        }

        /// <summary>
        /// Average precision from the definition: for every distinct threshold, the precision and recall of the scores at
        /// or above it
        /// </summary>
        private static double AveragePrecisionByThresholds(Quad[] scores, bool[] positives)
        {
            int positive = positives.Count(x => x);
            double sum = 0, previous = 0;
            foreach (float threshold in scores.Select(x => (float)x).Distinct().OrderByDescending(x => x))
            {
                int selected = scores.Count(x => (float)x >= threshold);
                int hits = scores.Where((x, i) => (float)x >= threshold && positives[i]).Count();
                double recall = (double)hits / positive;
                sum += (recall - previous) * hits / selected;
                previous = recall;
            }

            return sum;
        }

        [Fact]
        public void RocAuc_MultiClassIsTheMacroAverageOfOneAgainstTheRest()
        {
            int[] labels = { 0, 1, 2, 0, 1, 2 };
            Quad[][] scores = Rows(new[] { 0.7f, 0.2f, 0.1f }, new[] { 0.3f, 0.4f, 0.3f }, new[] { 0.2f, 0.3f, 0.5f },
                                   new[] { 0.4f, 0.4f, 0.2f }, new[] { 0.5f, 0.3f, 0.2f }, new[] { 0.1f, 0.6f, 0.3f });

            ClassificationReport report = Metrics.Classification(scores, labels);

            // class 0: positives 0.7, 0.4 against 0.3, 0.2, 0.5, 0.1: 4 + 3 of 8. Class 1: positives 0.4, 0.3 against
            // 0.2, 0.3, 0.4, 0.6: 2.5 + 1.5 of 8. Class 2: positives 0.5, 0.3 against 0.1, 0.3, 0.2, 0.2: 4 + 3.5 of 8
            Assert.Equal(new[] { 0.875, 0.5, 0.9375 }, report.RocAucPerClass.Select(x => (double)(float)x), new Close());
            Near((0.875 + 0.5 + 0.9375) / 3, report.RocAuc);
            Assert.Equal(3, report.AveragePrecisionPerClass.Count);

            // the predictions: 0, 1, 2, 0 (the first of the tied 0.4), 0, 1
            Near(4.0 / 6, report.Accuracy);
            Near(4.0 / 6, report.TopKAccuracy(1));
            Near(1, report.TopKAccuracy(2));
            Near(1, report.Value(Metric.TopKAccuracy, 3));
        }

        [Fact]
        public void TopKAccuracy_MatchesScikitLearnAndRanksTiesByClass()
        {
            // top_k_accuracy_score([0, 1, 2, 2], [[0.5, 0.2, 0.2], [0.3, 0.4, 0.2], [0.2, 0.4, 0.3], [0.7, 0.2, 0.1]], k=2) = 0.75
            Quad[][] scores = Rows(new[] { 0.5f, 0.2f, 0.2f }, new[] { 0.3f, 0.4f, 0.2f }, new[] { 0.2f, 0.4f, 0.3f }, new[] { 0.7f, 0.2f, 0.1f });
            ClassificationReport report = Metrics.Classification(scores, new[] { 0, 1, 2, 2 });
            Near(0.75, report.TopKAccuracy(2));
            Near(0.5, report.TopKAccuracy(1));

            // of equal scores the lower class ranks first, as for the predicted class
            ClassificationReport tied = Metrics.Classification(Rows(new[] { 0.4f, 0.4f, 0.2f }), new[] { 1 });
            Near(0, tied.TopKAccuracy(1));
            Near(1, tied.TopKAccuracy(2));
            Assert.Throws<ArgumentOutOfRangeException>(() => tied.TopKAccuracy(0));
        }

        [Fact]
        public void LogLoss_MatchesScikitLearn()
        {
            // log_loss(["spam", "ham", "ham", "spam"], [[.1, .9], [.9, .1], [.8, .2], [.35, .65]]) = 0.21616...
            int[] labels = { 1, 0, 0, 1 };
            Quad[][] probabilities = Rows(new[] { 0.1f, 0.9f }, new[] { 0.9f, 0.1f }, new[] { 0.8f, 0.2f }, new[] { 0.35f, 0.65f });
            Near(0.21616187, Metrics.Classification(probabilities, labels).LogLoss);

            // the probability of class 1 alone gives the same
            Quad[][] single = Rows(new[] { 0.9f }, new[] { 0.1f }, new[] { 0.2f }, new[] { 0.65f });
            Near(0.21616187, Metrics.Classification(single, labels).Value(Metric.LogLoss));

            // a certain wrong answer is clipped to -ln(1e-7)
            Near(-Math.Log(1e-7), Metrics.Classification(Rows(new[] { 1f, 0f }), new[] { 1 }).LogLoss, 3);
        }

        [Fact]
        public void Classification_DegenerateCasesAreDeterministic()
        {
            // four classes, class 3 never a target nor predicted, class 2 predicted but never a target
            int[] labels = { 0, 0, 1, 1 };
            Quad[][] scores = Rows(new[] { 0.9f, 0.1f, 0, 0 }, new[] { 0.2f, 0.1f, 0.7f, 0 }, new[] { 0.1f, 0.8f, 0.1f, 0 }, new[] { 0.6f, 0.4f, 0, 0 });
            ClassificationReport report = Metrics.Classification(scores, labels);

            // per class: precision 1/2, 1, 0 (no true positive), 0 (never predicted: zero division gives 0)
            Assert.Equal(new[] { 0.5, 1, 0, 0 }, report.Precision.Select(x => (double)(float)x), new Close());
            Assert.Equal(new[] { 0.5, 0.5, 0, 0 }, report.Recall.Select(x => (double)(float)x), new Close());

            // the macro averages leave out class 3, which is neither a target nor predicted
            Near((0.5 + 1 + 0) / 3, report.MacroPrecision);
            Near((0.5 + 0.5 + 0) / 3, report.MacroRecall);

            // ROC-AUC and average precision are NaN for the classes without positives, and the macro average skips them
            Assert.True(float.IsNaN(report.RocAucPerClass[2]));
            Assert.True(float.IsNaN(report.RocAucPerClass[3]));
            Assert.True(float.IsNaN(report.AveragePrecisionPerClass[3]));
            Near(((float)report.RocAucPerClass[0] + (float)report.RocAucPerClass[1]) / 2, report.RocAuc);

            // a binary problem with one class only has no ROC-AUC
            ClassificationReport single = Metrics.Classification(Rows(new[] { 0.3f }, new[] { 0.6f }), new[] { 1, 1 });
            Assert.True(float.IsNaN(single.RocAuc));
            Assert.True(float.IsNaN(Metrics.AveragePrecision(new Quad[] { 0.1f }, new[] { false })));

            // the binary metrics need two classes
            Assert.Throws<InvalidOperationException>(() => report.Value(Metric.BinaryF1));
            Assert.Throws<ArgumentException>(() => report.Value(Metric.R2));
        }

        [Fact]
        public void Classification_RejectsBadInput()
        {
            Quad[][] scores = Rows(new[] { 0.5f, 0.5f });
            Assert.Throws<ArgumentOutOfRangeException>(() => Metrics.Classification(scores, new[] { 2 }));
            Assert.Throws<ArgumentException>(() => Metrics.Classification(scores, new[] { 0, 1 }));
            Assert.Throws<ArgumentException>(() => Metrics.Classification(Array.Empty<Quad[]>(), Array.Empty<int>()));
            Assert.Throws<ArgumentException>(() => Metrics.Classification(Rows(new[] { 0.5f, 0.5f }, new[] { 1f }), new[] { 0, 1 }));
            Assert.Throws<ArgumentException>(() => Metrics.Classification(scores, Rows(new[] { 1f, 0, 0 })));
            Assert.Throws<ArgumentOutOfRangeException>(() => Metrics.Classification(scores, new[] { 0 }, float.NaN));
        }

        [Fact]
        public void Regression_MatchesScikitLearn()
        {
            // y_true = [3, -0.5, 2, 7], y_pred = [2.5, 0.0, 2, 8]: MAE 0.5, MSE 0.375, R² 0.9486..., MAPE 0.3273...
            RegressionReport report = Metrics.Regression(Rows(new[] { 2.5f }, new[] { 0f }, new[] { 2f }, new[] { 8f }),
                                                         Rows(new[] { 3f }, new[] { -0.5f }, new[] { 2f }, new[] { 7f }));
            Near(0.5, report.MeanAbsoluteError);
            Near(0.375, report.MeanSquaredError);
            Near(Math.Sqrt(0.375), report.RootMeanSquaredError);
            Near(0.94860814, report.R2);
            Near(((0.5 / 3) + 1 + 0 + (1.0 / 7)) / 4, report.MeanAbsolutePercentageError);
            Assert.Equal(4, report.SampleCount);
            Assert.Equal(1, report.OutputCount);
        }

        [Fact]
        public void Regression_AveragesOutputsUniformly()
        {
            // y_true = [[0.5, 1], [-1, 1], [7, -6]], y_pred = [[0, 2], [-1, 2], [8, -5]]: MAE 0.75 (0.5, 1), MSE 0.7083
            // (0.4167, 1), RMSE 0.8227 (0.6455, 1), R² 0.9368 (0.9654, 0.9082), MAPE 0.5516
            RegressionReport report = Metrics.Regression(Rows(new[] { 0f, 2 }, new[] { -1f, 2 }, new[] { 8f, -5 }),
                                                         Rows(new[] { 0.5f, 1 }, new[] { -1f, 1 }, new[] { 7f, -6 }));
            Near(0.75, report.MeanAbsoluteError);
            Assert.Equal(new[] { 0.5, 1 }, report.MeanAbsoluteErrorPerOutput.Select(x => (double)(float)x), new Close());
            Near(0.70833333, report.MeanSquaredError);
            Assert.Equal(new[] { 0.41666667, 1 }, report.MeanSquaredErrorPerOutput.Select(x => (double)(float)x), new Close());
            Near(0.82274861, report.RootMeanSquaredError);
            Assert.Equal(new[] { 0.64549722, 1 }, report.RootMeanSquaredErrorPerOutput.Select(x => (double)(float)x), new Close());
            Near(0.93680051, report.R2);
            Assert.Equal(new[] { 0.96543779, 0.90816327 }, report.R2PerOutput.Select(x => (double)(float)x), new Close());
            Near(0.55158730, report.MeanAbsolutePercentageError);
            Near(0.55158730, report.Value(Metric.MeanAbsolutePercentageError));
            Assert.Throws<ArgumentException>(() => report.Value(Metric.Accuracy));
        }

        [Fact]
        public void Regression_DegenerateCasesAreDeterministic()
        {
            // MAPE skips the zero target: (|1 - 2| / 2 + |5 - 4| / 4) / 2
            RegressionReport skipped = Metrics.Regression(Rows(new[] { 1f }, new[] { 1f }, new[] { 5f }), Rows(new[] { 0f }, new[] { 2f }, new[] { 4f }));
            Near(0.375, skipped.MeanAbsolutePercentageError);

            // only zero targets: NaN; constant targets: R² 1 when exact, 0 otherwise
            RegressionReport zeros = Metrics.Regression(Rows(new[] { 0f }, new[] { 0f }), Rows(new[] { 0f }, new[] { 0f }));
            Assert.True(float.IsNaN(zeros.MeanAbsolutePercentageError));
            Near(1, zeros.R2);
            Near(0, Metrics.Regression(Rows(new[] { 1f }, new[] { 2f }, new[] { 1f }), Rows(new[] { 1f }, new[] { 1f }, new[] { 1f })).R2);

            // the MAPE of two outputs leaves out the one with only zero targets
            RegressionReport mixed = Metrics.Regression(Rows(new[] { 1f, 3f }, new[] { 1f, 3f }), Rows(new[] { 0f, 2f }, new[] { 0f, 4f }));
            Assert.True(float.IsNaN(mixed.MeanAbsolutePercentageErrorPerOutput[0]));
            Near(0.375, mixed.MeanAbsolutePercentageError);

            Assert.Throws<ArgumentException>(() => Metrics.Regression(Rows(new[] { 1f }), Rows(new[] { 1f, 2f })));
        }

        [Fact]
        public void Metric_DirectionAndKind()
        {
            Assert.True(Metrics.HigherIsBetter(Metric.Accuracy));
            Assert.True(Metrics.HigherIsBetter(Metric.RocAuc));
            Assert.True(Metrics.HigherIsBetter(Metric.R2));
            Assert.False(Metrics.HigherIsBetter(Metric.LogLoss));
            Assert.False(Metrics.HigherIsBetter(Metric.MeanAbsoluteError));
            Assert.False(Metrics.HigherIsBetter(Metric.RootMeanSquaredError));
            Assert.False(Metrics.HigherIsBetter(Metric.MeanAbsolutePercentageError));
            Assert.Throws<ArgumentOutOfRangeException>(() => Metrics.HigherIsBetter((Metric)99));
            Assert.True(Metrics.IsRegression(Metric.MeanSquaredError));
            Assert.False(Metrics.IsRegression(Metric.LogLoss));
        }

        private sealed class Close : System.Collections.Generic.IEqualityComparer<double>
        {
            public bool Equals(double x, double y) => Math.Abs(x - y) < 1e-5;

            public int GetHashCode(double obj) => 0;
        }
    }
}
