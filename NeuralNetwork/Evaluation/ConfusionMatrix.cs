using System;

namespace ANN.Net.Evaluation
{
    /// <summary>
    /// Counts of samples by target class (rows) and predicted class (columns), as in scikit-learn's confusion_matrix
    /// </summary>
    public sealed class ConfusionMatrix
    {
        private readonly int[] counts;

        internal ConfusionMatrix(int classCount, int[] actual, int[] predicted)
        {
            ClassCount = classCount;
            counts = new int[classCount * classCount];
            for (int i = 0; i < actual.Length; i++) counts[(actual[i] * classCount) + predicted[i]]++;
            Total = actual.Length;
        }

        public int ClassCount { get; }

        /// <summary>
        /// Number of samples
        /// </summary>
        public int Total { get; }

        /// <summary>
        /// Samples of class <paramref name="actual"/> predicted as <paramref name="predicted"/>
        /// </summary>
        public int this[int actual, int predicted]
        {
            get
            {
                Check(actual, nameof(actual));
                Check(predicted, nameof(predicted));
                return counts[(actual * ClassCount) + predicted];
            }
        }

        /// <summary>
        /// Samples whose target is <paramref name="label"/> (the row sum, the support of the class)
        /// </summary>
        public int Actual(int label)
        {
            Check(label, nameof(label));
            int sum = 0;
            for (int p = 0; p < ClassCount; p++) sum += counts[(label * ClassCount) + p];
            return sum;
        }

        /// <summary>
        /// Samples predicted as <paramref name="label"/> (the column sum)
        /// </summary>
        public int Predicted(int label)
        {
            Check(label, nameof(label));
            int sum = 0;
            for (int a = 0; a < ClassCount; a++) sum += counts[(a * ClassCount) + label];
            return sum;
        }

        public int TruePositives(int label) => this[label, label];

        public int FalsePositives(int label) => Predicted(label) - TruePositives(label);

        public int FalseNegatives(int label) => Actual(label) - TruePositives(label);

        public int TrueNegatives(int label) => Total - Actual(label) - Predicted(label) + TruePositives(label);

        /// <summary>
        /// The counts as rows by target class
        /// </summary>
        public int[][] ToArray()
        {
            var rows = new int[ClassCount][];
            for (int a = 0; a < ClassCount; a++) rows[a] = counts.AsSpan(a * ClassCount, ClassCount).ToArray();
            return rows;
        }

        private void Check(int label, string name)
        {
            if (label < 0 || label >= ClassCount) throw new ArgumentOutOfRangeException(name, label, $"Classes are 0 to {ClassCount - 1}");
        }
    }
}
