using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Data
{
    /// <summary>
    /// One-hot vectors: class k of n is a vector of n zeros with a 1 at k
    /// </summary>
    public static class OneHot
    {
        public static Quad[] Encode(int index, int classes)
        {
            if (classes < 1) throw new ArgumentOutOfRangeException(nameof(classes), classes, "Must be greater than 0");
            if (index < 0 || index >= classes) throw new ArgumentOutOfRangeException(nameof(index), index, $"Must be in [0, {classes})");

            var vector = new Quad[classes];
            vector[index] = 1;
            return vector;
        }

        public static Quad[][] Encode(IEnumerable<int> indexes, int classes)
        {
            ArgumentNullException.ThrowIfNull(indexes);
            return indexes.Select(x => Encode(x, classes)).ToArray();
        }

        /// <summary>
        /// The index of the largest value, the first one on ties, such as the class a soft-max output predicts
        /// </summary>
        public static int Decode(Quad[] vector)
        {
            ArgumentNullException.ThrowIfNull(vector);
            if (vector.Length == 0) throw new ArgumentException("The vector is empty", nameof(vector));

            int best = 0;
            for (int i = 1; i < vector.Length; i++)
            {
                if ((float)vector[i] > (float)vector[best]) best = i;
            }

            return best;
        }
    }

    /// <summary>
    /// One-hot encoding of labels such as strings: the categories are the distinct training labels in sorted order (or
    /// given), and every label becomes a one-hot vector
    /// </summary>
    public sealed class CategoryEncoder<T>
        where T : notnull
    {
        private readonly Dictionary<T, int> indexes;

        public CategoryEncoder(IEnumerable<T> categories)
        {
            ArgumentNullException.ThrowIfNull(categories);
            Categories = categories.ToArray();
            if (Categories.Count == 0) throw new ArgumentException("At least one category is needed", nameof(categories));

            indexes = new Dictionary<T, int>();
            for (int i = 0; i < Categories.Count; i++)
            {
                if (!indexes.TryAdd(Categories[i], i)) throw new ArgumentException($"The category {Categories[i]} is given twice", nameof(categories));
            }
        }

        public IReadOnlyList<T> Categories { get; }

        /// <summary>
        /// The distinct labels, sorted, as categories
        /// </summary>
        public static CategoryEncoder<T> Fit(IEnumerable<T> labels)
        {
            ArgumentNullException.ThrowIfNull(labels);
            return new CategoryEncoder<T>(labels.Distinct().OrderBy(x => x));
        }

        public int IndexOf(T label)
        {
            if (!indexes.TryGetValue(label, out int index)) throw new ArgumentException($"The label {label} is not a known category", nameof(label));
            return index;
        }

        public Quad[] Encode(T label) => OneHot.Encode(IndexOf(label), Categories.Count);

        public Quad[][] Encode(IEnumerable<T> labels)
        {
            ArgumentNullException.ThrowIfNull(labels);
            return labels.Select(Encode).ToArray();
        }

        public T Decode(Quad[] vector)
        {
            ArgumentNullException.ThrowIfNull(vector);
            if (vector.Length != Categories.Count) throw new ArgumentException($"Expected {Categories.Count} values but found {vector.Length}", nameof(vector));
            return Categories[OneHot.Decode(vector)];
        }
    }
}
