using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Data
{
    /// <summary>
    /// Training and test indexes of one fold or split
    /// </summary>
    public sealed class Fold
    {
        internal Fold(int[] training, int[] test)
        {
            Training = training;
            Test = test;
        }

        public IReadOnlyList<int> Training { get; }

        public IReadOnlyList<int> Test { get; }

        public IReadOnlyList<T> TrainingOf<T>(IReadOnlyList<T> samples) => Select(samples, Training);

        public IReadOnlyList<T> TestOf<T>(IReadOnlyList<T> samples) => Select(samples, Test);

        private static T[] Select<T>(IReadOnlyList<T> samples, IReadOnlyList<int> indexes)
        {
            ArgumentNullException.ThrowIfNull(samples);
            return indexes.Select(i => samples[i]).ToArray();
        }
    }

    /// <summary>
    /// Splits of a data set into training and test samples: a single split or k folds for cross-validation, optionally
    /// shuffled with a seed and stratified so every part has about the same share of every class
    /// </summary>
    public static class DataSplit
    {
        /// <summary>
        /// Training and test indexes of <paramref name="count"/> samples, <paramref name="testFraction"/> of them for the
        /// test (rounded, at least one). With <paramref name="labels"/> every class is split on its own
        /// </summary>
        public static Fold TrainTest(int count, float testFraction, int? seed = null, bool shuffle = true, IReadOnlyList<int> labels = null)
        {
            if (count < 2) throw new ArgumentOutOfRangeException(nameof(count), count, "At least two samples are needed");
            if (!(testFraction > 0 && testFraction < 1)) throw new ArgumentOutOfRangeException(nameof(testFraction), testFraction, "Must be in (0, 1)");
            CheckLabels(labels, count);

            var random = seed.HasValue ? new Random(seed.Value) : new Random();
            var test = new List<int>();
            var training = new List<int>();
            foreach (List<int> group in Groups(count, labels, shuffle, random))
            {
                int testCount = (int)Math.Round(group.Count * (double)testFraction);
                test.AddRange(group.Take(testCount));
                training.AddRange(group.Skip(testCount));
            }

            if (test.Count == 0)
            {
                test.Add(training[^1]);
                training.RemoveAt(training.Count - 1);
            }

            if (training.Count == 0) throw new ArgumentException("The split leaves no training samples", nameof(testFraction));
            return new Fold(Order(training, shuffle), Order(test, shuffle));
        }

        /// <summary>
        /// The samples and targets split into training and test parts; see <see cref="TrainTest(int, float, int?, bool, IReadOnlyList{int})"/>
        /// </summary>
        public static (IReadOnlyList<TInput> TrainingInputs, IReadOnlyList<TTarget> TrainingTargets, IReadOnlyList<TInput> TestInputs, IReadOnlyList<TTarget> TestTargets)
            TrainTest<TInput, TTarget>(IReadOnlyList<TInput> inputs, IReadOnlyList<TTarget> targets, float testFraction, int? seed = null, bool shuffle = true,
                                       IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));

            Fold fold = TrainTest(inputs.Count, testFraction, seed, shuffle, labels);
            return (fold.TrainingOf(inputs), fold.TrainingOf(targets), fold.TestOf(inputs), fold.TestOf(targets));
        }

        /// <summary>
        /// k folds for cross-validation: every sample is in the test part of exactly one fold, and the folds differ in
        /// size by at most one sample (per class, with <paramref name="labels"/>)
        /// </summary>
        public static IReadOnlyList<Fold> KFold(int count, int folds, int? seed = null, bool shuffle = true, IReadOnlyList<int> labels = null)
        {
            if (folds < 2) throw new ArgumentOutOfRangeException(nameof(folds), folds, "At least two folds are needed");
            if (count < folds) throw new ArgumentOutOfRangeException(nameof(count), count, "Every fold needs a sample");
            CheckLabels(labels, count);

            var random = seed.HasValue ? new Random(seed.Value) : new Random();
            var parts = Enumerable.Range(0, folds).Select(_ => new List<int>()).ToArray();
            int next = 0;
            foreach (List<int> group in Groups(count, labels, shuffle, random))
            {
                // dealt round-robin, continuing where the previous class ended, so the folds stay balanced
                foreach (int index in group)
                {
                    parts[next].Add(index);
                    next = (next + 1) % folds;
                }
            }

            return Enumerable.Range(0, folds)
                             .Select(k => new Fold(Order(parts.Where((_, j) => j != k).SelectMany(x => x), shuffle), Order(parts[k], shuffle)))
                             .ToArray();
        }

        /// <summary>
        /// The class of every one-hot (or soft-max) target, for stratification
        /// </summary>
        public static int[] Labels(IReadOnlyList<Quad[]> targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            return targets.Select(OneHot.Decode).ToArray();
        }

        private static IEnumerable<List<int>> Groups(int count, IReadOnlyList<int> labels, bool shuffle, Random random)
        {
            IEnumerable<List<int>> groups = labels == null
                ? new[] { Enumerable.Range(0, count).ToList() }
                : Enumerable.Range(0, count).GroupBy(i => labels[i]).OrderBy(x => x.Key).Select(x => x.ToList());

            foreach (List<int> group in groups)
            {
                if (shuffle) Shuffle(group, random);
                yield return group;
            }
        }

        private static int[] Order(IEnumerable<int> indexes, bool shuffle) => shuffle ? indexes.ToArray() : indexes.OrderBy(x => x).ToArray();

        private static void Shuffle(List<int> list, Random random)
        {
            for (int i = list.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (list[i], list[j]) = (list[j], list[i]);
            }
        }

        private static void CheckLabels(IReadOnlyList<int> labels, int count)
        {
            if (labels != null && labels.Count != count) throw new ArgumentException($"Expected {count} labels but found {labels.Count}", nameof(labels));
        }
    }
}
