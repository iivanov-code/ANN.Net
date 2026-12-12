using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Serialization;
using ANN.Net.Transformers;
using Xunit;

namespace ANN.Net.Tests.Transformers
{
    public class AttentionVariantTests
    {
        private const int LENGTH = 6;
        private const int DIMENSION = 8;
        private const double TIGHT = 3e-3;

        public static IEnumerable<object[]> Variants()
        {
            yield return new object[] { "grouped", new AttentionSettings { KeyValueHeadsCount = 2 }, false };
            yield return new object[] { "multi-query", new AttentionSettings { KeyValueHeadsCount = 1 }, true };
            yield return new object[] { "rotary", new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary }, true };
            yield return new object[] { "rotary grouped", new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, false };
            yield return new object[] { "alibi", new AttentionSettings { PositionEncoding = PositionEncodingType.ALiBi }, true };
            yield return new object[] { "relative", new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 8, RelativeMaxDistance = 6 }, false };
            yield return new object[] { "window", new AttentionSettings { WindowSize = 3 }, false };
            yield return new object[] { "causal window", new AttentionSettings { WindowSize = 2, PositionEncoding = PositionEncodingType.Rotary }, true };
            yield return new object[] { "sparse", new AttentionSettings { SparseBlockSize = 2, SparseWindowBlocks = 1, SparseGlobalBlocks = 1, SparseRandomBlocks = 1 }, false };
            yield return new object[] { "causal window sparse", new AttentionSettings { WindowSize = 3, SparseBlockSize = 2, SparseWindowBlocks = 3, SparseGlobalBlocks = 1, SparseRandomBlocks = 1 }, true };
            yield return new object[] { "latent", new AttentionSettings { LatentDimension = 3 }, false };
            yield return new object[] { "latent rotary", new AttentionSettings { LatentDimension = 3, PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, true };
            yield return new object[] { "memory-efficient", new AttentionSettings { Algorithm = AttentionAlgorithm.MemoryEfficient, PositionEncoding = PositionEncodingType.ALiBi }, true };
            yield return new object[] { "memory-efficient relative", new AttentionSettings { Algorithm = AttentionAlgorithm.MemoryEfficient, PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 6, RelativeMaxDistance = 4, KeyValueHeadsCount = 2 }, false };
            yield return new object[] { "linear", new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 16 }, false };
            yield return new object[] { "linear causal", new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 12, KeyValueHeadsCount = 2, PositionEncoding = PositionEncodingType.Rotary }, true };
        }

        private static MultiHeadAttention Attention(AttentionSettings settings, bool causal, int heads = 4, int seed = 3, bool cross = false)
        {
            using IDisposable seeded = Utils.NetworkUtils.SeedRandom(seed);
            return new MultiHeadAttention(DIMENSION, heads, causal, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>(), settings, cross);
        }

        private static void AssertInputGradients(Func<Quad[][], Quad[][]> propagate, Func<Quad[][], Quad[][]> backpropagate, Quad[][] inputs, Quad[][] upstream,
                                                 double tolerance = TIGHT)
        {
            var numeric = new double[inputs.Length][];
            for (int t = 0; t < inputs.Length; t++)
            {
                numeric[t] = new double[inputs[t].Length];
                for (int i = 0; i < inputs[t].Length; i++)
                {
                    Quad original = inputs[t][i];
                    inputs[t][i] = original + 1e-2f;
                    double plus = GradientChecker.Loss(propagate(inputs), upstream);
                    inputs[t][i] = original - 1e-2f;
                    double minus = GradientChecker.Loss(propagate(inputs), upstream);
                    inputs[t][i] = original;
                    numeric[t][i] = (plus - minus) / 2e-2;
                }
            }

            propagate(inputs);
            Quad[][] analytic = backpropagate(upstream);
            for (int t = 0; t < inputs.Length; t++)
            {
                for (int i = 0; i < inputs[t].Length; i++)
                {
                    double difference = Math.Abs(numeric[t][i] - analytic[t][i]);
                    Assert.True(difference <= tolerance * Math.Max(1, Math.Abs(numeric[t][i])), $"[{t}][{i}]: numeric {numeric[t][i]} vs analytic {(float)analytic[t][i]}");
                }
            }
        }

        [Theory]
        [MemberData(nameof(Variants))]
        public void SelfAttention_InputGradientsMatchFiniteDifferences(string name, AttentionSettings settings, bool causal)
        {
            Assert.NotNull(name);
            var random = new Random(11);
            MultiHeadAttention attention = Attention(settings, causal);
            if (attention.PositionBias?.Table != null)
            {
                for (int i = 0; i < attention.PositionBias.Table.Length; i++) attention.PositionBias.Table[i] = (Quad)(random.NextDouble() - 0.5);
            }

            AssertInputGradients(attention.Propagate, attention.Backpropagate,
                                 GradientChecker.RandomSequence(random, LENGTH, DIMENSION), GradientChecker.RandomSequence(random, LENGTH, DIMENSION));
        }

        [Theory]
        [InlineData(0)]
        [InlineData(3)]
        public void CrossAttention_MemoryGradientsMatchFiniteDifferences(int latent)
        {
            foreach (AttentionAlgorithm algorithm in new[] { AttentionAlgorithm.Standard, AttentionAlgorithm.MemoryEfficient, AttentionAlgorithm.Linear })
            {
                if (latent > 0 && algorithm == AttentionAlgorithm.Linear) continue;

                var random = new Random(12);
                var settings = new AttentionSettings { LatentDimension = (ushort)latent, Algorithm = algorithm, KeyValueHeadsCount = 2, RandomFeatures = 16,
                                                       PositionEncoding = PositionEncodingType.Rotary };
                MultiHeadAttention attention = Attention(settings, false, cross: true);
                Quad[][] queries = GradientChecker.RandomSequence(random, 3, DIMENSION);
                Quad[][] memory = GradientChecker.RandomSequence(random, 5, DIMENSION);
                Quad[][] upstream = GradientChecker.RandomSequence(random, 3, DIMENSION);

                AssertInputGradients(m => attention.Propagate(queries, m), g =>
                {
                    attention.Backpropagate(g, out Quad[][] memoryGradients);
                    return memoryGradients;
                }, memory, upstream);
                AssertInputGradients(q => attention.Propagate(q, memory), g => attention.Backpropagate(g, out _), queries, upstream);
            }
        }

        [Fact]
        public void Masks_InputGradientsMatchFiniteDifferences()
        {
            var random = new Random(13);
            var allowed = new bool[LENGTH, LENGTH];
            for (int q = 0; q < LENGTH; q++)
            {
                for (int k = 0; k < LENGTH; k++) allowed[q, k] = random.Next(3) > 0;
            }

            allowed[2, 0] = allowed[2, 1] = allowed[2, 2] = allowed[2, 3] = allowed[2, 4] = allowed[2, 5] = false;   // a query that sees nothing
            foreach (AttentionAlgorithm algorithm in new[] { AttentionAlgorithm.Standard, AttentionAlgorithm.MemoryEfficient })
            {
                foreach (AttentionMask mask in new[] { AttentionMask.FromMatrix(allowed), AttentionMask.Prefix(3), AttentionMask.SlidingWindow(2, causal: false) })
                {
                    MultiHeadAttention attention = Attention(new AttentionSettings { Algorithm = algorithm, PositionEncoding = PositionEncodingType.ALiBi }, true);
                    AssertInputGradients(x => attention.Propagate(x, mask), attention.Backpropagate,
                                         GradientChecker.RandomSequence(random, LENGTH, DIMENSION), GradientChecker.RandomSequence(random, LENGTH, DIMENSION));
                }
            }
        }

        [Fact]
        public void AQueryThatSeesNothingGivesZero()
        {
            var allowed = new bool[3, 3];
            allowed[0, 0] = allowed[2, 1] = true;
            foreach (AttentionAlgorithm algorithm in new[] { AttentionAlgorithm.Standard, AttentionAlgorithm.MemoryEfficient })
            {
                MultiHeadAttention attention = Attention(new AttentionSettings { Algorithm = algorithm }, false);
                Quad[][] outputs = attention.Propagate(GradientChecker.RandomSequence(new Random(1), 3, DIMENSION), AttentionMask.FromMatrix(allowed));
                for (int c = 0; c < DIMENSION; c++) Assert.Equal((float)attention.OutputProjection.Biases[c], (float)outputs[1][c]);
                Assert.All(attention.AttentionWeights.SelectMany(x => x[1]), w => Assert.Equal(0f, (float)w));
                Assert.Equal(1f, (float)attention.AttentionWeights[0][2][1], 5);
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void AttentionDropout_GradientsMatchFiniteDifferencesForAFixedMask(bool memoryEfficient)
        {
            var random = new Random(14);
            var settings = new AttentionSettings { Dropout = 0.3f, Algorithm = memoryEfficient ? AttentionAlgorithm.MemoryEfficient : AttentionAlgorithm.Standard };
            MultiHeadAttention attention = Attention(settings, true);
            Utils.Dropout dropout = attention.WeightDropout;
            Assert.NotNull(dropout);

            Quad[][] PropagateWithTheSameMask(Quad[][] x)
            {
                dropout.Restore(dropout.Seed, 5);
                return attention.Propagate(x);
            }

            AssertInputGradients(PropagateWithTheSameMask, attention.Backpropagate,
                                 GradientChecker.RandomSequence(random, LENGTH, DIMENSION), GradientChecker.RandomSequence(random, LENGTH, DIMENSION));

            // the mask changes from one training propagation to the next, and does nothing outside training
            Quad[][] inputs = GradientChecker.RandomSequence(random, LENGTH, DIMENSION);
            Quad[][] first = attention.Propagate(inputs);
            Quad[][] second = attention.Propagate(inputs);
            Assert.NotEqual(first.SelectMany(x => x).Select(x => (float)x), second.SelectMany(x => x).Select(x => (float)x));
        }

        [Fact]
        public void AttentionDropout_DoesNothingOutsideTraining()
        {
            var mode = new ANN.Net.Convolutional.NetworkMode { Training = false };
            using (Utils.NetworkUtils.SeedRandom(5))
            {
                var dropped = new MultiHeadAttention(DIMENSION, 2, true, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>(),
                                                     new AttentionSettings { Dropout = 0.5f }, false, mode);
                using IDisposable again = Utils.NetworkUtils.SeedRandom(5);
                var plain = new MultiHeadAttention(DIMENSION, 2, true, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
                Quad[][] inputs = GradientChecker.RandomSequence(new Random(2), LENGTH, DIMENSION);
                AssertEqual(plain.Propagate(inputs), dropped.Propagate(inputs), 0);
            }
        }

        [Fact]
        public void RelativeBias_TableGradientsMatchFiniteDifferences()
        {
            var random = new Random(15);
            var optimizers = new List<LearningRateOptimizer>();
            MultiHeadAttention attention;
            using (Utils.NetworkUtils.SeedRandom(4))
            {
                attention = new MultiHeadAttention(DIMENSION, 2, false, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers,
                                                   new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 6, RelativeMaxDistance = 4 });
            }

            Quad[] table = attention.PositionBias.Table;
            for (int i = 0; i < table.Length; i++) table[i] = (Quad)(random.NextDouble() - 0.5);
            Quad[][] inputs = GradientChecker.RandomSequence(random, LENGTH, DIMENSION);
            Quad[][] upstream = GradientChecker.RandomSequence(random, LENGTH, DIMENSION);

            var numeric = new double[table.Length];
            for (int i = 0; i < table.Length; i++)
            {
                Quad original = table[i];
                table[i] = original + 1e-2f;
                double plus = GradientChecker.Loss(attention.Propagate(inputs), upstream);
                table[i] = original - 1e-2f;
                double minus = GradientChecker.Loss(attention.Propagate(inputs), upstream);
                table[i] = original;
                numeric[i] = (plus - minus) / 2e-2;
            }

            var before = (Quad[])table.Clone();
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = 1f;
            attention.Propagate(inputs);
            attention.Backpropagate(upstream);
            Assert.Contains(numeric, x => Math.Abs(x) > 1e-3);
            for (int i = 0; i < table.Length; i++) Assert.True(Math.Abs(numeric[i] - (before[i] - table[i])) <= TIGHT, $"bucket {i}: {numeric[i]} vs {before[i] - table[i]}");
        }

        [Fact]
        public void FullKeyValueHeads_EqualTheDefaultExactly()
        {
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(3), LENGTH, DIMENSION);
            Quad[][] upstream = GradientChecker.RandomSequence(new Random(4), LENGTH, DIMENSION);
            MultiHeadAttention plain = Attention(null, true);
            MultiHeadAttention grouped = Attention(new AttentionSettings { KeyValueHeadsCount = 4, Algorithm = AttentionAlgorithm.Standard }, true);
            AssertEqual(plain.Propagate(inputs), grouped.Propagate(inputs), 0);
            AssertEqual(plain.Backpropagate(upstream), grouped.Backpropagate(upstream), 0);
        }

        [Fact]
        public void Masks_ReplaceTheCausalSetting()
        {
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(3), LENGTH, DIMENSION);
            MultiHeadAttention causal = Attention(null, true);
            MultiHeadAttention full = Attention(null, false);
            AssertEqual(causal.Propagate(inputs), full.Propagate(inputs, AttentionMask.Causal), 0);
            AssertEqual(full.Propagate(inputs), causal.Propagate(inputs, AttentionMask.Full), 0);

            MultiHeadAttention windowed = Attention(new AttentionSettings { WindowSize = 3 }, true);
            AssertEqual(windowed.Propagate(inputs), full.Propagate(inputs, AttentionMask.SlidingWindow(3, causal: true)), 0);

            // a mask and the window apply together
            MultiHeadAttention window = Attention(new AttentionSettings { WindowSize = 2 }, false);
            AssertEqual(window.Propagate(inputs, AttentionMask.Causal), full.Propagate(inputs, AttentionMask.SlidingWindow(2, causal: true)), 0);
        }

        [Theory]
        [InlineData(false, PositionEncodingType.None)]
        [InlineData(true, PositionEncodingType.ALiBi)]
        [InlineData(false, PositionEncodingType.RelativeBias)]
        [InlineData(true, PositionEncodingType.Rotary)]
        public void MemoryEfficientAttention_EqualsStandardAttention(bool causal, PositionEncodingType positions)
        {
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(3), LENGTH, DIMENSION, 2);
            Quad[][] upstream = GradientChecker.RandomSequence(new Random(4), LENGTH, DIMENSION);
            var window = AttentionMask.FromFunction((q, k) => (q + k) % 3 != 1 || q == k);
            foreach (AttentionMask mask in new[] { null, window })
            {
                foreach (float dropout in new[] { 0f, 0.4f })
                {
                    MultiHeadAttention standard = Attention(new AttentionSettings { PositionEncoding = positions, Dropout = dropout }, causal);
                    MultiHeadAttention efficient = Attention(new AttentionSettings { PositionEncoding = positions, Dropout = dropout, Algorithm = AttentionAlgorithm.MemoryEfficient }, causal);
                    if (standard.PositionBias?.Table != null)
                    {
                        for (int i = 0; i < standard.PositionBias.Table.Length; i++) standard.PositionBias.Table[i] = efficient.PositionBias.Table[i] = 0.1f * i;
                    }

                    AssertEqual(standard.Propagate(inputs, mask), efficient.Propagate(inputs, mask), 1e-5);
                    AssertEqual(standard.AttentionWeights.SelectMany(x => x).ToArray(), efficient.AttentionWeights.SelectMany(x => x).ToArray(), 1e-5);
                    AssertEqual(standard.Backpropagate(upstream), efficient.Backpropagate(upstream), 1e-4);
                }
            }
        }

        [Fact]
        public void LinearAttention_ApproximatesSoftMaxAttention()
        {
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(3), LENGTH, DIMENSION, 0.5);
            foreach (bool causal in new[] { false, true })
            {
                MultiHeadAttention exact = Attention(null, causal, heads: 2);
                MultiHeadAttention linear = Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 1024 }, causal, heads: 2);
                Quad[][] expected = exact.Propagate(inputs);
                Quad[][] actual = linear.Propagate(inputs);
                AssertEqual(expected, actual, 0.03);

                // and its weights are a distribution over the keys a query may see
                foreach (Quad[] row in linear.AttentionWeights.SelectMany(x => x)) Assert.Equal(1f, row.Sum(x => (float)x), 4);
                if (causal) Assert.Equal(0f, (float)linear.AttentionWeights[1][2][4]);
            }
        }

        [Fact]
        public void LinearFeatures_AreFixedByTheirSeedAndOrthogonalInBlocks()
        {
            var features = new LinearFeatures(10, 4, 7);
            var same = new LinearFeatures(10, 4, 7);
            var other = new LinearFeatures(10, 4, 8);
            Assert.Equal(features.Omega.SelectMany(x => x), same.Omega.SelectMany(x => x));
            Assert.NotEqual(features.Omega.SelectMany(x => x), other.Omega.SelectMany(x => x));
            for (int a = 0; a < 4; a++)
            {
                for (int b = a + 1; b < 4; b++) Assert.Equal(0, features.Omega[a].Zip(features.Omega[b], (x, y) => x * y).Sum(), 9);
            }
        }

        [Fact]
        public void Rotary_ScoresDependOnlyOnTheDistance()
        {
            var layout = new AttentionLayout(8, 2, true, false, new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, RotaryBase = 100 });
            var random = new Random(5);
            Quad[] query = GradientChecker.RandomSequence(random, 1, 4)[0];
            Quad[] key = GradientChecker.RandomSequence(random, 1, 4)[0];
            double Dot(int queryPosition, int keyPosition)
            {
                var q = (Quad[])query.Clone();
                var k = (Quad[])key.Clone();
                layout.Rotate(q, 4, queryPosition);
                layout.Rotate(k, 4, keyPosition);
                return q.Zip(k, (a, b) => (double)a * b).Sum();
            }

            Assert.Equal(Dot(5, 2), Dot(9, 6), 5);
            Assert.Equal(Dot(1, 3), Dot(11, 13), 5);
            Assert.NotEqual(Dot(5, 2), Dot(5, 3), 3);
            Assert.Equal(query.Zip(key, (a, b) => (double)a * b).Sum(), Dot(4, 4), 5);

            // the inverse rotation undoes it
            var rotated = (Quad[])query.Clone();
            layout.Rotate(rotated, 4, 7);
            layout.Rotate(rotated, 4, 7, inverse: true);
            for (int i = 0; i < 4; i++) Assert.Equal((float)query[i], (float)rotated[i], 5);

            // pairs are (i, i + d/2): the first angle is the position itself
            var unit = new Quad[] { 1, 0, 0, 0 };
            layout.Rotate(unit, 4, 1);
            Assert.Equal(Math.Cos(1), unit[0], 5);
            Assert.Equal(Math.Sin(1), unit[2], 5);
            Assert.Equal(0f, (float)unit[1]);
        }

        [Fact]
        public void LatentAttention_ScalesByTheWholeQueryKeyDimension()
        {
            var plain = new AttentionLayout(16, 2, true, false, new AttentionSettings { LatentDimension = 4 });
            Assert.Equal(0, plain.RotaryDimension);
            Assert.Equal(1 / Math.Sqrt(8), plain.Scale, 6);

            // the decoupled rotary part of DeepSeek: half a head, and the score scale counts it
            var rotary = new AttentionLayout(16, 2, true, false, new AttentionSettings { LatentDimension = 4, PositionEncoding = PositionEncodingType.Rotary });
            Assert.Equal(4, rotary.RotaryDimension);
            Assert.Equal(1 / Math.Sqrt(12), rotary.Scale, 6);
            Assert.Equal(1 / Math.Sqrt(8), new AttentionLayout(16, 2, true, true, new AttentionSettings { LatentDimension = 4, PositionEncoding = PositionEncodingType.Rotary }).Scale, 6);
        }

        [Fact]
        public void ALiBi_SlopesFollowThePaper()
        {
            Assert.Equal(Enumerable.Range(1, 8).Select(i => Math.Pow(2, -i)), PositionBias.Slopes(8));
            Assert.Equal(new[] { 0.25, 0.0625, 0.015625, 0.00390625, 0.5, 0.125 }, PositionBias.Slopes(6));
            Assert.Equal(Enumerable.Range(1, 4).Select(i => Math.Pow(2, -2 * i)), PositionBias.Slopes(4));

            MultiHeadAttention attention = Attention(new AttentionSettings { PositionEncoding = PositionEncodingType.ALiBi }, false, heads: 2);
            Assert.Equal(-0.0625 * 3, attention.PositionBias.Bias(0, 5, 2), 6);
            Assert.Equal(-0.0625 * 3, attention.PositionBias.Bias(0, 2, 5), 6);
            Assert.Equal(-Math.Pow(2, -8) * 4, attention.PositionBias.Bias(1, 0, 4), 6);
        }

        [Fact]
        public void RelativeBuckets_FollowT5()
        {
            var bidirectional = new PositionBias(new AttentionLayout(8, 2, false, false, new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias }),
                                                 OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            Assert.Equal(0, bidirectional.Bucket(0));
            Assert.Equal(1, bidirectional.Bucket(-1));
            Assert.Equal(17, bidirectional.Bucket(1));
            Assert.Equal(7, bidirectional.Bucket(-7));
            Assert.Equal(10, bidirectional.Bucket(-20));
            Assert.Equal(26, bidirectional.Bucket(20));
            Assert.Equal(15, bidirectional.Bucket(-200));
            Assert.Equal(31, bidirectional.Bucket(500));

            var causal = new PositionBias(new AttentionLayout(8, 2, true, false, new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias }),
                                          OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            Assert.Equal(0, causal.Bucket(3));
            Assert.Equal(15, causal.Bucket(-15));
            Assert.Equal(16, causal.Bucket(-16));
            Assert.Equal(19, causal.Bucket(-25));
            Assert.Equal(31, causal.Bucket(-1000));
        }

        [Fact]
        public void SparsePattern_HasTheWindowGlobalAndRandomBlocks()
        {
            var settings = new AttentionSettings { SparseBlockSize = 2, SparseWindowBlocks = 3, SparseGlobalBlocks = 1, SparseRandomBlocks = 1 };
            var layout = new AttentionLayout(8, 2, false, false, settings);
            const int length = 20;
            for (int q = 0; q < length; q++)
            {
                int block = q / 2;
                var blocks = Enumerable.Range(0, length).Where(k => layout.Allows(q, k, length, null)).Select(k => k / 2).Distinct().ToList();
                Assert.Contains(0, blocks);                       // global
                for (int b = Math.Max(0, block - 1); b <= Math.Min(9, block + 1); b++) Assert.Contains(b, blocks);
                if (block == 0) Assert.Equal(10, blocks.Count);   // a global block sees everything
                else Assert.True(blocks.Count <= 5, $"query {q} sees {blocks.Count} blocks");
            }

            Assert.Contains(Enumerable.Range(4, 16), q => Enumerable.Range(0, length).Count(k => layout.Allows(q, k, length, null)) == 10);

            var causal = new AttentionLayout(8, 2, true, false, settings);
            for (int q = 0; q < length; q++)
            {
                for (int k = q + 1; k < length; k++) Assert.False(causal.Allows(q, k, length, null));
            }
        }

        [Fact]
        public void Validation_RejectsImpossibleSettings()
        {
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { KeyValueHeadsCount = 3 }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { KeyValueHeadsCount = 8 }, false));
            Assert.Throws<ArgumentException>(() => new MultiHeadAttention(6, 2, false, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>(),
                                                                          new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary }));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, PositionEncoding = PositionEncodingType.ALiBi }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, WindowSize = 2 }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, Dropout = 0.1f }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, LatentDimension = 2 }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { Dropout = 1 }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { SparseBlockSize = 2, SparseWindowBlocks = 2 }, false));
            Assert.Throws<ArgumentException>(() => Attention(new AttentionSettings { PositionEncoding = (PositionEncodingType)9 }, false));
            Assert.Throws<NotSupportedException>(() => Attention(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear }, false)
                                                     .Propagate(new Quad[2][] { new Quad[DIMENSION], new Quad[DIMENSION] }, AttentionMask.Causal));
        }

        private static TransformerSettings Transformer(AttentionSettings attention, bool causal = true, NormalizationType normalization = NormalizationType.LayerNorm,
                                                       FeedForwardType feedForward = FeedForwardType.Matrix) => new TransformerSettings
        {
            InputDimension = 5,
            ModelDimension = DIMENSION,
            HeadsCount = 4,
            FeedForwardDimension = 12,
            LayersCount = 2,
            OutputDimension = 4,
            MaxSequenceLength = 9,
            UseCausalMask = causal,
            OutputApplySoftMax = true,
            Attention = attention,
            Normalization = normalization,
            FeedForwardType = feedForward,
            FeedForwardActivationType = feedForward == FeedForwardType.Gated ? ActivationTypes.SWISH : ActivationTypes.RELU,
            Seed = 8
        };

        [Theory]
        [MemberData(nameof(Variants))]
        public void Transformer_DecodingMatchesPropagation(string name, AttentionSettings settings, bool causal)
        {
            Assert.NotNull(name);
            if (!causal) return;

            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(settings, normalization: NormalizationType.RMSNorm, feedForward: FeedForwardType.Gated));
            network.Training = false;

            // trained networks have biases; decoding folds those of latent attention in its own way
            var random = new Random(7);
            foreach (MultiHeadAttention attention in network.Blocks.Select(x => x.Attention))
            {
                foreach (LinearProjection projection in new[] { attention.QueryProjection, attention.KeyProjection, attention.ValueProjection, attention.LatentProjection,
                                                                attention.RotaryQueryProjection, attention.RotaryKeyProjection, attention.OutputProjection })
                {
                    if (projection == null) continue;
                    for (int i = 0; i < projection.Biases.Length; i++) projection.Biases[i] = (Quad)(random.NextDouble() - 0.5);
                }
            }

            Quad[][] sequence = GradientChecker.RandomSequence(new Random(4), 9, 5);
            Quad[][] expected = network.Propagate(sequence);
            IDecodingSession session = network.BeginDecoding();
            double tolerance = settings.LatentDimension > 0 || settings.Algorithm == AttentionAlgorithm.MemoryEfficient ? 1e-5 : 0;
            for (int t = 0; t < sequence.Length; t++) AssertEqual(new[] { expected[t] }, new[] { session.Next(sequence[t]) }, tolerance);

            // or the prompt at once and then one position at a time
            IDecodingSession resumed = network.BeginDecoding(sequence.Take(4).ToArray(), null, out Quad[][] promptOutputs);
            Assert.Equal(4, resumed.Length);
            AssertEqual(expected.Take(4).ToArray(), promptOutputs, 0);
            for (int t = 4; t < sequence.Length; t++) AssertEqual(new[] { expected[t] }, new[] { resumed.Next(sequence[t]) }, Math.Max(tolerance, 1e-6));
        }

        [Fact]
        public void Transformer_DecodesAfterAPrefixPrompt()
        {
            foreach (var settings in new[] { null, new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 },
                                             new AttentionSettings { LatentDimension = 3, PositionEncoding = PositionEncodingType.ALiBi } })
            {
                var network = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(settings));
                Quad[][] sequence = GradientChecker.RandomSequence(new Random(6), 8, 5);
                AttentionMask prefix = AttentionMask.Prefix(3);
                network.Training = false;
                Quad[][] expected = network.Propagate(sequence, prefix);

                IDecodingSession session = network.BeginDecoding(sequence.Take(3).ToArray(), prefix, out Quad[][] prompt);
                AssertEqual(expected.Take(3).ToArray(), prompt, 0);
                for (int t = 3; t < 8; t++) AssertEqual(new[] { expected[t] }, new[] { session.Next(sequence[t]) }, 1e-5);

                // the prefix sees itself in both directions: its outputs differ from a causal run
                Quad[][] causalOutputs = network.Propagate(sequence);
                Assert.NotEqual((float)causalOutputs[0][0], (float)expected[0][0]);
                AssertEqual(causalOutputs.Skip(3).ToArray(), expected.Skip(3).ToArray(), -1);
            }
        }

        [Fact]
        public void Transformer_LearnsWithModernParts()
        {
            var settings = Transformer(new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2, Dropout = 0.1f },
                                       normalization: NormalizationType.RMSNorm, feedForward: FeedForwardType.Gated);
            settings.OptimizerType = OptimizerTypes.Adam;
            settings.LabelSmoothing = 0.1f;
            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;

            // the output at every position is the class of the input two positions back
            var random = new Random(9);
            var sequences = new List<Quad[][]>();
            var targets = new List<Quad[][]>();
            for (int s = 0; s < 24; s++)
            {
                int[] classes = Enumerable.Range(0, 8).Select(_ => random.Next(4)).ToArray();
                sequences.Add(classes.Select(c => Enumerable.Range(0, 5).Select(i => (Quad)(i == c ? 1 : 0)).ToArray()).ToArray());
                targets.Add(classes.Select((c, t) => Enumerable.Range(0, 4).Select(i => (Quad)(i == (t >= 2 ? classes[t - 2] : 0) ? 1 : 0)).ToArray()).ToArray());
            }

            Quad first = network.TrainBatch(sequences, targets);
            Quad last = first;
            for (int epoch = 0; epoch < 60; epoch++) last = network.TrainBatch(sequences, targets);
            Assert.True(last < first * 0.6f, $"loss {first} -> {last}");
        }

        [Fact]
        public void Transformer_MaskedBatchesDoNotDependOnThreads()
        {
            var settings = Transformer(new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, Dropout = 0.2f, Algorithm = AttentionAlgorithm.MemoryEfficient },
                                       causal: false);
            var random = new Random(3);
            var sequences = Enumerable.Range(0, 6).Select(_ => GradientChecker.RandomSequence(random, 5, 5)).ToList();
            var targets = Enumerable.Range(0, 6).Select(_ => GradientChecker.RandomSequence(random, 5, 4)).ToList();
            var masks = Enumerable.Range(0, 6).Select(i => i % 2 == 0 ? null : AttentionMask.Prefix(i)).ToList();

            float[] Train(int threads)
            {
                var network = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
                foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.05f;
                for (int step = 0; step < 3; step++) network.TrainBatch(sequences, targets, masks, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = threads });
                network.Training = false;
                return network.Propagate(sequences[0]).SelectMany(x => x).Select(x => (float)x).ToArray();
            }

            Assert.Equal(Train(1), Train(3));
        }

        [Fact]
        public void Transformer_SavedWithNewSettingsLoadsTheSame()
        {
            var settings = Transformer(new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, KeyValueHeadsCount = 2, Dropout = 0.1f, LatentDimension = 4 },
                                       normalization: NormalizationType.RMSNorm, feedForward: FeedForwardType.Gated);
            settings.Seed = null;
            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.05f;
            var random = new Random(2);
            Quad[][] sequence = GradientChecker.RandomSequence(random, 6, 5);
            network.TrainBatch(new[] { sequence }, new[] { GradientChecker.RandomSequence(random, 6, 4) });

            var linear = Transformer(new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 8 });
            linear.Seed = null;
            foreach (TransformerNetwork original in new[] { network, (TransformerNetwork)NetworkFactory.BuildTransformer(linear) })
            {
                using var stream = new MemoryStream();
                ModelSerializer.Save(original, stream);
                stream.Position = 0;
                var loaded = (TransformerNetwork)ModelSerializer.LoadSequence(stream);
                original.Training = loaded.Training = false;
                AssertEqual(original.Propagate(sequence), loaded.Propagate(sequence), 0);
                Assert.Equal(original.Settings.Attention.PositionEncoding, loaded.Settings.Attention.PositionEncoding);
                Assert.Equal(original.Settings.Normalization, loaded.Settings.Normalization);
            }
        }

        [Fact]
        public void CompactTransformer_RejectsWhatItCannotCompute()
        {
            Assert.Throws<NotSupportedException>(() => new ANN.Net.Compact.CompactTransformer((TransformerNetwork)NetworkFactory.BuildTransformer(
                Transformer(new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary }))));
            Assert.Throws<NotSupportedException>(() => new ANN.Net.Compact.CompactTransformer((TransformerNetwork)NetworkFactory.BuildTransformer(
                Transformer(null, normalization: NormalizationType.RMSNorm))));
            Assert.Throws<NotSupportedException>(() => new ANN.Net.Compact.CompactTransformer((TransformerNetwork)NetworkFactory.BuildTransformer(
                Transformer(null, feedForward: FeedForwardType.Gated))));

            // exact attention computed either way still compacts
            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(new AttentionSettings { Algorithm = AttentionAlgorithm.MemoryEfficient, Dropout = 0.2f }));
            network.Training = false;
            var compact = new ANN.Net.Compact.CompactTransformer(network);
            Quad[][] sequence = GradientChecker.RandomSequence(new Random(1), 5, 5);
            AssertEqual(network.Propagate(sequence), compact.Propagate(sequence), 1e-5);
        }

        [Theory]
        [InlineData(PositionEncodingType.Rotary, 0)]
        [InlineData(PositionEncodingType.ALiBi, 4)]
        [InlineData(PositionEncodingType.RelativeBias, 0)]
        public void EncoderDecoder_DecodingMatchesPropagation(PositionEncodingType positions, int latent)
        {
            foreach (AttentionAlgorithm algorithm in new[] { AttentionAlgorithm.Standard, AttentionAlgorithm.Linear })
            {
                if (algorithm == AttentionAlgorithm.Linear && (positions != PositionEncodingType.Rotary || latent > 0)) continue;

                var settings = new EncoderDecoderSettings
                {
                    SourceDimension = 3, DecoderInputDimension = 4, ModelDimension = DIMENSION, HeadsCount = 2, FeedForwardDimension = 10,
                    EncoderLayersCount = 1, DecoderLayersCount = 2, OutputDimension = 4, MaxSourceLength = 6, MaxTargetLength = 6, OutputApplySoftMax = true,
                    Attention = new AttentionSettings { PositionEncoding = positions, LatentDimension = (ushort)latent, KeyValueHeadsCount = 1, Algorithm = algorithm },
                    Normalization = NormalizationType.RMSNorm, Seed = 4
                };
                var network = (EncoderDecoderNetwork)NetworkFactory.BuildEncoderDecoder(settings);
                network.Training = false;
                var random = new Random(5);
                Quad[][] source = GradientChecker.RandomSequence(random, 5, 3);
                Quad[][] inputs = GradientChecker.RandomSequence(random, 6, 4);
                Quad[][] expected = network.Propagate(source, inputs);
                IDecodingSession session = network.BeginDecoding(source);
                for (int t = 0; t < inputs.Length; t++) AssertEqual(new[] { expected[t] }, new[] { session.Next(inputs[t]) }, 1e-5);
            }
        }

        [Fact]
        public void LabelSmoothing_MovesTargetsTowardsUniform()
        {
            Quad[][] smoothed = TransformerNetwork.SmoothLabels(new[] { new Quad[] { 0, 1, 0, 0 } }, 0.2f, softMax: true);
            Assert.Equal(new[] { 0.05f, 0.85f, 0.05f, 0.05f }, smoothed[0].Select(x => (float)x));
            Quad[][] linear = TransformerNetwork.SmoothLabels(new[] { new Quad[] { 0, 1 } }, 0.2f, softMax: false);
            Assert.Equal(new[] { 0f, 1f }, linear[0].Select(x => (float)x));

            var plain = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(null));
            var settings = Transformer(null);
            settings.LabelSmoothing = 0.2f;
            var smoothing = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
            Quad[][] sequence = GradientChecker.RandomSequence(new Random(1), 3, 5);
            var target = new[] { new Quad[] { 0, 1, 0, 0 }, new Quad[] { 1, 0, 0, 0 }, new Quad[] { 0, 0, 0, 1 } };
            plain.Propagate(sequence);
            smoothing.Propagate(sequence);
            plain.Backpropagate(target);
            smoothing.Backpropagate(target);
            Assert.Equal((float)(plain.Values[0][1] - 0.85f), (float)smoothing.Errors[0][1], 5);
            Assert.Equal((float)(plain.Values[0][0] - 0.05f), (float)smoothing.Errors[0][0], 5);
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 2, ModelDimension = 4, HeadsCount = 2, FeedForwardDimension = 4, LayersCount = 1, OutputDimension = 2, MaxSequenceLength = 2,
                LabelSmoothing = 1
            }));
        }

        [Fact]
        public void RMSNormalizationAndGatedFeedForward_InputGradientsMatchFiniteDifferences()
        {
            var random = new Random(16);
            var normalization = new RMSNormalization(DIMENSION, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            for (int i = 0; i < DIMENSION; i++) normalization.Gains[i] = (Quad)(0.5 + random.NextDouble());
            AssertInputGradients(normalization.Propagate, normalization.Backpropagate,
                                 GradientChecker.RandomSequence(random, LENGTH, DIMENSION, 2), GradientChecker.RandomSequence(random, LENGTH, DIMENSION));

            // y = x / rms(x) * g
            Quad[] output = normalization.Propagate(new[] { new Quad[] { 3, 4, 0, 0, 0, 0, 0, 0 } })[0];
            double rms = Math.Sqrt((25.0 / 8) + RMSNormalization.EPSILON);
            Assert.Equal(3 / rms * normalization.Gains[0], output[0], 5);

            foreach (ActivationTypes activation in new[] { ActivationTypes.SWISH, ActivationTypes.GELU })
            {
                using IDisposable seed = Utils.NetworkUtils.SeedRandom(3);
                var gated = new GatedFeedForwardNetwork(DIMENSION, 10, activation, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
                AssertInputGradients(gated.Propagate, gated.Backpropagate,
                                     GradientChecker.RandomSequence(random, LENGTH, DIMENSION), GradientChecker.RandomSequence(random, LENGTH, DIMENSION));
            }
        }

        [Fact]
        public void EncoderBlocks_WithModernParts_InputGradientsMatchFiniteDifferences()
        {
            var random = new Random(17);
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(17);
            var block = new TransformerEncoderBlock(DIMENSION, 4, 10, true, ActivationTypes.SWISH, FeedForwardType.Gated, OptimizerTypes.Normal, WeightInitType.Xavier,
                                                    new List<LearningRateOptimizer>(), attentionSettings: new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 },
                                                    normalization: NormalizationType.RMSNorm);
            AssertInputGradients(block.Propagate, block.Backpropagate,
                                 GradientChecker.RandomSequence(random, LENGTH, DIMENSION), GradientChecker.RandomSequence(random, LENGTH, DIMENSION), 5e-3);
        }

        /// <summary>
        /// Equal within <paramref name="tolerance"/>; a negative tolerance only checks that something differs
        /// </summary>
        private static void AssertEqual(Quad[][] expected, Quad[][] actual, double tolerance)
        {
            Assert.Equal(expected.Length, actual.Length);
            bool differs = false;
            for (int t = 0; t < expected.Length; t++)
            {
                Assert.Equal(expected[t].Length, actual[t].Length);
                for (int i = 0; i < expected[t].Length; i++)
                {
                    double difference = Math.Abs((double)expected[t][i] - actual[t][i]);
                    differs |= difference > 1e-6;
                    if (tolerance >= 0) Assert.True(difference <= tolerance, $"[{t}][{i}]: {(float)expected[t][i]} vs {(float)actual[t][i]}");
                }
            }

            if (tolerance < 0) Assert.True(differs, "Expected the values to differ");
        }
    }
}
