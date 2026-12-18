using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Adagrad, Adadelta, Lion, LAMB and Lookahead against steps computed by hand on tiny tensors
    /// </summary>
    public class OptimizerRuleTests
    {
        private static ArrayOptimizer Array(OptimizerTypes type, int length, float rate) => new ArrayOptimizer(type, length) { LearningRate = rate };

        private static void AssertValues(double[] expected, Quad[] actual, double tolerance = 1e-6)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"value {i}: expected {expected[i]:R}, got {(float)actual[i]:R}");
            }
        }

        [Fact]
        public void Adagrad_DividesByTheRootOfTheSumOfSquaredGradients()
        {
            var optimizer = Array(OptimizerTypes.Adagrad, 2, 0.1f);
            Quad[] values = { 1, -1 };

            // sums 0.25 and 4: 1 - 0.1 · 0.5 / 0.5 and -1 - 0.1 · (-2) / 2
            optimizer.Update(values, new Quad[] { 0.5f, -2 });
            AssertValues(new[] { 0.9, -0.9 }, values);

            // sums 1.25 and 4: 0.9 - 0.1 · 1 / √1.25; a zero gradient leaves the value
            optimizer.Update(values, new Quad[] { 1, 0 });
            AssertValues(new[] { 0.9 - (0.1 / Math.Sqrt(1.25)), -0.9 }, values);
        }

        [Fact]
        public void Adadelta_StepsByTheRatioOfTheRootMeanSquares()
        {
            var optimizer = Array(OptimizerTypes.Adadelta, 1, 1);
            Quad[] values = { 1 };

            // v = 0.1 · 4 = 0.4, Δ = √1e-6 / √(0.4 + 1e-6) · 2, u = 0.1 Δ²
            double v = 0.4, delta = Math.Sqrt(1e-6) / Math.Sqrt(v + 1e-6) * 2, u = 0.1 * delta * delta;
            optimizer.Update(values, new Quad[] { 2 });
            AssertValues(new[] { 1 - delta }, values);
            Assert.Equal(0.99683773, (float)values[0], 6);

            // v = 0.9 · 0.4 + 0.4, Δ = √(u + 1e-6) / √(v + 1e-6) · 2
            v = (0.9 * v) + 0.4;
            double second = Math.Sqrt(u + 1e-6) / Math.Sqrt(v + 1e-6) * 2;
            optimizer.Update(values, new Quad[] { 2 });
            AssertValues(new[] { 1 - delta - second }, values);
            Assert.Equal(0.9935933, (float)values[0], 6);
        }

        [Fact]
        public void Lion_StepsByTheSignOfTheInterpolatedMomentum()
        {
            var optimizer = Array(OptimizerTypes.Lion, 3, 0.1f);
            Quad[] values = { 1, -1, 0.5f };

            // m = 0, so the signs are those of the gradients; a zero gradient takes no step. Then m = 0.01 · g
            optimizer.Update(values, new Quad[] { 0.3f, -0.2f, 0 });
            AssertValues(new[] { 0.9, -0.9, 0.5 }, values);

            // 0.9 · 0.003 - 0.1 < 0, 0.9 · (-0.002) - 0.1 < 0, 0 + 0.1 > 0
            optimizer.Update(values, new Quad[] { -1, -1, 1 });
            AssertValues(new[] { 1.0, -0.8, 0.4 }, values);
        }

        [Fact]
        public void Lion_DecaysTheWeightsDecoupled()
        {
            var optimizer = new ArrayOptimizer(OptimizerTypes.Lion, 2) { LearningRate = 0.1f, WeightDecay = 0.5f };
            Quad[] values = { 1, -1 };

            // w (1 - 0.1 · 0.5) - 0.1 sign(0.1 g)
            optimizer.Update(values, new Quad[] { 1, 1 });
            AssertValues(new[] { 0.85, -1.05 }, values);
        }

        [Fact]
        public void Lamb_ScalesTheStepOfATensorByItsTrustRatio()
        {
            var optimizer = Array(OptimizerTypes.Lamb, 2, 0.1f);
            Quad[] values = { 3, 4 };

            // first step: r = g / (|g| + 1e-6) ≈ ±1, trust ratio ‖(3, 4)‖ / ‖r‖ = 5 / √2
            optimizer.Update(values, new Quad[] { 1, -1 });
            AssertValues(new[] { 3 - (0.5 / Math.Sqrt(2)), 4 + (0.5 / Math.Sqrt(2)) }, values, 1e-5);
        }

        [Fact]
        public void Lamb_PutsTheWeightDecayThroughTheTrustRatio()
        {
            var optimizer = new ArrayOptimizer(OptimizerTypes.Lamb, 2) { LearningRate = 0.1f, WeightDecay = 0.1f };
            Quad[] values = { 3, 4 };

            // r = g / (|g| + 1e-6) + 0.1 w ≈ (1.3, -0.6), trust ratio 5 / ‖r‖
            double[] r = { (1 / (1 + 1e-6)) + 0.3, (-1 / (1 + 1e-6)) + 0.4 };
            double ratio = 5 / Math.Sqrt((r[0] * r[0]) + (r[1] * r[1]));
            optimizer.Update(values, new Quad[] { 1, -1 });
            AssertValues(new[] { 3 - (0.1 * ratio * r[0]), 4 - (0.1 * ratio * r[1]) }, values, 1e-5);
            Assert.Equal(2.54602, (float)values[0], 4);
        }

        [Fact]
        public void Lamb_TakesTheTrustRatioOneForZeroWeightsAndSingleValues()
        {
            // zero weights (a bias at the start): the Adam step with ε = 1e-6
            var zeros = Array(OptimizerTypes.Lamb, 2, 0.1f);
            Quad[] values = { 0, 0 };
            zeros.Update(values, new Quad[] { 2, -0.5f });
            AssertValues(new[] { -0.1 * 2 / (2 + 1e-6), 0.1 * 0.5 / (0.5 + 1e-6) }, values);

            // a value of its own: the Adam step plus the weight decay
            var single = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Lamb);
            single.LearningRate = 0.1f;
            single.WeightDecay = 0.5f;
            Quad weight = ((IOptimizer)single).Calculate(1, 2);
            Assert.Equal(2 - (0.1 * ((1 / (1 + 1e-6)) + 1)), (float)weight, 6);
        }

        [Fact]
        public void Lamb_StepInPieces_IsTheStepOfTheWholeTensor()
        {
            var random = new Random(3);
            Quad[] whole = Enumerable.Range(0, 10).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();
            Quad[] rows = (Quad[])whole.Clone();
            Quad[] elements = (Quad[])whole.Clone();
            var wholeOptimizer = Array(OptimizerTypes.Lamb, 10, 0.05f);
            ArrayOptimizer rowOptimizer = Array(OptimizerTypes.Lamb, 10, 0.05f).Quantizable(rows, 1);
            ArrayOptimizer elementOptimizer = Array(OptimizerTypes.Lamb, 10, 0.05f).Quantizable(elements, 1);

            for (int step = 0; step < 5; step++)
            {
                Quad[] gradients = Enumerable.Range(0, 10).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();
                wholeOptimizer.Update(whole, gradients);

                // as a matrix layer does, row by row, and as word2vec does, value by value
                rowOptimizer.Step(rows.AsSpan(0, 5), gradients.AsSpan(0, 5), 0);
                rowOptimizer.Step(rows.AsSpan(5, 5), gradients.AsSpan(5, 5), 5);
                rowOptimizer.Advance();
                for (int i = 0; i < 10; i++) elements[i] = elementOptimizer.Calculate(i, gradients[i], elements[i]);
                elementOptimizer.Advance();

                Assert.Equal(whole.Select(x => BitConverter.SingleToInt32Bits(x)), rows.Select(x => BitConverter.SingleToInt32Bits(x)));
                Assert.Equal(whole.Select(x => BitConverter.SingleToInt32Bits(x)), elements.Select(x => BitConverter.SingleToInt32Bits(x)));
            }

            // without the tensor a step in pieces cannot be applied
            var unbound = Array(OptimizerTypes.Lamb, 4, 0.1f);
            unbound.Step(new Quad[2], new Quad[] { 1, 1 }, 0);
            Assert.Throws<InvalidOperationException>(unbound.Advance);
        }

        [Fact]
        public void Lookahead_InterpolatesTheSlowWeightsEveryKSteps()
        {
            // plain gradient descent with a constant gradient of 1: the fast weight falls by 0.1 a step; every second step
            // the slow weight moves half of the way to it: 1 → (0.9, 0.8) → 0.9 → (0.8, 0.7) → 0.8
            var single = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Normal);
            single.LearningRate = 0.1f;
            single.LookaheadSteps = 2;
            var array = new ArrayOptimizer(OptimizerTypes.Normal, 2) { LearningRate = 0.1f, LookaheadSteps = 2 };
            Quad weight = 1;
            Quad[] values = { 1, -1 };
            double[] expected = { 0.9, 0.9, 0.8, 0.8, 0.7 };

            foreach (double value in expected)
            {
                weight = ((IOptimizer)single).Calculate(1, weight);
                array.Update(values, new Quad[] { 1, -1 });
                Assert.Equal(value, (float)weight, 6);
                AssertValues(new[] { value, -value }, values);
            }
        }

        [Theory]
        [MemberData(nameof(OptimizerTests.AllOptimizers), MemberType = typeof(OptimizerTests))]
        public void Lookahead_WrapsTheStepsOfTheBaseOptimizer(OptimizerTypes type)
        {
            // Lookahead by hand: the base optimizer runs on, its value restarts from the interpolation every k steps
            const int k = 3;
            const float alpha = 0.4f;
            var wrapped = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            var plain = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            wrapped.LearningRate = plain.LearningRate = 0.05f;
            wrapped.LookaheadSteps = k;
            wrapped.LookaheadAlpha = alpha;
            int count = type == OptimizerTypes.Lamb ? 1 : 7;
            var array = new ArrayOptimizer(type, count) { LearningRate = 0.05f, LookaheadSteps = k, LookaheadAlpha = alpha };

            var random = new Random(9);
            Quad weight = 0.6f, fast = 0.6f, slow = 0.6f;
            Quad[] values = Enumerable.Repeat((Quad)0.6f, count).ToArray();
            for (int step = 1; step <= 10; step++)
            {
                var gradient = (Quad)((random.NextDouble() * 2) - 1);
                weight = ((IOptimizer)wrapped).Calculate(gradient, weight);
                array.Update(values, Enumerable.Repeat(gradient, count).ToArray());

                fast = ((IOptimizer)plain).Calculate(gradient, fast);
                if (step % k == 0)
                {
                    slow += alpha * (fast - slow);
                    fast = slow;
                }

                Assert.Equal(BitConverter.SingleToInt32Bits(fast), BitConverter.SingleToInt32Bits(weight));
                Assert.All(values, x => Assert.Equal(BitConverter.SingleToInt32Bits(fast), BitConverter.SingleToInt32Bits(x)));
            }
        }

        [Theory]
        [MemberData(nameof(OptimizerTests.AllOptimizers), MemberType = typeof(OptimizerTests))]
        public void Lookahead_ResumesFromTheMiddleOfACycle(OptimizerTypes type)
        {
            var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            optimizer.LearningRate = 0.05f;
            optimizer.LookaheadSteps = 5;
            var array = new ArrayOptimizer(type, 3) { LearningRate = 0.05f, LookaheadSteps = 5 };
            Quad weight = 0.5f;
            Quad[] values = { 0.5f, -0.2f, 0.1f };
            float[] gradients = { 0.3f, -1, 2, 0.5f, -0.7f, 0.2f, 1, -0.4f, 0.9f, 0.1f };

            // seven steps: two into the second cycle
            for (int step = 0; step < 7; step++)
            {
                weight = ((IOptimizer)optimizer).Calculate(gradients[step], weight);
                array.Update(values, new Quad[] { gradients[step], -gradients[step], gradients[step] / 2 });
            }

            OptimizerState state = ((IStatefulOptimizer)optimizer).SaveState();
            Assert.Equal(2, state.LookaheadPosition);
            Assert.Single(state.Slow);
            Assert.Equal(3, array.SaveState().Slow.Length);

            var copy = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            copy.LearningRate = 0.05f;
            copy.LookaheadSteps = 5;
            ((IStatefulOptimizer)copy).RestoreState(state);
            var arrayCopy = new ArrayOptimizer(type, 3) { LearningRate = 0.05f, LookaheadSteps = 5 };
            arrayCopy.RestoreState(array.SaveState());
            Quad other = weight;
            Quad[] copied = (Quad[])values.Clone();

            for (int step = 7; step < gradients.Length; step++)
            {
                weight = ((IOptimizer)optimizer).Calculate(gradients[step], weight);
                other = ((IOptimizer)copy).Calculate(gradients[step], other);
                Assert.Equal(BitConverter.SingleToInt32Bits(weight), BitConverter.SingleToInt32Bits(other));

                var step3 = new Quad[] { gradients[step], -gradients[step], gradients[step] / 2 };
                array.Update(values, step3);
                arrayCopy.Update(copied, step3);
                Assert.Equal(values.Select(x => BitConverter.SingleToInt32Bits(x)), copied.Select(x => BitConverter.SingleToInt32Bits(x)));
            }
        }

        [Fact]
        public void Lookahead_SettingsAreChecked()
        {
            var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
            Assert.Throws<ArgumentOutOfRangeException>(() => optimizer.LookaheadSteps = -1);
            Assert.Throws<ArgumentOutOfRangeException>(() => optimizer.LookaheadAlpha = 0);
            Assert.Throws<ArgumentOutOfRangeException>(() => optimizer.LookaheadAlpha = 1.5f);
            Assert.Throws<ArgumentOutOfRangeException>(() => optimizer.LookaheadAlpha = float.NaN);
            Assert.Equal(LearningRateOptimizer.DefaultLookaheadAlpha, optimizer.LookaheadAlpha);

            // the plain gradient descent a layer shares has no room for a slow value per synapse
            var shared = new Normal { Shared = true };
            Assert.Throws<NotSupportedException>(() => shared.LookaheadSteps = 5);

            // slow values need a position and the other way round
            var adam = (IStatefulOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(new OptimizerState { Step = 2, Values = new float[2], Slow = new float[1] }));
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(new OptimizerState { Step = 2, Values = new float[2], LookaheadPosition = 1 }));
            Assert.Throws<InvalidDataException>(() => new ArrayOptimizer(OptimizerTypes.Adam, 3)
                .RestoreState(new OptimizerState { Step = 2, Values = new float[6], LookaheadPosition = 1, Slow = new float[2] }));
        }

        [Fact]
        public void Lookahead_MinimizesAQuadraticAlongOtherSteps()
        {
            Quad Train(int steps)
            {
                var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
                optimizer.LearningRate = 0.05f;
                optimizer.LookaheadSteps = steps;
                Quad w = -2;
                for (int i = 0; i < 1500; i++) w = ((IOptimizer)optimizer).Calculate(2 * (w - 3), w);
                return w;
            }

            // both minimize (w - 3)²; the slow weights take other steps
            Assert.Equal(3f, (float)Train(0), 1);
            Assert.Equal(3f, (float)Train(5), 1);
            Assert.NotEqual((float)Train(0), (float)Train(5));
        }
    }
}
