using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Distillation;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The loss of knowledge distillation and its gradient with respect to the student's logits, against finite
    /// differences and a direct computation of the formula
    /// </summary>
    public class DistillationLossTests
    {
        private static Quad[] Random(Random random, int count, double scale) => Enumerable.Range(0, count).Select(_ => (Quad)(((random.NextDouble() * 2) - 1) * scale)).ToArray();

        private static double[] SoftMax(double[] z, double temperature)
        {
            double[] e = z.Select(x => Math.Exp(x / temperature)).ToArray();
            double sum = e.Sum();
            return e.Select(x => x / sum).ToArray();
        }

        private static double[] Doubles(Quad[] values) => values.Select(x => (double)(float)x).ToArray();

        /// <summary>
        /// α T² KL(p_t^T ‖ p_s^T) + (1 − α) CE(y, p_s), written out without any of the code under test
        /// </summary>
        private static double Reference(Quad[] studentLogits, Quad[] teacherLogits, Quad[] label, double temperature, double alpha)
        {
            double[] teacher = SoftMax(Doubles(teacherLogits), temperature);
            double[] student = SoftMax(Doubles(studentLogits), temperature);
            double kl = teacher.Select((p, i) => p * Math.Log(p / student[i])).Sum();
            if (label == null) return temperature * temperature * kl;

            double[] plain = SoftMax(Doubles(studentLogits), 1);
            double ce = -label.Select((y, i) => (float)y * Math.Log(plain[i])).Sum();
            return (alpha * temperature * temperature * kl) + ((1 - alpha) * ce);
        }

        private static double Loss(Quad[] logits, double[] soft, Quad[] label, double temperature, double alpha) =>
            DistillationLoss.Classification(logits, soft, label, temperature, alpha, new Quad[logits.Length], out _);

        public static TheoryData<float, float, int> Cases()
        {
            var data = new TheoryData<float, float, int>();
            foreach (float temperature in new[] { 1f, 2f, 4.5f })
            {
                foreach (float alpha in new[] { 0f, 0.3f, 0.9f, 1f })
                {
                    // label 0: one-hot, 1: soft label, 2: none
                    for (int label = 0; label < 3; label++) data.Add(temperature, alpha, label);
                }
            }

            return data;
        }

        private static Quad[] Label(int kind, Random random, int count)
        {
            if (kind == 2) return null;
            if (kind == 0)
            {
                var hot = new Quad[count];
                hot[random.Next(count)] = 1;
                return hot;
            }

            double[] weights = Enumerable.Range(0, count).Select(_ => random.NextDouble()).ToArray();
            return weights.Select(x => (Quad)(x / weights.Sum())).ToArray();
        }

        [Theory]
        [MemberData(nameof(Cases))]
        public void Classification_GradientMatchesFiniteDifferencesFromLogitsAndFromProbabilities(float temperature, float alpha, int labelKind)
        {
            var random = new Random(7 + (int)(temperature * 10) + (int)(alpha * 100) + labelKind);
            const int classes = 5;
            Quad[] teacherLogits = Random(random, classes, 3);
            Quad[] teacherProbabilities = SoftMax(Doubles(teacherLogits), 1).Select(x => (Quad)x).ToArray();
            Quad[] studentLogits = Random(random, classes, 2);
            Quad[] label = Label(labelKind, random, classes);

            double[] fromLogits = DistillationLoss.SoftTargets(teacherLogits, temperature, TeacherOutputType.Logits);
            double[] fromProbabilities = DistillationLoss.SoftTargets(teacherProbabilities, temperature, TeacherOutputType.Probabilities);
            for (int i = 0; i < classes; i++) Assert.Equal(fromLogits[i], fromProbabilities[i], 6);
            Assert.Equal(1, fromLogits.Sum(), 12);

            foreach (double[] soft in new[] { fromLogits, fromProbabilities })
            {
                var gradient = new Quad[classes];
                double loss = DistillationLoss.Classification(studentLogits, soft, label, temperature, alpha, gradient, out Quad[] probabilities);
                Assert.Equal(Reference(studentLogits, teacherLogits, label, temperature, alpha), loss, 5);
                Assert.Equal(SoftMax(Doubles(studentLogits), 1), Doubles(probabilities), new Tolerance(1e-6));

                for (int i = 0; i < classes; i++)
                {
                    Quad[] up = (Quad[])studentLogits.Clone(), down = (Quad[])studentLogits.Clone();
                    up[i] += 1e-2f;
                    down[i] -= 1e-2f;
                    double numeric = (Loss(up, soft, label, temperature, alpha) - Loss(down, soft, label, temperature, alpha)) / ((float)up[i] - (float)down[i]);
                    Assert.True(Math.Abs(numeric - (float)gradient[i]) < 1e-3 + (1e-3 * Math.Abs(numeric)),
                                $"T {temperature} α {alpha} output {i}: analytic {(float)gradient[i]}, numeric {numeric}");
                }
            }
        }

        [Fact]
        public void Classification_GradientIsTheFormula()
        {
            var random = new Random(3);
            Quad[] student = Random(random, 4, 2), teacher = Random(random, 4, 2);
            Quad[] label = { 0, 0, 1, 0 };
            const double temperature = 3, alpha = 0.7;
            double[] soft = DistillationLoss.SoftTargets(teacher, temperature, TeacherOutputType.Logits);
            var gradient = new Quad[4];
            DistillationLoss.Classification(student, soft, label, temperature, alpha, gradient, out _);

            double[] tempered = SoftMax(Doubles(student), temperature), plain = SoftMax(Doubles(student), 1), target = SoftMax(Doubles(teacher), temperature);
            for (int i = 0; i < 4; i++)
            {
                double expected = (alpha * temperature * (tempered[i] - target[i])) + ((1 - alpha) * (plain[i] - (float)label[i]));
                Assert.Equal(expected, (float)gradient[i], 6);
            }
        }

        [Fact]
        public void Classification_WithoutAlphaIsTheCrossEntropyAndOutputMinusLabel()
        {
            Quad[] student = { 0.3f, -1.2f, 2.0f };
            Quad[] label = { 0, 1, 0 };
            var gradient = new Quad[3];
            double[] soft = DistillationLoss.SoftTargets(new Quad[] { 0.2f, 0.5f, 0.3f }, 4, TeacherOutputType.Probabilities);
            double loss = DistillationLoss.Classification(student, soft, label, 4, 0, gradient, out Quad[] probabilities);

            Assert.Equal(-Math.Log((float)probabilities[1]), loss, 5);
            for (int i = 0; i < 3; i++) Assert.Equal(BitConverter.SingleToInt32Bits(probabilities[i] - label[i]), BitConverter.SingleToInt32Bits(gradient[i]));
        }

        [Fact]
        public void Classification_StudentEqualToTeacherHasNoDistillationLossOrGradient()
        {
            Quad[] logits = { 1.5f, -0.5f, 0.25f, 3 };
            double[] soft = DistillationLoss.SoftTargets(logits, 2.5, TeacherOutputType.Logits);
            var gradient = new Quad[4];

            double loss = DistillationLoss.Classification(logits, soft, null, 2.5, 0.4, gradient, out _);

            Assert.Equal(0, loss, 9);
            Assert.All(gradient, x => Assert.Equal(0, (float)x, 6));
        }

        [Fact]
        public void SoftTargets_TemperProbabilitiesAsTheirLogarithms()
        {
            Quad[] probabilities = { 0.7f, 0.2f, 0.1f, 0 };
            double[] soft = DistillationLoss.SoftTargets(probabilities, 2, TeacherOutputType.Probabilities);

            // p^(1/T) normalized, with the zero probability clamped at 1e-12
            double[] powered = probabilities.Select(x => Math.Sqrt(Math.Max((float)x, 1e-12))).ToArray();
            for (int i = 0; i < 4; i++) Assert.Equal(powered[i] / powered.Sum(), soft[i], 9);
            Assert.True(soft[3] > 0);
            Assert.True(soft[0] < 0.7 && soft[2] > 0.1, "a temperature above 1 softens the distribution");

            double[] plain = DistillationLoss.SoftTargets(probabilities, 1, TeacherOutputType.Probabilities);
            for (int i = 0; i < 3; i++) Assert.Equal((float)probabilities[i], plain[i], 6);
        }

        [Fact]
        public void SoftTargets_RefuseWhatAreNotProbabilities()
        {
            Assert.Contains("Logits", Assert.Throws<ArgumentException>(() => DistillationLoss.SoftTargets(new Quad[] { 2, -1, 0.5f }, 2, TeacherOutputType.Probabilities)).Message);
            Assert.Contains("add up", Assert.Throws<ArgumentException>(() => DistillationLoss.SoftTargets(new Quad[] { 0.9f, 0.9f }, 2, TeacherOutputType.Probabilities)).Message);
            Assert.Throws<ArgumentException>(() => DistillationLoss.SoftTargets(new Quad[] { float.NaN, 1 }, 2, TeacherOutputType.Logits));
            Assert.Throws<ArgumentException>(() => DistillationLoss.SoftTargets(new Quad[] { float.PositiveInfinity, 0 }, 2, TeacherOutputType.Logits));
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(0.4f)]
        [InlineData(1f)]
        public void Regression_GradientMatchesFiniteDifferences(float alpha)
        {
            var random = new Random(11);
            Quad[] outputs = Random(random, 3, 2), label = Random(random, 3, 2);
            double[] teacher = Doubles(Random(random, 3, 2));
            var gradient = new Quad[3];
            double loss = DistillationLoss.Regression(outputs, teacher, label, alpha, gradient);

            double expected = 0;
            for (int i = 0; i < 3; i++)
            {
                expected += (alpha * 0.5 * Math.Pow((float)outputs[i] - teacher[i], 2)) + ((1 - alpha) * 0.5 * Math.Pow((float)outputs[i] - (float)label[i], 2));
                Quad[] up = (Quad[])outputs.Clone(), down = (Quad[])outputs.Clone();
                up[i] += 1e-2f;
                down[i] -= 1e-2f;
                double numeric = (DistillationLoss.Regression(up, teacher, label, alpha, new Quad[3]) - DistillationLoss.Regression(down, teacher, label, alpha, new Quad[3]))
                                 / ((float)up[i] - (float)down[i]);
                Assert.Equal(numeric, (float)gradient[i], 3);
            }

            Assert.Equal(expected, loss, 6);

            // without a label only the teacher counts
            DistillationLoss.Regression(outputs, teacher, null, alpha, gradient);
            for (int i = 0; i < 3; i++) Assert.Equal((float)outputs[i] - teacher[i], (float)gradient[i], 6);
        }

        private sealed class Tolerance : System.Collections.Generic.IEqualityComparer<double>
        {
            private readonly double tolerance;

            public Tolerance(double tolerance) => this.tolerance = tolerance;

            public bool Equals(double x, double y) => Math.Abs(x - y) <= tolerance;

            public int GetHashCode(double obj) => 0;
        }
    }
}
