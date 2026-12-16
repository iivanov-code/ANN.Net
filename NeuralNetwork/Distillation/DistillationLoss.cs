using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Distillation
{
    /// <summary>
    /// The loss of knowledge distillation (Hinton et al. 2015) for one output vector and its gradient with respect to
    /// the logits of the student
    /// </summary>
    internal static class DistillationLoss
    {
        /// <summary>
        /// Smallest teacher probability whose logarithm is taken
        /// </summary>
        public const double ProbabilityFloor = 1e-12;

        /// <summary>
        /// How far the probabilities of a teacher may add up from 1
        /// </summary>
        private const double SumTolerance = 1e-3;

        /// <summary>
        /// The tempered distribution of the teacher, softmax(z_t / T): from its logits, or from its probabilities p with
        /// z_t = ln max(p, 1e-12), which only differs from the true logits by a constant
        /// </summary>
        public static double[] SoftTargets(Quad[] teacher, double temperature, TeacherOutputType kind)
        {
            var logits = new double[teacher.Length];
            double sum = 0;
            for (int i = 0; i < teacher.Length; i++)
            {
                double value = teacher[i];
                if (!double.IsFinite(value)) throw new ArgumentException($"The teacher gave {value} for output {i}", nameof(teacher));
                if (kind == TeacherOutputType.Logits)
                {
                    logits[i] = value;
                    continue;
                }

                if (value < 0)
                    throw new ArgumentException($"The teacher gave the negative probability {value} for output {i}; set TeacherOutputs to Logits for a teacher that gives logits",
                                                nameof(teacher));
                sum += value;
                logits[i] = Math.Log(Math.Max(value, ProbabilityFloor));
            }

            if (kind == TeacherOutputType.Probabilities && Math.Abs(sum - 1) > SumTolerance)
                throw new ArgumentException($"The probabilities of the teacher add up to {sum}, not 1; set TeacherOutputs to Logits for a teacher that gives logits", nameof(teacher));

            return SoftMax(logits, temperature);
        }

        /// <summary>
        /// The teacher's outputs as the targets of a student without a soft-max
        /// </summary>
        public static double[] Values(Quad[] teacher)
        {
            var values = new double[teacher.Length];
            for (int i = 0; i < teacher.Length; i++)
            {
                values[i] = teacher[i];
                if (!double.IsFinite(values[i])) throw new ArgumentException($"The teacher gave {values[i]} for output {i}", nameof(teacher));
            }

            return values;
        }

        /// <summary>
        /// softmax(z / T)
        /// </summary>
        public static double[] SoftMax(ReadOnlySpan<double> logits, double temperature)
        {
            double max = double.NegativeInfinity;
            foreach (double z in logits) max = Math.Max(max, z);

            var result = new double[logits.Length];
            double sum = 0;
            for (int i = 0; i < result.Length; i++)
            {
                result[i] = Math.Exp((logits[i] - max) / temperature);
                sum += result[i];
            }

            for (int i = 0; i < result.Length; i++) result[i] /= sum;
            return result;
        }

        /// <summary>
        /// α · T² · KL(p_t ‖ softmax(z / T)) + (1 − α) · CE(y, softmax(z)) of the student logits z, the tempered teacher
        /// distribution p_t (<see cref="SoftTargets"/>) and the label y; without a label α is 1. Writes the gradient
        /// with respect to z, α · T · (softmax(z / T) − p_t) + (1 − α) · (softmax(z) · Σy − y), to
        /// <paramref name="gradient"/>, and returns the student's distribution softmax(z) in
        /// <paramref name="probabilities"/>, computed as the networks compute their soft-max
        /// </summary>
        public static double Classification(Quad[] logits, double[] softTargets, Quad[] label, double temperature, double alpha, Quad[] gradient, out Quad[] probabilities)
        {
            double weight = label == null ? 1 : alpha;
            probabilities = (Quad[])logits.Clone();
            Transformers.TransformerUtils.SoftMax(probabilities);

            double max = double.NegativeInfinity;
            foreach (Quad z in logits) max = Math.Max(max, z);

            double tempered = 0, plain = 0;
            foreach (Quad z in logits)
            {
                tempered += Math.Exp((z - max) / temperature);
                plain += Math.Exp(z - max);
            }

            double logTempered = Math.Log(tempered), logPlain = Math.Log(plain);
            double divergence = 0, crossEntropy = 0, labelSum = 0;
            var gradients = new double[logits.Length];
            for (int i = 0; i < logits.Length; i++)
            {
                // log softmax(z / T)ᵢ, and the teacher's term of KL(p_t ‖ p_s); 0 · ln 0 is 0
                double logStudent = ((logits[i] - max) / temperature) - logTempered;
                double teacher = softTargets[i];
                if (teacher > 0) divergence += teacher * (Math.Log(teacher) - logStudent);
                gradients[i] = weight * temperature * (Math.Exp(logStudent) - teacher);

                if (label == null) continue;
                labelSum += label[i];
                crossEntropy -= label[i] * (logits[i] - max - logPlain);
            }

            if (label != null)
            {
                for (int i = 0; i < logits.Length; i++) gradients[i] += (1 - weight) * (((double)probabilities[i] * labelSum) - label[i]);
            }

            for (int i = 0; i < logits.Length; i++) gradient[i] = (Quad)gradients[i];
            return (weight * temperature * temperature * divergence) + ((1 - weight) * crossEntropy);
        }

        /// <summary>
        /// α · ½‖o − t‖² + (1 − α) · ½‖o − y‖² of the student outputs o, the teacher outputs t and the label y; without
        /// a label α is 1. Writes the gradient α · (o − t) + (1 − α) · (o − y) to <paramref name="gradient"/>
        /// </summary>
        public static double Regression(Quad[] outputs, double[] teacher, Quad[] label, double alpha, Quad[] gradient)
        {
            double weight = label == null ? 1 : alpha, loss = 0;
            for (int i = 0; i < outputs.Length; i++)
            {
                double imitation = outputs[i] - teacher[i];
                double value = weight * imitation;
                loss += weight * 0.5 * imitation * imitation;
                if (label != null)
                {
                    double error = outputs[i] - (double)label[i];
                    value += (1 - weight) * error;
                    loss += (1 - weight) * 0.5 * error * error;
                }

                gradient[i] = (Quad)value;
            }

            return loss;
        }
    }
}
