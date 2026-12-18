using System;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Policy over continuous actions: a normal distribution per action dimension whose mean is the network output and
    /// whose standard deviation is exp of a learned log standard deviation that does not depend on the state. Actions
    /// are not squashed or clipped; an environment with bounded actions clips them itself
    /// </summary>
    public sealed class GaussianPolicy : VectorPolicy<Quad[]>
    {
        private static readonly double HalfLogTwoPi = 0.5 * Math.Log(2 * Math.PI);

        private readonly Quad[] logStandardDeviations;

        /// <param name="initialLogStandardDeviation">Starting ln σ of every action dimension</param>
        /// <param name="logStandardDeviationLearningRate">Step size of plain gradient descent on the log standard
        /// deviations; 0 keeps them fixed</param>
        public GaussianPolicy(IVectorNetwork network, float initialLogStandardDeviation = 0, float logStandardDeviationLearningRate = 0.01f)
            : base(network)
        {
            if (!float.IsFinite(initialLogStandardDeviation)) throw new ArgumentOutOfRangeException(nameof(initialLogStandardDeviation), "Must be finite");
            if (!(logStandardDeviationLearningRate >= 0) || float.IsInfinity(logStandardDeviationLearningRate))
                throw new ArgumentOutOfRangeException(nameof(logStandardDeviationLearningRate), "Must be finite and not negative");

            logStandardDeviations = Enumerable.Repeat((Quad)initialLogStandardDeviation, network.OutputSize).ToArray();
            LogStandardDeviationLearningRate = logStandardDeviationLearningRate;
        }

        /// <summary>
        /// ln σ of every action dimension
        /// </summary>
        public override Quad[] DistributionParameters => logStandardDeviations;

        public float LogStandardDeviationLearningRate { get; set; }

        /// <summary>
        /// Smallest and largest ln σ the training leaves
        /// </summary>
        public float MinLogStandardDeviation { get; set; } = -20;

        public float MaxLogStandardDeviation { get; set; } = 2;

        public override Quad[] Sample(Quad[] outputs, Random random)
        {
            Check(outputs);
            ArgumentNullException.ThrowIfNull(random);
            var action = new Quad[outputs.Length];
            for (int i = 0; i < action.Length; i++)
            {
                // Box-Muller
                double u = 1 - random.NextDouble();
                double v = random.NextDouble();
                double normal = Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v);
                action[i] = (Quad)(outputs[i] + (Math.Exp(logStandardDeviations[i]) * normal));
            }

            return action;
        }

        public override Quad[] Mode(Quad[] outputs)
        {
            Check(outputs);
            return (Quad[])outputs.Clone();
        }

        public override double LogProbability(Quad[] outputs, Quad[] action)
        {
            Check(outputs);
            CheckAction(action);
            double sum = 0;
            for (int i = 0; i < outputs.Length; i++)
            {
                double deviation = Math.Exp(logStandardDeviations[i]);
                double z = (action[i] - outputs[i]) / deviation;
                sum += (-0.5 * z * z) - logStandardDeviations[i] - HalfLogTwoPi;
            }

            return sum;
        }

        public override double Entropy(Quad[] outputs)
        {
            Check(outputs);
            double sum = 0;
            for (int i = 0; i < outputs.Length; i++) sum += logStandardDeviations[i] + 0.5 + HalfLogTwoPi;
            return sum;
        }

        public override void AddGradient(Quad[] outputs, Quad[] action, double logProbabilityWeight, double entropyWeight, Quad[] outputGradients,
                                         double[] parameterGradients)
        {
            Check(outputs);
            CheckAction(action);
            ArgumentNullException.ThrowIfNull(outputGradients);
            if (outputGradients.Length != outputs.Length) throw new ArgumentException("Every output needs a gradient", nameof(outputGradients));
            if (parameterGradients != null && parameterGradients.Length != outputs.Length)
                throw new ArgumentException("Every log standard deviation needs a gradient", nameof(parameterGradients));

            for (int i = 0; i < outputs.Length; i++)
            {
                double variance = Math.Exp(2 * logStandardDeviations[i]);
                double difference = action[i] - outputs[i];

                // ∂ ln π / ∂ μ = (a - μ) / σ², ∂ ln π / ∂ ln σ = (a - μ)² / σ² - 1 and ∂ H / ∂ ln σ = 1
                outputGradients[i] += (Quad)(logProbabilityWeight * difference / variance);
                if (parameterGradients != null)
                    parameterGradients[i] += (logProbabilityWeight * ((difference * difference / variance) - 1)) + entropyWeight;
            }
        }

        public override void Step(double[] parameterGradients)
        {
            if (parameterGradients == null || LogStandardDeviationLearningRate == 0) return;
            if (parameterGradients.Length != logStandardDeviations.Length) throw new ArgumentException("Every log standard deviation needs a gradient", nameof(parameterGradients));

            for (int i = 0; i < logStandardDeviations.Length; i++)
            {
                double value = logStandardDeviations[i] - (LogStandardDeviationLearningRate * parameterGradients[i]);
                logStandardDeviations[i] = (Quad)Math.Clamp(value, MinLogStandardDeviation, MaxLogStandardDeviation);
            }
        }

        private void Check(Quad[] outputs)
        {
            ArgumentNullException.ThrowIfNull(outputs);
            if (outputs.Length != logStandardDeviations.Length)
                throw new ArgumentException($"Expected {logStandardDeviations.Length} means but found {outputs.Length}", nameof(outputs));
        }

        private void CheckAction(Quad[] action)
        {
            ArgumentNullException.ThrowIfNull(action);
            if (action.Length != logStandardDeviations.Length)
                throw new ArgumentException($"Expected an action of size {logStandardDeviations.Length} but found {action.Length}", nameof(action));
        }
    }
}
