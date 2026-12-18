using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Reinforcement;
using Xunit;

namespace ANN.Net.Tests.Reinforcement
{
    /// <summary>
    /// The gradients of the policy losses against central differences: with respect to the outputs of the networks
    /// and the log-probabilities, in the clipped regions too, and through a small network to its inputs
    /// </summary>
    public class PolicyGradientTests
    {
        private static Quad[] V(params double[] values) => values.Select(x => (Quad)x).ToArray();

        /// <summary>
        /// Compares the analytic gradient with central differences of the loss, value by value
        /// </summary>
        private static void AssertGradient(Func<double> loss, IReadOnlyList<Quad[]> values, IReadOnlyList<Quad[]> gradients, string name, double step = 1e-3)
        {
            for (int v = 0; v < values.Count; v++)
            {
                for (int k = 0; k < values[v].Length; k++)
                {
                    Quad original = values[v][k];
                    values[v][k] = (Quad)(original + step);
                    double plus = loss();
                    values[v][k] = (Quad)(original - step);
                    double minus = loss();
                    values[v][k] = original;

                    double numeric = (plus - minus) / (2 * step);
                    Assert.True(Math.Abs(numeric - gradients[v][k]) <= 3e-3 * Math.Max(1, Math.Abs(numeric)),
                                $"{name} vector {v} value {k}: numeric {numeric} vs analytic {(float)gradients[v][k]}");
                }
            }
        }

        private static IVectorNetwork Fixed(int outputs) => Networks.Matrix(2, 3, (ushort)outputs, seed: 1, rate: 0);

        [Theory]
        [InlineData(PolicyOutputs.Logits)]
        [InlineData(PolicyOutputs.Probabilities)]
        public void Categorical_LogProbabilityAndEntropyGradients(PolicyOutputs kind)
        {
            var policy = new CategoricalPolicy(Fixed(3), kind);
            Quad[] outputs = kind == PolicyOutputs.Logits ? V(0.3, -1.2, 0.8) : V(0.2, 0.5, 0.3);
            var gradient = new Quad[3];
            policy.AddGradient(outputs, 1, 0.7, -0.4, gradient, null);

            AssertGradient(() => (0.7 * policy.LogProbability(outputs, 1)) - (0.4 * policy.Entropy(outputs)), new[] { outputs }, new[] { gradient }, kind.ToString());
            Assert.Equal(1, policy.Probabilities(outputs).Sum(), 6);
        }

        [Fact]
        public void Gaussian_GradientsOfTheMeansAndTheLogStandardDeviations()
        {
            var policy = new GaussianPolicy(Fixed(2), -0.3f);
            policy.DistributionParameters[1] = (Quad)0.2;
            Quad[] means = V(0.4, -0.6);
            Quad[] action = V(0.1, 0.5);
            var outputGradient = new Quad[2];
            var parameterGradient = new double[2];
            policy.AddGradient(means, action, 1.3, 0.5, outputGradient, parameterGradient);

            double Loss() => (1.3 * policy.LogProbability(means, action)) + (0.5 * policy.Entropy(means));
            AssertGradient(Loss, new[] { means }, new[] { outputGradient }, "means");
            AssertGradient(Loss, new[] { policy.DistributionParameters }, new[] { parameterGradient.Select(x => (Quad)x).ToArray() }, "log std");

            // ln N(a; μ, σ) by hand for one dimension
            double sigma = Math.Exp(-0.3);
            double expected = (-0.5 * Math.Pow((0.1 - 0.4) / sigma, 2)) - Math.Log(sigma) - (0.5 * Math.Log(2 * Math.PI));
            sigma = Math.Exp(0.2);
            expected += (-0.5 * Math.Pow((0.5 + 0.6) / sigma, 2)) - Math.Log(sigma) - (0.5 * Math.Log(2 * Math.PI));
            Assert.Equal(expected, policy.LogProbability(means, action), 5);
        }

        [Fact]
        public void ClippedSurrogate_HasNoGradientWhereTheClippedTermCounts()
        {
            // A > 0: clipped above 1 + ε; A < 0: clipped below 1 - ε
            Assert.Equal(-1.2 * 2, PolicyObjectives.ClippedSurrogate(Math.Log(1.5), 0, 2, 0.2, 0.2, out double gradient, out bool clipped), 6);
            Assert.True(clipped);
            Assert.Equal(0, gradient);

            Assert.Equal(-0.5 * 2, PolicyObjectives.ClippedSurrogate(Math.Log(0.5), 0, 2, 0.2, 0.2, out gradient, out clipped), 6);
            Assert.False(clipped);
            Assert.Equal(-1, gradient, 6);

            Assert.Equal(0.8 * 2, PolicyObjectives.ClippedSurrogate(Math.Log(0.5), 0, -2, 0.2, 0.2, out gradient, out clipped), 6);
            Assert.True(clipped);
            Assert.Equal(0, gradient);

            Assert.Equal(1.5 * 2, PolicyObjectives.ClippedSurrogate(Math.Log(1.5), 0, -2, 0.2, 0.2, out gradient, out clipped), 6);
            Assert.False(clipped);
            Assert.Equal(3, gradient, 6);
        }

        [Fact]
        public void KullbackLeiblerK3_ByHand()
        {
            // π_θ = 0.5, π_ref = 0.25: 0.5 - ln 0.5 - 1, derivative 1 - 0.5
            Assert.Equal(0.5 - Math.Log(0.5) - 1, PolicyObjectives.KullbackLeiblerK3(Math.Log(0.5), Math.Log(0.25), out double gradient), 10);
            Assert.Equal(0.5, gradient, 10);
            Assert.Equal(0, PolicyObjectives.KullbackLeiblerK3(-1.3, -1.3, out gradient), 10);
            Assert.Equal(0, gradient, 10);
        }

        /// <summary>
        /// Samples in every region of the clipped surrogate: ratios 1.5 and 0.5 with positive and negative advantages,
        /// and one inside the range
        /// </summary>
        [Fact]
        public void Ppo_PolicyLossGradientMatchesFiniteDifferencesAndVanishesWhenClipped()
        {
            var policy = new CategoricalPolicy(Fixed(3), PolicyOutputs.Logits);
            var ppo = new ProximalPolicyOptimization<int>(policy, Networks.Matrix(2, 3, 1, seed: 2, rate: 0), new ProximalPolicyOptions { EntropyCoefficient = 0.05f });
            var noEntropy = new ProximalPolicyOptimization<int>(policy, Networks.Matrix(2, 3, 1, seed: 2, rate: 0));
            List<Quad[]> outputs = new[] { V(0.2, -0.4, 0.9), V(-1, 0.5, 0.1), V(0.3, 0.3, -0.2), V(1.1, -0.7, 0.4), V(0, 0.2, -0.3) }.ToList();
            int[] actions = { 0, 1, 2, 0, 1 };
            double[] ratios = { 1.5, 0.5, 0.5, 1.5, 1.05 };
            Quad[] advantages = V(1, 1, -1, -1, 0.5);
            Quad[] old = outputs.Select((x, i) => (Quad)(policy.LogProbability(x, actions[i]) - Math.Log(ratios[i]))).ToArray();

            var gradients = new Quad[5][];
            ppo.PolicyLoss(outputs, actions, old, advantages, gradients);
            AssertGradient(() => ppo.PolicyLoss(outputs, actions, old, advantages), outputs, gradients, "ppo");

            var plain = new Quad[5][];
            noEntropy.PolicyLoss(outputs, actions, old, advantages, plain);
            AssertGradient(() => noEntropy.PolicyLoss(outputs, actions, old, advantages), outputs, plain, "ppo without entropy");
            foreach (int clipped in new[] { 0, 2 }) Assert.All(plain[clipped], x => Assert.Equal(0, x, 7));
            foreach (int open in new[] { 1, 3, 4 }) Assert.Contains(plain[open], x => Math.Abs(x) > 1e-3);
        }

        [Fact]
        public void Ppo_ContinuousPolicyLossGradient()
        {
            var policy = new GaussianPolicy(Fixed(2), -0.5f);
            var ppo = new ProximalPolicyOptimization<Quad[]>(policy, Networks.Matrix(2, 3, 1, seed: 2, rate: 0), new ProximalPolicyOptions { EntropyCoefficient = 0.1f });
            List<Quad[]> outputs = new[] { V(0.2, -0.4), V(-1, 0.5), V(0.3, 0.3) }.ToList();
            Quad[][] actions = { V(0.3, -0.2), V(-0.8, 0.1), V(0.1, 0.9) };
            Quad[] advantages = V(1, -0.5, 0.8);
            Quad[] old = outputs.Select((x, i) => (Quad)(policy.LogProbability(x, actions[i]) + ((i - 1) * 0.1))).ToArray();

            var gradients = new Quad[3][];
            ppo.PolicyLoss(outputs, actions, old, advantages, gradients);
            AssertGradient(() => ppo.PolicyLoss(outputs, actions, old, advantages), outputs, gradients, "gaussian ppo");
        }

        [Fact]
        public void Ppo_ValueLossGradientWithClipping()
        {
            var ppo = new ProximalPolicyOptimization<int>(new CategoricalPolicy(Fixed(2)), Networks.Matrix(2, 3, 1, seed: 2, rate: 0),
                                                          new ProximalPolicyOptions { ValueClipRange = 0.2f, ValueCoefficient = 0.7f });
            // inside the clip range, outside it with the clipped loss larger (no gradient), outside with the plain loss larger
            List<Quad[]> values = new[] { V(1.1), V(1.5), V(0.5) }.ToList();
            Quad[] oldValues = V(1, 1, 1);
            Quad[] returns = V(2, 3, 2);

            var gradients = new Quad[3][];
            ppo.ValueLoss(values, oldValues, returns, gradients);
            AssertGradient(() => ppo.ValueLoss(values, oldValues, returns), values, gradients, "value");
            Assert.Equal(0, gradients[1][0], 7);
            Assert.Equal(0.7 * 2 * -1.5 / 3, gradients[2][0], 5);
            Assert.Equal(0.7 * ((0.9 * 0.9) + (1.8 * 1.8) + (1.5 * 1.5)) / 3, ppo.ValueLoss(values, oldValues, returns), 5);
        }

        [Fact]
        public void A2c_PolicyLossGradient()
        {
            var policy = new CategoricalPolicy(Fixed(3));
            var a2c = new ActorCritic<int>(policy, Networks.Matrix(2, 3, 1, seed: 2, rate: 0), new ActorCriticOptions { EntropyCoefficient = 0.1f });
            List<Quad[]> outputs = new[] { V(0.2, 0.5, 0.3), V(0.6, 0.1, 0.3) }.ToList();
            int[] actions = { 2, 0 };
            Quad[] advantages = V(1.5, -0.5);

            var gradients = new Quad[2][];
            Quad loss = a2c.PolicyLoss(outputs, actions, advantages, gradients);
            AssertGradient(() => a2c.PolicyLoss(outputs, actions, advantages), outputs, gradients, "a2c");

            double entropy = -outputs.Sum(x => x.Sum(p => p * Math.Log(p))) / 2;
            Assert.Equal(((-(1.5 * Math.Log(0.3)) + (0.5 * Math.Log(0.6))) / 2) - (0.1 * entropy), loss, 5);
        }

        /// <summary>
        /// The PPO loss of a small network with frozen weights as a function of its input: the gradient that the
        /// network passes back from the policy's output gradient matches finite differences
        /// </summary>
        [Fact]
        public void Ppo_GradientThroughATinyNetwork()
        {
            IVectorNetwork network = Networks.Matrix(2, 4, 3, seed: 5, rate: 0, optimizer: OptimizerTypes.Normal);
            var policy = new CategoricalPolicy(network, PolicyOutputs.Logits);
            var ppo = new ProximalPolicyOptimization<int>(policy, Networks.Matrix(2, 3, 1, seed: 2, rate: 0), new ProximalPolicyOptions { EntropyCoefficient = 0.02f });
            Quad[] input = V(0.4, -0.7);
            Quad old = (Quad)(policy.LogProbability(network.Propagate(input), 1) - 0.1);

            double Loss() => ppo.PolicyLoss(new[] { (Quad[])network.Propagate(input).Clone() }, new[] { 1 }, new[] { old }, V(0.8));

            var outputGradients = new Quad[1][];
            ppo.PolicyLoss(new[] { (Quad[])network.Propagate(input).Clone() }, new[] { 1 }, new[] { old }, V(0.8), outputGradients);
            Quad[] inputGradient = network.BackpropagateGradient(outputGradients[0]);
            AssertGradient(Loss, new[] { input }, new[] { inputGradient }, "through the network");
        }

        [Theory]
        [InlineData(0f)]
        [InlineData(1f)]
        public void DeepQLearning_LossGradient(float huber)
        {
            var dqn = new DeepQLearning(Fixed(3), options: new DeepQLearningOptions { HuberDelta = huber });
            List<Quad[]> values = new[] { V(0.2, 1.5, -0.3), V(-1, 0.5, 2.5), V(0.1, 0.1, 0.4) }.ToList();
            int[] actions = { 1, 2, 0 };
            Quad[] targets = V(1.2, 0.1, 0.5);
            Quad[] weights = V(1, 0.5, 0.25);

            var gradients = new Quad[3][];
            dqn.Loss(values, actions, targets, weights, gradients);
            AssertGradient(() => dqn.Loss(values, actions, targets, weights), values, gradients, "dqn");

            double expected = huber == 0
                ? ((0.3 * 0.3) + (0.5 * 2.4 * 2.4) + (0.25 * 0.4 * 0.4)) / 3
                : ((0.5 * 0.3 * 0.3) + (0.5 * (2.4 - 0.5)) + (0.25 * 0.5 * 0.4 * 0.4)) / 3;
            Assert.Equal(expected, dqn.Loss(values, actions, targets, weights), 5);
        }
    }
}
