using System;
using System.Collections.Generic;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Running sums of a policy update, turned into <see cref="PolicyUpdateStatistics"/> at the end
    /// </summary>
    internal sealed class PolicyUpdateTotals
    {
        public double PolicyLoss { get; set; }

        public double ValueLoss { get; set; }

        public double Entropy { get; set; }

        public double Kullback { get; set; }

        public long Clipped { get; set; }

        public long PolicySamples { get; set; }

        public long ValueSamples { get; set; }

        public PolicyUpdateStatistics ToStatistics(int epochs, int minibatches, bool stoppedEarly) => new PolicyUpdateStatistics
        {
            PolicyLoss = (Quad)(PolicySamples == 0 ? 0 : PolicyLoss / PolicySamples),
            ValueLoss = (Quad)(ValueSamples == 0 ? 0 : ValueLoss / ValueSamples),
            Entropy = (Quad)(PolicySamples == 0 ? 0 : Entropy / PolicySamples),
            ApproximateKullbackLeibler = (Quad)(PolicySamples == 0 ? 0 : Kullback / PolicySamples),
            ClipFraction = (Quad)(PolicySamples == 0 ? 0 : (double)Clipped / PolicySamples),
            Epochs = epochs,
            Minibatches = minibatches,
            StoppedEarly = stoppedEarly
        };
    }

    /// <summary>
    /// The batch losses of the actor and the critic, shared by actor-critic and PPO
    /// </summary>
    internal static class PolicyLosses
    {
        /// <summary>
        /// mean over the samples of the policy term minus <paramref name="entropyCoefficient"/> times the mean entropy.
        /// The policy term is -A ln π without old log-probabilities (actor-critic) and the clipped surrogate with them
        /// (PPO). Fills the gradients with respect to the outputs and the distribution parameters
        /// </summary>
        public static double Actor<TAction>(VectorPolicy<TAction> policy, IReadOnlyList<Quad[]> outputs, IReadOnlyList<TAction> actions,
                                            IReadOnlyList<Quad> oldLogProbabilities, IReadOnlyList<Quad> advantages, double clipRange, double entropyCoefficient,
                                            Quad[][] outputGradients, double[] parameterGradients, PolicyUpdateTotals totals)
        {
            ArgumentNullException.ThrowIfNull(policy);
            ArgumentNullException.ThrowIfNull(outputs);
            ArgumentNullException.ThrowIfNull(actions);
            ArgumentNullException.ThrowIfNull(advantages);
            int n = outputs.Count;
            if (actions.Count != n || advantages.Count != n || (oldLogProbabilities != null && oldLogProbabilities.Count != n))
                throw new ArgumentException("Every sample needs an action, an advantage and an old log-probability", nameof(actions));
            if (n == 0) return 0;

            double total = 0;
            for (int i = 0; i < n; i++)
            {
                double logProbability = policy.LogProbability(outputs[i], actions[i]);
                double term;
                double gradient;
                if (oldLogProbabilities == null)
                {
                    term = -advantages[i] * logProbability;
                    gradient = -advantages[i];
                }
                else
                {
                    term = PolicyObjectives.ClippedSurrogate(logProbability, oldLogProbabilities[i], advantages[i], clipRange, clipRange, out gradient, out bool clipped);
                    double kullback = PolicyObjectives.KullbackLeiblerK3(oldLogProbabilities[i], logProbability, out _);
                    if (totals != null)
                    {
                        totals.Kullback += kullback;
                        if (clipped) totals.Clipped++;
                    }
                }

                double entropy = entropyCoefficient == 0 && totals == null ? 0 : policy.Entropy(outputs[i]);
                total += term - (entropyCoefficient * entropy);
                if (totals != null)
                {
                    totals.PolicyLoss += term;
                    totals.Entropy += entropy;
                    totals.PolicySamples++;
                }

                if (outputGradients != null)
                {
                    outputGradients[i] ??= new Quad[outputs[i].Length];
                    policy.AddGradient(outputs[i], actions[i], gradient / n, -entropyCoefficient / n, outputGradients[i], parameterGradients);
                }
            }

            return total / n;
        }

        /// <summary>
        /// <paramref name="coefficient"/> times the mean value loss (see <see cref="PolicyObjectives.ValueLoss"/>) of a
        /// critic with one output
        /// </summary>
        public static double Critic(IReadOnlyList<Quad[]> outputs, IReadOnlyList<Quad> oldValues, IReadOnlyList<Quad> returns, double clipRange, double coefficient,
                                    Quad[][] gradients, PolicyUpdateTotals totals)
        {
            ArgumentNullException.ThrowIfNull(outputs);
            ArgumentNullException.ThrowIfNull(oldValues);
            ArgumentNullException.ThrowIfNull(returns);
            int n = outputs.Count;
            if (oldValues.Count != n || returns.Count != n) throw new ArgumentException("Every sample needs an old value and a return", nameof(returns));
            if (n == 0) return 0;

            double total = 0;
            for (int i = 0; i < n; i++)
            {
                if (outputs[i].Length != 1) throw new ArgumentException("The critic must have one output", nameof(outputs));
                double loss = PolicyObjectives.ValueLoss(outputs[i][0], oldValues[i], returns[i], clipRange, out double gradient);
                total += loss;
                if (totals != null)
                {
                    totals.ValueLoss += loss;
                    totals.ValueSamples++;
                }

                if (gradients != null) gradients[i] = new[] { (Quad)(coefficient * gradient / n) };
            }

            return coefficient * total / n;
        }
    }
}
