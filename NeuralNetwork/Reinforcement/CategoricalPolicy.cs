using System;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// What the outputs of the network of a <see cref="CategoricalPolicy"/> are
    /// </summary>
    public enum PolicyOutputs
    {
        /// <summary>
        /// The probability of every action: a network that applies soft-max to its outputs
        /// </summary>
        Probabilities,

        /// <summary>
        /// Unnormalized log-probabilities of every action (a network with linear outputs); the policy applies soft-max
        /// itself
        /// </summary>
        Logits
    }

    /// <summary>
    /// Policy over a fixed set of actions, one network output per action; actions are the indices of the outputs
    /// </summary>
    public sealed class CategoricalPolicy : VectorPolicy<int>
    {
        private const double MinimumProbability = 1e-8;

        /// <param name="outputs">Whether the network gives probabilities (a soft-max network) or logits</param>
        public CategoricalPolicy(IVectorNetwork network, PolicyOutputs outputs = PolicyOutputs.Probabilities)
            : base(network)
        {
            if (!Enum.IsDefined(outputs)) throw new ArgumentOutOfRangeException(nameof(outputs), outputs, "Invalid value");
            Outputs = outputs;
        }

        public PolicyOutputs Outputs { get; }

        /// <summary>
        /// Probability of every action, given the outputs of the network
        /// </summary>
        public double[] Probabilities(Quad[] outputs)
        {
            ArgumentNullException.ThrowIfNull(outputs);
            if (outputs.Length == 0) throw new ArgumentException("There must be at least one action", nameof(outputs));

            var probabilities = new double[outputs.Length];
            if (Outputs == PolicyOutputs.Probabilities)
            {
                for (int i = 0; i < outputs.Length; i++) probabilities[i] = outputs[i];
                return probabilities;
            }

            double max = double.NegativeInfinity;
            foreach (Quad output in outputs) max = Math.Max(max, output);
            double sum = 0;
            for (int i = 0; i < outputs.Length; i++)
            {
                probabilities[i] = Math.Exp(outputs[i] - max);
                sum += probabilities[i];
            }

            for (int i = 0; i < outputs.Length; i++) probabilities[i] /= sum;
            return probabilities;
        }

        public override int Sample(Quad[] outputs, Random random)
        {
            ArgumentNullException.ThrowIfNull(random);
            double[] probabilities = Probabilities(outputs);
            double total = 0;
            foreach (double probability in probabilities) total += Math.Max(probability, 0);

            double point = random.NextDouble() * total;
            for (int i = 0; i < probabilities.Length; i++)
            {
                point -= Math.Max(probabilities[i], 0);
                if (point < 0) return i;
            }

            return probabilities.Length - 1;
        }

        public override int Mode(Quad[] outputs)
        {
            ArgumentNullException.ThrowIfNull(outputs);
            int best = 0;
            for (int i = 1; i < outputs.Length; i++)
            {
                if (outputs[i] > outputs[best]) best = i;
            }

            return best;
        }

        public override double LogProbability(Quad[] outputs, int action)
        {
            double[] probabilities = Probabilities(outputs);
            if (action < 0 || action >= probabilities.Length) throw new ArgumentOutOfRangeException(nameof(action), action, "No such action");
            return Math.Log(Math.Max(probabilities[action], MinimumProbability));
        }

        public override double Entropy(Quad[] outputs)
        {
            double entropy = 0;
            foreach (double probability in Probabilities(outputs))
            {
                if (probability > 0) entropy -= probability * Math.Log(Math.Max(probability, MinimumProbability));
            }

            return entropy;
        }

        public override void AddGradient(Quad[] outputs, int action, double logProbabilityWeight, double entropyWeight, Quad[] outputGradients,
                                         double[] parameterGradients)
        {
            ArgumentNullException.ThrowIfNull(outputGradients);
            double[] probabilities = Probabilities(outputs);
            if (action < 0 || action >= probabilities.Length) throw new ArgumentOutOfRangeException(nameof(action), action, "No such action");
            if (outputGradients.Length != probabilities.Length) throw new ArgumentException("Every output needs a gradient", nameof(outputGradients));

            if (Outputs == PolicyOutputs.Probabilities)
            {
                // ∂ ln p_a / ∂ p = e_a / p_a and ∂ H / ∂ p_i = -(ln p_i + 1)
                double probability = Math.Max(probabilities[action], MinimumProbability);
                outputGradients[action] += (Quad)(logProbabilityWeight / probability);
                if (entropyWeight != 0)
                {
                    for (int i = 0; i < probabilities.Length; i++)
                        outputGradients[i] += (Quad)(-entropyWeight * (Math.Log(Math.Max(probabilities[i], MinimumProbability)) + 1));
                }

                return;
            }

            // through the soft-max: ∂ ln p_a / ∂ z = e_a - p and ∂ H / ∂ z_i = -p_i (ln p_i + H)
            double entropy = entropyWeight == 0 ? 0 : Entropy(outputs);
            for (int i = 0; i < probabilities.Length; i++)
            {
                double gradient = logProbabilityWeight * ((i == action ? 1 : 0) - probabilities[i]);
                if (entropyWeight != 0) gradient -= entropyWeight * probabilities[i] * (Math.Log(Math.Max(probabilities[i], MinimumProbability)) + entropy);
                outputGradients[i] += (Quad)gradient;
            }
        }
    }
}
