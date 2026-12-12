using System;
using System.Collections.Generic;

namespace ANN.Net.LanguageModels
{
    /// <summary>
    /// Picks a token from a probability distribution: greedy, with temperature, or from the top-k tokens only
    /// </summary>
    internal static class TokenSampler
    {
        private const double LOG_EPSILON = 1e-7;

        public static int Sample(Quad[] probabilities, float temperature, int topK, Random random) => Sample(probabilities, temperature, topK, 0, random);

        public static int Sample(Quad[] probabilities, float temperature, int topK, float topP, Random random)
        {
            if (probabilities == null) throw new ArgumentNullException(nameof(probabilities));
            if (probabilities.Length < 1) throw new ArgumentException("Distribution must not be empty", nameof(probabilities));
            if (float.IsNaN(temperature) || temperature < 0) throw new ArgumentOutOfRangeException(nameof(temperature), "Must not be negative");
            if (topK < 0) throw new ArgumentOutOfRangeException(nameof(topK), "Must not be negative");
            if (!(topP >= 0 && topP <= 1)) throw new ArgumentOutOfRangeException(nameof(topP), "Must be in [0, 1]");

            if (temperature == 0)
            {
                return ArgMax(probabilities);
            }

            if (random == null) throw new ArgumentNullException(nameof(random));

            List<int> candidates = Candidates(probabilities, topK);

            // soft-max of log(p) / temperature over the candidates, computed relative to the largest term
            double[] weights = new double[candidates.Count];
            double maxLogit = double.NegativeInfinity;
            for (int i = 0; i < candidates.Count; i++)
            {
                weights[i] = Math.Log(Math.Max((double)(float)probabilities[candidates[i]], LOG_EPSILON)) / temperature;
                maxLogit = Math.Max(maxLogit, weights[i]);
            }

            double total = 0;
            for (int i = 0; i < weights.Length; i++)
            {
                weights[i] = Math.Exp(weights[i] - maxLogit);
                total += weights[i];
            }

            if (topP > 0 && topP < 1) (candidates, weights, total) = Nucleus(candidates, weights, total, topP);

            double point = random.NextDouble() * total;
            double cumulative = 0;
            for (int i = 0; i < weights.Length; i++)
            {
                cumulative += weights[i];
                if (point < cumulative)
                {
                    return candidates[i];
                }
            }

            return candidates[candidates.Count - 1];
        }

        /// <summary>
        /// The most likely candidates (lowest id on ties) until their weights reach topP of the total
        /// </summary>
        private static (List<int> Candidates, double[] Weights, double Total) Nucleus(List<int> candidates, double[] weights, double total, float topP)
        {
            int[] order = new int[candidates.Count];
            for (int i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(order, (a, b) =>
            {
                int byWeight = weights[b].CompareTo(weights[a]);
                return byWeight != 0 ? byWeight : candidates[a].CompareTo(candidates[b]);
            });

            var kept = new List<int>();
            var keptWeights = new List<double>();
            double cumulative = 0;
            foreach (int i in order)
            {
                kept.Add(candidates[i]);
                keptWeights.Add(weights[i]);
                cumulative += weights[i];
                if (cumulative >= topP * total) break;
            }

            return (kept, keptWeights.ToArray(), cumulative);
        }

        /// <summary>
        /// The distribution with the penalties of the tokens in <paramref name="sequence"/> applied to the
        /// log-probabilities, normalized again; the same array without penalties
        /// </summary>
        public static Quad[] Penalize(Quad[] probabilities, IReadOnlyList<int> sequence, float repetition, float frequency, float presence)
        {
            if (repetition == 1 && frequency == 0 && presence == 0) return probabilities;

            var counts = new Dictionary<int, int>();
            foreach (int token in sequence) counts[token] = counts.TryGetValue(token, out int count) ? count + 1 : 1;

            var logits = new double[probabilities.Length];
            double max = double.NegativeInfinity;
            for (int i = 0; i < logits.Length; i++)
            {
                logits[i] = Math.Log(Math.Max((double)(float)probabilities[i], LOG_EPSILON));
                if (counts.TryGetValue(i, out int count)) logits[i] = (logits[i] * repetition) - (frequency * count) - presence;
                max = Math.Max(max, logits[i]);
            }

            double total = 0;
            for (int i = 0; i < logits.Length; i++)
            {
                logits[i] = Math.Exp(logits[i] - max);
                total += logits[i];
            }

            var result = new Quad[logits.Length];
            for (int i = 0; i < logits.Length; i++) result[i] = (Quad)(logits[i] / total);
            return result;
        }

        public static int ArgMax(Quad[] values)
        {
            int best = 0;
            for (int i = 1; i < values.Length; i++)
            {
                if (values[i] > values[best])
                {
                    best = i;
                }
            }

            return best;
        }

        private static List<int> Candidates(Quad[] probabilities, int topK)
        {
            List<int> candidates = new List<int>(probabilities.Length);
            for (int i = 0; i < probabilities.Length; i++)
            {
                candidates.Add(i);
            }

            if (topK > 0 && topK < probabilities.Length)
            {
                // most likely first, lowest id on ties, keep topK
                candidates.Sort((a, b) =>
                {
                    int byProbability = probabilities[b].CompareTo(probabilities[a]);
                    return byProbability != 0 ? byProbability : a.CompareTo(b);
                });
                candidates.RemoveRange(topK, candidates.Count - topK);
            }

            return candidates;
        }
    }
}
