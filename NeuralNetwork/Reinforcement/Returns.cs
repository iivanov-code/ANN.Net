using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Advantages and the returns the critic learns, as computed by <see cref="Returns.GeneralizedAdvantages"/>
    /// </summary>
    public sealed class AdvantageEstimate
    {
        public AdvantageEstimate(Quad[] advantages, Quad[] returns)
        {
            Advantages = advantages ?? throw new ArgumentNullException(nameof(advantages));
            Returns = returns ?? throw new ArgumentNullException(nameof(returns));
        }

        /// <summary>
        /// How much better every action turned out than the critic expected
        /// </summary>
        public Quad[] Advantages { get; }

        /// <summary>
        /// Advantage plus value: the target of the critic
        /// </summary>
        public Quad[] Returns { get; }
    }

    /// <summary>
    /// Discounted returns and generalized advantage estimation (GAE) over a sequence of steps that may span several
    /// episodes. Step t ends its episode when terminated[t] or truncated[t]; the last step of the sequence ends it as
    /// well, since what follows is unknown. A terminated episode is worth nothing afterwards; a truncated episode, and
    /// the cut at the end of the sequence, bootstrap with the value of the observation after the step
    /// </summary>
    public static class Returns
    {
        /// <summary>
        /// G_t = r_t + γ G_{t+1} within an episode. Where the episode ends G_t = r_t when terminated and
        /// r_t + γ V(s_{t+1}) otherwise
        /// </summary>
        /// <param name="bootstrapValues">V(s_{t+1}), the value of the observation after every step; only read where an
        /// episode is truncated or the sequence ends. Null counts them as 0</param>
        public static Quad[] Discounted(IReadOnlyList<Quad> rewards, IReadOnlyList<bool> terminated, IReadOnlyList<bool> truncated,
                                        IReadOnlyList<Quad> bootstrapValues, float discount)
        {
            int n = Check(rewards, terminated, truncated, discount);
            if (bootstrapValues != null && bootstrapValues.Count != n) throw new ArgumentException("Every step needs a bootstrap value", nameof(bootstrapValues));

            var returns = new Quad[n];
            double next = 0;
            for (int t = n - 1; t >= 0; t--)
            {
                double following;
                if (terminated[t]) following = 0;
                else if (truncated[t] || t == n - 1) following = bootstrapValues == null ? 0 : (double)bootstrapValues[t];
                else following = next;

                next = rewards[t] + (discount * following);
                returns[t] = (Quad)next;
            }

            return returns;
        }

        /// <summary>
        /// Generalized advantage estimation: δ_t = r_t + γ V(s_{t+1}) - V(s_t), with V(s_{t+1}) = 0 when the step
        /// terminated, and A_t = δ_t + γλ A_{t+1} within an episode (A_t = δ_t at its last step). The returns are
        /// A_t + V(s_t). λ = 1 gives the discounted return minus the value, λ = 0 the one-step TD error
        /// </summary>
        /// <param name="values">V(s_t) of every step</param>
        /// <param name="nextValues">V(s_{t+1}), the value of the observation after every step, also where the episode
        /// ended (it is ignored when terminated)</param>
        public static AdvantageEstimate GeneralizedAdvantages(IReadOnlyList<Quad> rewards, IReadOnlyList<Quad> values, IReadOnlyList<Quad> nextValues,
                                                              IReadOnlyList<bool> terminated, IReadOnlyList<bool> truncated, float discount, float lambda)
        {
            int n = Check(rewards, terminated, truncated, discount);
            ArgumentNullException.ThrowIfNull(values);
            ArgumentNullException.ThrowIfNull(nextValues);
            if (values.Count != n || nextValues.Count != n) throw new ArgumentException("Every step needs a value and a next value", nameof(values));
            if (!(lambda >= 0 && lambda <= 1)) throw new ArgumentOutOfRangeException(nameof(lambda), lambda, "Must be between 0 and 1");

            var advantages = new Quad[n];
            var returns = new Quad[n];
            double next = 0;
            for (int t = n - 1; t >= 0; t--)
            {
                double following = terminated[t] ? 0 : (double)nextValues[t];
                double delta = rewards[t] + (discount * following) - values[t];
                bool ends = terminated[t] || truncated[t] || t == n - 1;
                next = delta + (ends ? 0 : discount * lambda * next);
                advantages[t] = (Quad)next;
                returns[t] = (Quad)(next + values[t]);
            }

            return new AdvantageEstimate(advantages, returns);
        }

        /// <summary>
        /// (x - mean) / (standard deviation + ε), the advantages most policy updates use; all 0 when they are all equal
        /// </summary>
        public static Quad[] Normalize(IReadOnlyList<Quad> values, double epsilon = 1e-8)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Count == 0) return Array.Empty<Quad>();

            double mean = values.Average(x => (double)x);
            double deviation = Math.Sqrt(values.Sum(x => ((double)x - mean) * ((double)x - mean)) / values.Count);
            return values.Select(x => (Quad)(((double)x - mean) / (deviation + epsilon))).ToArray();
        }

        private static int Check(IReadOnlyList<Quad> rewards, IReadOnlyList<bool> terminated, IReadOnlyList<bool> truncated, float discount)
        {
            ArgumentNullException.ThrowIfNull(rewards);
            ArgumentNullException.ThrowIfNull(terminated);
            ArgumentNullException.ThrowIfNull(truncated);
            if (terminated.Count != rewards.Count || truncated.Count != rewards.Count)
                throw new ArgumentException("Every step needs its terminated and truncated flags", nameof(terminated));
            if (!(discount >= 0 && discount <= 1)) throw new ArgumentOutOfRangeException(nameof(discount), discount, "Must be between 0 and 1");
            return rewards.Count;
        }
    }
}
