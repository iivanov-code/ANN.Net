using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Settings of <see cref="GroupSequencePolicyOptimization"/>
    /// </summary>
    public sealed class GroupSequencePolicyOptions : GroupPolicyOptions
    {
        /// <summary>
        /// Lower clip range of the sequence ratio: clip(s, 1 - low, 1 + high). The sequence ratio is a geometric mean
        /// of token ratios and stays close to 1, so its clip range is far smaller than PPO's; the GSPO paper uses
        /// 3e-4 and 4e-4
        /// </summary>
        public float ClipRangeLow { get; set; } = 3e-4f;

        public float ClipRangeHigh { get; set; } = 4e-4f;

        internal override void Validate()
        {
            base.Validate();
            if (!(ClipRangeLow >= 0) || float.IsInfinity(ClipRangeLow)) throw new ArgumentOutOfRangeException(nameof(ClipRangeLow), ClipRangeLow, "Must be finite and not negative");
            if (!(ClipRangeHigh >= 0) || float.IsInfinity(ClipRangeHigh)) throw new ArgumentOutOfRangeException(nameof(ClipRangeHigh), ClipRangeHigh, "Must be finite and not negative");
        }
    }

    /// <summary>
    /// Group sequence policy optimization (GSPO, 2025): GRPO's group-relative advantages with one importance ratio per
    /// completion, s_i = (π_θ(y_i | x) / π_old(y_i | x))^(1/|y_i|) = exp(mean over the tokens of ln π_θ - ln π_old),
    /// clipped at the sequence level. Completion i has the loss -min(s_i A_i, clip(s_i, 1 - ε_low, 1 + ε_high) A_i),
    /// averaged over the completions, so when it is not clipped its gradient is
    /// -s_i A_i (1/|y_i|) Σ_t ∇ ln π_θ(y_i,t | x, y_i,&lt;t). An optional KL penalty β mean_t D_i,t (k3, as in GRPO)
    /// is added per completion; the paper uses none (β = 0, the default). The token variant GSPO-token gives every
    /// token the ratio sg[s_i] π_θ(y_i,t)/sg[π_θ(y_i,t)], which has the same value and gradient as long as all tokens
    /// of a completion share its advantage, as they do here, so it is not a separate option
    /// </summary>
    public sealed class GroupSequencePolicyOptimization : GroupPolicyOptimization
    {
        private readonly GroupSequencePolicyOptions options;

        /// <param name="reference">Frozen policy of the KL penalty; may be null when β is 0</param>
        public GroupSequencePolicyOptimization(ISequencePolicy policy, CompletionReward reward, GroupSequencePolicyOptions options = null, ISequencePolicy reference = null)
            : base(policy, reward, options ??= new GroupSequencePolicyOptions(), reference)
        {
            this.options = options;
        }

        /// <summary>
        /// s_i = exp(mean over the tokens of ln π_θ - ln π_old)
        /// </summary>
        public static Quad SequenceRatio(Quad[] logProbabilities, Quad[] oldLogProbabilities)
        {
            ArgumentNullException.ThrowIfNull(logProbabilities);
            ArgumentNullException.ThrowIfNull(oldLogProbabilities);
            if (logProbabilities.Length != oldLogProbabilities.Length) throw new ArgumentException("Every token needs an old log-probability", nameof(oldLogProbabilities));
            if (logProbabilities.Length == 0) return 1;

            double sum = 0;
            for (int t = 0; t < logProbabilities.Length; t++) sum += (double)logProbabilities[t] - oldLogProbabilities[t];
            return (Quad)Math.Exp(sum / logProbabilities.Length);
        }

        private protected override void SequenceLoss(GroupSample sample, Quad[] logProbabilities, BatchTotals totals, Quad[] gradient, SequenceTerm term)
        {
            CheckSample(sample, logProbabilities);
            int length = logProbabilities.Length;
            if (length == 0) return;

            double sum = 0;
            for (int t = 0; t < length; t++) sum += (double)logProbabilities[t] - sample.OldLogProbabilities[t];
            double ratio = Math.Exp(sum / length);
            double loss = PolicyObjectives.ClippedRatio(ratio, sample.Advantage, options.ClipRangeLow, options.ClipRangeHigh, out double derivative, out bool clipped);

            // d ln s / d ln π_t = 1 / |y|
            double weight = 1.0 / totals.Sequences;
            double beta = Coefficient;
            for (int t = 0; t < length; t++)
            {
                double tokenDerivative = derivative / length;
                if (sample.ReferenceLogProbabilities != null && beta > 0)
                {
                    double kullback = PolicyObjectives.KullbackLeiblerK3(logProbabilities[t], sample.ReferenceLogProbabilities[t], out double kullbackDerivative);
                    loss += beta * kullback / length;
                    tokenDerivative += beta * kullbackDerivative / length;
                    term.Kullback += kullback;
                }

                gradient[t] = (Quad)(weight * tokenDerivative);
            }

            term.Loss += weight * loss;
            if (clipped) term.Clipped++;
            term.Count++;
        }
    }
}
