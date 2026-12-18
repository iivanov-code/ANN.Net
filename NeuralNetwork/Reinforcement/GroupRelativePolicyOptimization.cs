using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// How GRPO averages its token losses over a batch
    /// </summary>
    public enum GroupLossNormalization
    {
        /// <summary>
        /// Mean over the tokens of every completion, then mean over the completions, as in the GRPO paper: every
        /// completion weighs the same, whatever its length
        /// </summary>
        SequenceMean,

        /// <summary>
        /// Mean over all tokens of the batch, as in DAPO: every token weighs the same, so long completions count more
        /// and long bad completions are not let off lightly
        /// </summary>
        TokenMean
    }

    /// <summary>
    /// Settings of <see cref="GroupRelativePolicyOptimization"/>
    /// </summary>
    public sealed class GroupRelativePolicyOptions : GroupPolicyOptions
    {
        public GroupRelativePolicyOptions()
        {
            KullbackLeiblerCoefficient = 0.04f;
        }

        /// <summary>
        /// ε of the token ratio clip(π_θ/π_old, 1 - ε, 1 + ε_high)
        /// </summary>
        public float ClipRange { get; set; } = 0.2f;

        /// <summary>
        /// Upper clip range ε_high; null uses <see cref="ClipRange"/>. DAPO's "clip higher" sets it above
        /// <see cref="ClipRange"/> (0.28) so unlikely tokens can grow
        /// </summary>
        public float? ClipRangeHigh { get; set; }

        public GroupLossNormalization LossNormalization { get; set; } = GroupLossNormalization.SequenceMean;

        internal override void Validate()
        {
            base.Validate();
            if (!(ClipRange >= 0) || float.IsInfinity(ClipRange)) throw new ArgumentOutOfRangeException(nameof(ClipRange), ClipRange, "Must be finite and not negative");
            if (ClipRangeHigh.HasValue && (!(ClipRangeHigh.Value >= 0) || float.IsInfinity(ClipRangeHigh.Value)))
                throw new ArgumentOutOfRangeException(nameof(ClipRangeHigh), ClipRangeHigh, "Must be finite and not negative");
            if (!Enum.IsDefined(LossNormalization)) throw new ArgumentOutOfRangeException(nameof(LossNormalization), LossNormalization, "Invalid value");
        }
    }

    /// <summary>
    /// Group relative policy optimization (GRPO, DeepSeekMath 2024). Every token t of completion i has the ratio
    /// r_i,t = π_θ(y_i,t | x, y_i,&lt;t) / π_old(y_i,t | x, y_i,&lt;t) and the loss
    /// -min(r A_i, clip(r, 1 - ε, 1 + ε) A_i) + β D_i,t, with A_i the group-relative advantage of the completion and
    /// D_i,t = π_ref/π_θ - ln(π_ref/π_θ) - 1 the k3 estimate of the KL divergence from the reference policy. The token
    /// losses are averaged per completion and then over the completions (<see cref="GroupLossNormalization.SequenceMean"/>,
    /// the paper) or over all tokens (<see cref="GroupLossNormalization.TokenMean"/>, DAPO). Defaults: ε = 0.2,
    /// β = 0.04, one iteration, groups of 8
    /// </summary>
    public sealed class GroupRelativePolicyOptimization : GroupPolicyOptimization
    {
        private readonly GroupRelativePolicyOptions options;

        /// <param name="reference">Frozen policy of the KL penalty; may be null when β is 0</param>
        public GroupRelativePolicyOptimization(ISequencePolicy policy, CompletionReward reward, GroupRelativePolicyOptions options = null, ISequencePolicy reference = null)
            : base(policy, reward, options ??= new GroupRelativePolicyOptions(), reference)
        {
            this.options = options;
        }

        private protected override void SequenceLoss(GroupSample sample, Quad[] logProbabilities, BatchTotals totals, Quad[] gradient, SequenceTerm term)
        {
            CheckSample(sample, logProbabilities);
            int length = logProbabilities.Length;
            if (length == 0) return;

            double weight = options.LossNormalization == GroupLossNormalization.SequenceMean ? 1.0 / (totals.Sequences * (double)length) : 1.0 / totals.Tokens;
            double high = options.ClipRangeHigh ?? options.ClipRange;
            double beta = Coefficient;
            for (int t = 0; t < length; t++)
            {
                double loss = PolicyObjectives.ClippedSurrogate(logProbabilities[t], sample.OldLogProbabilities[t], sample.Advantage, options.ClipRange, high,
                                                                out double derivative, out bool clipped);
                if (sample.ReferenceLogProbabilities != null && beta > 0)
                {
                    double kullback = PolicyObjectives.KullbackLeiblerK3(logProbabilities[t], sample.ReferenceLogProbabilities[t], out double kullbackDerivative);
                    loss += beta * kullback;
                    derivative += beta * kullbackDerivative;
                    term.Kullback += kullback;
                }

                term.Loss += weight * loss;
                if (clipped) term.Clipped++;
                term.Count++;
                gradient[t] = (Quad)(weight * derivative);
            }
        }
    }
}
