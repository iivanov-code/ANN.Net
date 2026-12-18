using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// The per-sample terms of the policy-optimization losses, each with its derivative, as used by
    /// <see cref="ActorCritic{TAction}"/>, <see cref="ProximalPolicyOptimization{TAction}"/>,
    /// <see cref="GroupRelativePolicyOptimization"/> and <see cref="GroupSequencePolicyOptimization"/>
    /// </summary>
    public static class PolicyObjectives
    {
        /// <summary>
        /// PPO's clipped surrogate loss -min(r A, clip(r, 1 - ε_low, 1 + ε_high) A) with r = exp(ln π - ln π_old).
        /// <paramref name="gradient"/> is its derivative with respect to ln π: -r A, or 0 where the clipped term is the
        /// smaller one (r above 1 + ε_high with A &gt; 0, or below 1 - ε_low with A &lt; 0), which
        /// <paramref name="clipped"/> tells
        /// </summary>
        public static double ClippedSurrogate(double logProbability, double oldLogProbability, double advantage, double clipLow, double clipHigh,
                                              out double gradient, out bool clipped)
        {
            double ratio = Math.Exp(logProbability - oldLogProbability);
            return ClippedRatio(ratio, advantage, clipLow, clipHigh, out gradient, out clipped);
        }

        /// <summary>
        /// -min(r A, clip(r, 1 - ε_low, 1 + ε_high) A) for a given ratio r; <paramref name="gradient"/> is the derivative
        /// with respect to ln r, which is -r A where the unclipped term counts and 0 elsewhere
        /// </summary>
        public static double ClippedRatio(double ratio, double advantage, double clipLow, double clipHigh, out double gradient, out bool clipped)
        {
            if (!(clipLow >= 0) || !(clipHigh >= 0)) throw new ArgumentOutOfRangeException(nameof(clipLow), "Clip ranges must not be negative");

            double unclipped = ratio * advantage;
            double bounded = Math.Clamp(ratio, 1 - clipLow, 1 + clipHigh) * advantage;
            clipped = bounded < unclipped;
            gradient = clipped ? 0 : -unclipped;
            return -Math.Min(unclipped, bounded);
        }

        /// <summary>
        /// The k3 estimator of KL(π_θ ‖ π_ref) from a sample of π_θ: π_ref/π_θ - ln(π_ref/π_θ) - 1, never negative.
        /// <paramref name="gradient"/> is its derivative with respect to ln π_θ: 1 - π_ref/π_θ. With π_old in place
        /// of π_θ and π_θ in place of π_ref it is the approximate KL(π_old ‖ π_θ) that PPO reports
        /// </summary>
        public static double KullbackLeiblerK3(double logProbability, double referenceLogProbability, out double gradient)
        {
            double logRatio = referenceLogProbability - logProbability;
            double ratio = Math.Exp(logRatio);
            gradient = 1 - ratio;
            return ratio - logRatio - 1;
        }

        /// <summary>
        /// Squared error of the critic, (V - R)², or with a clip range ε > 0 the PPO form
        /// max((V - R)², (V_old + clip(V - V_old, -ε, ε) - R)²). <paramref name="gradient"/> is its derivative with
        /// respect to V
        /// </summary>
        public static double ValueLoss(double value, double oldValue, double target, double clipRange, out double gradient)
        {
            if (!(clipRange >= 0)) throw new ArgumentOutOfRangeException(nameof(clipRange), clipRange, "Must not be negative");

            double error = value - target;
            double loss = error * error;
            gradient = 2 * error;
            if (clipRange == 0) return loss;

            double change = value - oldValue;
            bool inside = Math.Abs(change) <= clipRange;
            double clippedError = oldValue + Math.Clamp(change, -clipRange, clipRange) - target;
            double clippedLoss = clippedError * clippedError;
            if (clippedLoss <= loss) return loss;

            gradient = inside ? 2 * clippedError : 0;
            return clippedLoss;
        }
    }
}
