using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Scores a completion of a prompt. The completion ends with the stop token when the policy drew one
    /// </summary>
    public delegate Quad CompletionReward(int[] prompt, int[] completion);

    /// <summary>
    /// Settings shared by <see cref="GroupRelativePolicyOptimization"/> and <see cref="GroupSequencePolicyOptimization"/>
    /// </summary>
    public abstract class GroupPolicyOptions
    {
        /// <summary>
        /// G: completions drawn per prompt; their rewards are compared with each other
        /// </summary>
        public int GroupSize { get; set; } = 8;

        /// <summary>
        /// Longest completion; a completion ends earlier with the policy's stop token
        /// </summary>
        public int MaxCompletionLength { get; set; } = 16;

        /// <summary>
        /// μ: training passes over every sampled batch; the first starts with π_θ = π_old, the later ones are where
        /// the clipping matters
        /// </summary>
        public int Iterations { get; set; } = 1;

        /// <summary>
        /// Completions per training step; every iteration shuffles the batch and cuts it into minibatches. 0 trains on
        /// the whole batch in one step per iteration
        /// </summary>
        public int MinibatchSize { get; set; }

        /// <summary>
        /// β of the KL penalty towards the reference policy (the k3 estimator per token); 0 needs no reference policy
        /// </summary>
        public float KullbackLeiblerCoefficient { get; set; }

        /// <summary>
        /// ε of the advantages (r - mean) / (std + ε)
        /// </summary>
        public float AdvantageEpsilon { get; set; } = 1e-4f;

        /// <summary>
        /// Divide the advantages by the standard deviation of the rewards of their group; false keeps r - mean, as in
        /// Dr. GRPO
        /// </summary>
        public bool ScaleAdvantages { get; set; } = true;

        /// <summary>
        /// Seed of the sampling of the completions and of the order of the training steps; null draws one
        /// </summary>
        public int? Seed { get; set; }

        internal virtual void Validate()
        {
            if (GroupSize < 1) throw new ArgumentOutOfRangeException(nameof(GroupSize), GroupSize, "Must be greater than 0");
            if (MaxCompletionLength < 1) throw new ArgumentOutOfRangeException(nameof(MaxCompletionLength), MaxCompletionLength, "Must be greater than 0");
            if (Iterations < 1) throw new ArgumentOutOfRangeException(nameof(Iterations), Iterations, "Must be greater than 0");
            if (MinibatchSize < 0) throw new ArgumentOutOfRangeException(nameof(MinibatchSize), MinibatchSize, "Must not be negative");
            if (!(KullbackLeiblerCoefficient >= 0) || float.IsInfinity(KullbackLeiblerCoefficient))
                throw new ArgumentOutOfRangeException(nameof(KullbackLeiblerCoefficient), "Must be finite and not negative");
            if (!(AdvantageEpsilon >= 0) || float.IsInfinity(AdvantageEpsilon)) throw new ArgumentOutOfRangeException(nameof(AdvantageEpsilon), "Must be finite and not negative");
        }
    }

    /// <summary>
    /// A completion of a group, with everything the update needs
    /// </summary>
    public sealed class GroupSample
    {
        public int[] Prompt { get; set; }

        public int[] Completion { get; set; }

        /// <summary>
        /// ln π_old of every completion token, from the policy that drew it
        /// </summary>
        public Quad[] OldLogProbabilities { get; set; }

        /// <summary>
        /// ln π_ref of every completion token; null without a KL penalty
        /// </summary>
        public Quad[] ReferenceLogProbabilities { get; set; }

        public Quad Reward { get; set; }

        /// <summary>
        /// Group-relative advantage, shared by every token of the completion
        /// </summary>
        public Quad Advantage { get; set; }

        /// <summary>
        /// Index of the prompt the completion belongs to
        /// </summary>
        public int Group { get; set; }
    }

    /// <summary>
    /// What a step of group policy optimization did
    /// </summary>
    public sealed class GroupStepStatistics
    {
        public Quad MeanReward { get; set; }

        /// <summary>
        /// Mean over the groups of the standard deviation of their rewards; 0 means no group taught anything
        /// </summary>
        public Quad RewardStandardDeviation { get; set; }

        /// <summary>
        /// Loss of the batch in the first iteration (the mean of the minibatch losses, weighted by their size)
        /// </summary>
        public Quad Loss { get; set; }

        /// <summary>
        /// Share of the clipped ratios over all iterations: of the tokens for GRPO, of the sequences for GSPO
        /// </summary>
        public Quad ClipFraction { get; set; }

        /// <summary>
        /// Mean k3 estimate of KL(π_θ ‖ π_ref) per token in the first iteration; 0 without a reference policy
        /// </summary>
        public Quad KullbackLeibler { get; set; }

        public Quad MeanCompletionLength { get; set; }

        public int Completions { get; set; }
    }

    /// <summary>
    /// The group-relative training loop of <see cref="GroupRelativePolicyOptimization"/> and
    /// <see cref="GroupSequencePolicyOptimization"/>: for every prompt the current policy (π_old) draws a group of G
    /// completions, a reward function scores them, every completion gets the advantage
    /// A_i = (r_i - mean(r)) / (std(r) + ε) of its group (std over the G rewards, dividing by G), and the policy takes
    /// <see cref="GroupPolicyOptions.Iterations"/> passes over the completions, one step per minibatch
    /// (<see cref="ISequencePolicy.Train"/>), with the loss averaged over the minibatch. The first step of a batch
    /// starts with π_θ = π_old; the later ones are where the clipping matters
    /// </summary>
    public abstract class GroupPolicyOptimization
    {
        private readonly CompletionReward reward;
        private readonly GroupPolicyOptions options;
        private readonly Random random;

        private protected GroupPolicyOptimization(ISequencePolicy policy, CompletionReward reward, GroupPolicyOptions options, ISequencePolicy reference)
        {
            Policy = policy ?? throw new ArgumentNullException(nameof(policy));
            this.reward = reward ?? throw new ArgumentNullException(nameof(reward));
            this.options = options;
            options.Validate();
            Reference = reference;
            if (options.KullbackLeiblerCoefficient > 0 && reference == null)
                throw new ArgumentException("A KL penalty needs a reference policy", nameof(reference));
            random = options.Seed.HasValue ? new Random(options.Seed.Value) : new Random(Utils.NetworkUtils.Rand.Next());
        }

        public ISequencePolicy Policy { get; }

        /// <summary>
        /// Frozen policy of the KL penalty, such as a copy of the model before the training; null without one
        /// </summary>
        public ISequencePolicy Reference { get; }

        /// <summary>
        /// Group-relative advantages (r_i - mean(r)) / (std(r) + ε) of the rewards of one group, with the standard
        /// deviation dividing by the group size; r_i - mean(r) when <paramref name="scale"/> is false
        /// </summary>
        public static Quad[] GroupAdvantages(IReadOnlyList<Quad> rewards, float epsilon = 1e-4f, bool scale = true)
        {
            ArgumentNullException.ThrowIfNull(rewards);
            if (rewards.Count == 0) return Array.Empty<Quad>();

            double mean = rewards.Average(x => (double)x);
            double deviation = Math.Sqrt(rewards.Sum(x => ((double)x - mean) * ((double)x - mean)) / rewards.Count);
            return rewards.Select(x => (Quad)(((double)x - mean) / (scale ? deviation + epsilon : 1))).ToArray();
        }

        /// <summary>
        /// Draws the groups, scores them and trains on them: <see cref="SampleGroups"/> followed by
        /// <see cref="Train"/>
        /// </summary>
        public GroupStepStatistics Step(IReadOnlyList<int[]> prompts)
        {
            List<GroupSample> samples = SampleGroups(prompts);
            GroupStepStatistics statistics = Train(samples);
            double deviations = 0;
            foreach (IGrouping<int, GroupSample> group in samples.GroupBy(x => x.Group))
            {
                double mean = group.Average(x => (double)x.Reward);
                deviations += Math.Sqrt(group.Sum(x => ((double)x.Reward - mean) * ((double)x.Reward - mean)) / group.Count());
            }

            statistics.RewardStandardDeviation = (Quad)(deviations / prompts.Count);
            return statistics;
        }

        /// <summary>
        /// Draws G completions of every prompt with the current policy, scores them and computes their advantages and,
        /// with a KL penalty, their reference log-probabilities
        /// </summary>
        public List<GroupSample> SampleGroups(IReadOnlyList<int[]> prompts)
        {
            ArgumentNullException.ThrowIfNull(prompts);
            if (prompts.Count == 0) throw new ArgumentException("There must be at least one prompt", nameof(prompts));

            var samples = new List<GroupSample>(prompts.Count * options.GroupSize);
            for (int p = 0; p < prompts.Count; p++)
            {
                int[] prompt = prompts[p] ?? throw new ArgumentException("Every prompt must be given", nameof(prompts));
                var group = new List<GroupSample>(options.GroupSize);
                for (int g = 0; g < options.GroupSize; g++)
                {
                    SequenceSample sample = Policy.Sample(prompt, options.MaxCompletionLength, random);
                    group.Add(new GroupSample
                    {
                        Prompt = prompt,
                        Completion = sample.Tokens,
                        OldLogProbabilities = sample.LogProbabilities,
                        Reward = reward(prompt, sample.Tokens),
                        Group = p,
                        ReferenceLogProbabilities = options.KullbackLeiblerCoefficient > 0 ? Reference.LogProbabilities(prompt, sample.Tokens) : null
                    });
                }

                Quad[] advantages = GroupAdvantages(group.Select(x => x.Reward).ToList(), options.AdvantageEpsilon, options.ScaleAdvantages);
                for (int g = 0; g < group.Count; g++) group[g].Advantage = advantages[g];
                samples.AddRange(group);
            }

            return samples;
        }

        /// <summary>
        /// <see cref="GroupPolicyOptions.Iterations"/> passes of steps on sampled groups
        /// </summary>
        public GroupStepStatistics Train(IReadOnlyList<GroupSample> samples)
        {
            ArgumentNullException.ThrowIfNull(samples);
            long tokens = samples.Sum(x => (long)x.Completion.Length);
            var statistics = new GroupStepStatistics
            {
                Completions = samples.Count,
                MeanReward = (Quad)(samples.Count == 0 ? 0 : samples.Average(x => (double)x.Reward)),
                MeanCompletionLength = (Quad)(samples.Count == 0 ? 0 : samples.Average(x => (double)x.Completion.Length))
            };

            int[] order = Enumerable.Range(0, samples.Count).ToArray();
            int size = options.MinibatchSize == 0 ? Math.Max(1, samples.Count) : options.MinibatchSize;
            double loss = 0;
            double kullback = 0;
            long clipped = 0;
            long clipCount = 0;
            for (int iteration = 0; iteration < options.Iterations; iteration++)
            {
                Shuffle(order);
                for (int start = 0; start < order.Length; start += size)
                {
                    List<GroupSample> batch = order.Skip(start).Take(size).Select(i => samples[i]).ToList();
                    var batchTotals = new BatchTotals(batch);
                    var terms = new SequenceTerm[batch.Count];
                    Policy.Train(batch.Select(x => x.Prompt).ToList(), batch.Select(x => x.Completion).ToList(), logProbabilities =>
                    {
                        var gradients = new Quad[batch.Count][];
                        for (int i = 0; i < batch.Count; i++)
                        {
                            gradients[i] = new Quad[batch[i].Completion.Length];
                            terms[i] = new SequenceTerm();
                            SequenceLoss(batch[i], logProbabilities[i], batchTotals, gradients[i], terms[i]);
                        }

                        return gradients;
                    });

                    foreach (SequenceTerm term in terms)
                    {
                        clipped += term.Clipped;
                        clipCount += term.Count;
                        if (iteration == 0)
                        {
                            loss += term.Loss * batch.Count / samples.Count;
                            kullback += term.Kullback;
                        }
                    }
                }
            }

            statistics.Loss = (Quad)loss;
            statistics.ClipFraction = (Quad)(clipCount == 0 ? 0 : (double)clipped / clipCount);
            statistics.KullbackLeibler = (Quad)(tokens == 0 ? 0 : kullback / tokens);
            return statistics;
        }

        /// <summary>
        /// The batch loss of the samples for the given log-probabilities of their tokens under the current policy, with
        /// its gradient with respect to every log-probability in <paramref name="gradients"/> when that is not null
        /// </summary>
        public Quad Loss(IReadOnlyList<GroupSample> samples, IReadOnlyList<Quad[]> logProbabilities, Quad[][] gradients = null)
        {
            ArgumentNullException.ThrowIfNull(samples);
            ArgumentNullException.ThrowIfNull(logProbabilities);
            if (logProbabilities.Count != samples.Count) throw new ArgumentException("Every sample needs its log-probabilities", nameof(logProbabilities));

            var totals = new BatchTotals(samples);
            double loss = 0;
            for (int i = 0; i < samples.Count; i++)
            {
                var gradient = new Quad[samples[i].Completion.Length];
                var term = new SequenceTerm();
                SequenceLoss(samples[i], logProbabilities[i], totals, gradient, term);
                loss += term.Loss;
                if (gradients != null) gradients[i] = gradient;
            }

            return (Quad)loss;
        }

        private protected double Coefficient => options.KullbackLeiblerCoefficient;

        /// <summary>
        /// The share of one completion in the batch loss, with its gradient with respect to the log-probabilities of
        /// its tokens
        /// </summary>
        private protected abstract void SequenceLoss(GroupSample sample, Quad[] logProbabilities, BatchTotals totals, Quad[] gradient, SequenceTerm term);

        private protected static void CheckSample(GroupSample sample, Quad[] logProbabilities)
        {
            ArgumentNullException.ThrowIfNull(sample);
            ArgumentNullException.ThrowIfNull(logProbabilities);
            int length = sample.Completion.Length;
            if (logProbabilities.Length != length || sample.OldLogProbabilities.Length != length
                || (sample.ReferenceLogProbabilities != null && sample.ReferenceLogProbabilities.Length != length))
                throw new ArgumentException("Every token needs its current, old and reference log-probabilities", nameof(logProbabilities));
        }

        private void Shuffle(int[] order)
        {
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        /// <summary>
        /// Counts of a batch that the normalization of the loss needs
        /// </summary>
        private protected sealed class BatchTotals
        {
            public BatchTotals(IReadOnlyList<GroupSample> samples)
            {
                Sequences = samples.Count(x => x.Completion.Length > 0);
                Tokens = samples.Sum(x => (long)x.Completion.Length);
            }

            public int Sequences { get; }

            public long Tokens { get; }
        }

        /// <summary>
        /// What the loss of one completion came to
        /// </summary>
        private protected sealed class SequenceTerm
        {
            public double Loss { get; set; }

            public double Kullback { get; set; }

            public long Clipped { get; set; }

            public long Count { get; set; }
        }
    }
}
