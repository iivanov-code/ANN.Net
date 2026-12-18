using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Settings of <see cref="ProximalPolicyOptimization{TAction}"/>
    /// </summary>
    public sealed class ProximalPolicyOptions : ActorCriticOptions
    {
        public ProximalPolicyOptions()
        {
            NormalizeAdvantages = true;
        }

        /// <summary>
        /// ε of the clipped ratio clip(π/π_old, 1 - ε, 1 + ε)
        /// </summary>
        public float ClipRange { get; set; } = 0.2f;

        /// <summary>
        /// Passes over the rollout per update
        /// </summary>
        public int Epochs { get; set; } = 4;

        /// <summary>
        /// Samples per step; the rollout is shuffled and cut into minibatches every epoch
        /// </summary>
        public int MinibatchSize { get; set; } = 64;

        /// <summary>
        /// Clip range of the critic's change around the values recorded in the rollout; 0 turns value clipping off
        /// </summary>
        public float ValueClipRange { get; set; }

        /// <summary>
        /// The update stops when the approximate KL(π_old ‖ π_θ) of a minibatch, measured before its step, exceeds
        /// it; 0 never stops early
        /// </summary>
        public float TargetKullbackLeibler { get; set; }

        /// <summary>
        /// Seed of the shuffling of the minibatches; null draws one
        /// </summary>
        public int? Seed { get; set; }

        internal override void Validate()
        {
            base.Validate();
            if (!(ClipRange > 0) || float.IsInfinity(ClipRange)) throw new ArgumentOutOfRangeException(nameof(ClipRange), ClipRange, "Must be positive");
            if (Epochs < 1) throw new ArgumentOutOfRangeException(nameof(Epochs), Epochs, "Must be greater than 0");
            if (MinibatchSize < 1) throw new ArgumentOutOfRangeException(nameof(MinibatchSize), MinibatchSize, "Must be greater than 0");
            if (!(ValueClipRange >= 0) || float.IsInfinity(ValueClipRange)) throw new ArgumentOutOfRangeException(nameof(ValueClipRange), "Must be finite and not negative");
            if (!(TargetKullbackLeibler >= 0) || float.IsInfinity(TargetKullbackLeibler))
                throw new ArgumentOutOfRangeException(nameof(TargetKullbackLeibler), "Must be finite and not negative");
        }
    }

    /// <summary>
    /// Proximal policy optimization (PPO-clip): a rollout of the current policy is reused for several epochs of
    /// minibatch steps on the clipped surrogate loss -min(r A, clip(r, 1 - ε, 1 + ε) A), r = π_θ(a | s) / π_old(a | s),
    /// minus an entropy bonus, while a separate critic learns the returns, optionally with clipped value changes.
    /// Advantages come from GAE(λ) and are normalized over the rollout by default. Works with any
    /// <see cref="VectorPolicy{TAction}"/>: discrete actions with <see cref="CategoricalPolicy"/>, continuous ones with
    /// <see cref="GaussianPolicy"/>
    /// </summary>
    public sealed class ProximalPolicyOptimization<TAction>
    {
        private readonly ProximalPolicyOptions options;
        private readonly Random random;

        public ProximalPolicyOptimization(VectorPolicy<TAction> actor, IVectorNetwork critic, ProximalPolicyOptions options = null)
        {
            Actor = actor ?? throw new ArgumentNullException(nameof(actor));
            Critic = critic ?? throw new ArgumentNullException(nameof(critic));
            if (critic.OutputSize != 1) throw new ArgumentException("The critic must have one output", nameof(critic));
            this.options = options ?? new ProximalPolicyOptions();
            this.options.Validate();
            random = this.options.Seed.HasValue ? new Random(this.options.Seed.Value) : new Random(Utils.NetworkUtils.Rand.Next());
        }

        public VectorPolicy<TAction> Actor { get; }

        public IVectorNetwork Critic { get; }

        /// <summary>
        /// Trains on a rollout collected with the current policy by a <see cref="RolloutCollector{TAction}"/> with this
        /// critic
        /// </summary>
        public PolicyUpdateStatistics Update(Rollout<TAction> rollout)
        {
            ArgumentNullException.ThrowIfNull(rollout);
            int n = rollout.Steps.Count;
            if (n == 0) return new PolicyUpdateStatistics();

            AdvantageEstimate estimate = rollout.Advantages(Critic, options.Discount, options.Lambda);
            Quad[] advantages = options.NormalizeAdvantages ? Returns.Normalize(estimate.Advantages) : estimate.Advantages;
            int[] order = Enumerable.Range(0, n).ToArray();
            var totals = new PolicyUpdateTotals();
            int epochs = 0;
            int minibatches = 0;

            for (int epoch = 0; epoch < options.Epochs; epoch++)
            {
                epochs++;
                Shuffle(order);
                for (int start = 0; start < n; start += options.MinibatchSize)
                {
                    int[] batch = order.Skip(start).Take(options.MinibatchSize).ToArray();
                    List<Quad[]> states = batch.Select(i => rollout.Steps[i].State).ToList();
                    List<TAction> actions = batch.Select(i => rollout.Steps[i].Action).ToList();
                    List<Quad> oldLogProbabilities = batch.Select(i => rollout.Steps[i].LogProbability).ToList();
                    List<Quad> batchAdvantages = batch.Select(i => advantages[i]).ToList();

                    if (options.TargetKullbackLeibler > 0 && Kullback(states, actions, oldLogProbabilities) > options.TargetKullbackLeibler)
                        return totals.ToStatistics(epochs, minibatches, true);

                    var parameterGradients = new double[Actor.DistributionParameters.Length];
                    Actor.Network.TrainOutputs(states, (outputs, gradients) =>
                        (Quad)PolicyLosses.Actor(Actor, outputs, actions, oldLogProbabilities, batchAdvantages, options.ClipRange, options.EntropyCoefficient, gradients,
                                                 parameterGradients, totals), options.BatchOptions);
                    Actor.Step(parameterGradients);

                    List<Quad> oldValues = batch.Select(i => rollout.Steps[i].Value).ToList();
                    List<Quad> returns = batch.Select(i => estimate.Returns[i]).ToList();
                    Critic.TrainOutputs(states, (outputs, gradients) =>
                        (Quad)PolicyLosses.Critic(outputs, oldValues, returns, options.ValueClipRange, options.ValueCoefficient, gradients, totals), options.BatchOptions);
                    minibatches++;
                }
            }

            return totals.ToStatistics(epochs, minibatches, false);
        }

        /// <summary>
        /// The clipped surrogate loss minus the entropy bonus, averaged over the samples, for the outputs of the policy
        /// network; with its gradient with respect to every output in <paramref name="outputGradients"/> when that is
        /// not null
        /// </summary>
        public Quad PolicyLoss(IReadOnlyList<Quad[]> outputs, IReadOnlyList<TAction> actions, IReadOnlyList<Quad> oldLogProbabilities, IReadOnlyList<Quad> advantages,
                               Quad[][] outputGradients = null)
        {
            ArgumentNullException.ThrowIfNull(oldLogProbabilities);
            return (Quad)PolicyLosses.Actor(Actor, outputs, actions, oldLogProbabilities, advantages, options.ClipRange, options.EntropyCoefficient, outputGradients, null, null);
        }

        /// <summary>
        /// The critic's loss c_V mean(max((V - R)², (V_clipped - R)²)) for its outputs, with the gradient with respect
        /// to every output in <paramref name="outputGradients"/> when that is not null
        /// </summary>
        public Quad ValueLoss(IReadOnlyList<Quad[]> outputs, IReadOnlyList<Quad> oldValues, IReadOnlyList<Quad> returns, Quad[][] outputGradients = null) =>
            (Quad)PolicyLosses.Critic(outputs, oldValues, returns, options.ValueClipRange, options.ValueCoefficient, outputGradients, null);

        private double Kullback(List<Quad[]> states, List<TAction> actions, List<Quad> oldLogProbabilities)
        {
            double sum = 0;
            for (int i = 0; i < states.Count; i++)
            {
                double logProbability = Actor.LogProbability(Actor.Network.Propagate(states[i]), actions[i]);
                sum += PolicyObjectives.KullbackLeiblerK3(oldLogProbabilities[i], logProbability, out _);
            }

            return sum / states.Count;
        }

        private void Shuffle(int[] order)
        {
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }
    }
}
