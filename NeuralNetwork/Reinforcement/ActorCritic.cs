using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Settings of <see cref="ActorCritic{TAction}"/>
    /// </summary>
    public class ActorCriticOptions
    {
        /// <summary>
        /// γ: how much a reward one step later is worth now
        /// </summary>
        public float Discount { get; set; } = 0.99f;

        /// <summary>
        /// λ of generalized advantage estimation: 1 uses the whole discounted return, 0 the one-step TD error
        /// </summary>
        public float Lambda { get; set; } = 0.95f;

        /// <summary>
        /// Weight of the critic's loss; the actor and the critic are separate networks, so it scales the critic's
        /// gradient
        /// </summary>
        public float ValueCoefficient { get; set; } = 0.5f;

        /// <summary>
        /// Weight of the entropy bonus that keeps the policy exploring
        /// </summary>
        public float EntropyCoefficient { get; set; }

        /// <summary>
        /// Scale the advantages of every update to mean 0 and standard deviation 1
        /// </summary>
        public bool NormalizeAdvantages { get; set; }

        /// <summary>
        /// Threads and gradient clipping (<see cref="BatchOptions.MaxGradientNorm"/>) of the steps of the actor and the
        /// critic
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        internal virtual void Validate()
        {
            if (!(Discount >= 0 && Discount <= 1)) throw new ArgumentOutOfRangeException(nameof(Discount), Discount, "Must be between 0 and 1");
            if (!(Lambda >= 0 && Lambda <= 1)) throw new ArgumentOutOfRangeException(nameof(Lambda), Lambda, "Must be between 0 and 1");
            if (!(ValueCoefficient >= 0) || float.IsInfinity(ValueCoefficient)) throw new ArgumentOutOfRangeException(nameof(ValueCoefficient), "Must be finite and not negative");
            if (!float.IsFinite(EntropyCoefficient)) throw new ArgumentOutOfRangeException(nameof(EntropyCoefficient), "Must be finite");
        }
    }

    /// <summary>
    /// Advantage actor-critic (A2C): the actor is a policy network, the critic a separate vector network with one output
    /// that learns V(s). Every update takes one step of each on a rollout: the actor on
    /// -mean(A ln π(a | s)) - c_H mean(H(π(· | s))) with A the generalized advantages, the critic on
    /// c_V mean((V(s) - R)²) with R = A + V(s). A shared trunk with two heads is not supported: the vector networks
    /// of the library have one output vector and one backward pass, so actor and critic are kept apart
    /// </summary>
    public sealed class ActorCritic<TAction>
    {
        private readonly ActorCriticOptions options;

        public ActorCritic(VectorPolicy<TAction> actor, IVectorNetwork critic, ActorCriticOptions options = null)
        {
            Actor = actor ?? throw new ArgumentNullException(nameof(actor));
            Critic = critic ?? throw new ArgumentNullException(nameof(critic));
            if (critic.OutputSize != 1) throw new ArgumentException("The critic must have one output", nameof(critic));
            this.options = options ?? new ActorCriticOptions();
            this.options.Validate();
        }

        public VectorPolicy<TAction> Actor { get; }

        public IVectorNetwork Critic { get; }

        /// <summary>
        /// One step of the actor and of the critic on a rollout collected with the current policy, by a
        /// <see cref="RolloutCollector{TAction}"/> with this critic
        /// </summary>
        public PolicyUpdateStatistics Update(Rollout<TAction> rollout)
        {
            ArgumentNullException.ThrowIfNull(rollout);
            if (rollout.Steps.Count == 0) return new PolicyUpdateStatistics();

            AdvantageEstimate estimate = rollout.Advantages(Critic, options.Discount, options.Lambda);
            IReadOnlyList<Quad> advantages = options.NormalizeAdvantages ? Returns.Normalize(estimate.Advantages) : estimate.Advantages;
            List<Quad[]> states = rollout.Steps.Select(x => x.State).ToList();
            List<TAction> actions = rollout.Steps.Select(x => x.Action).ToList();
            var totals = new PolicyUpdateTotals();

            var parameterGradients = new double[Actor.DistributionParameters.Length];
            Actor.Network.TrainOutputs(states, (outputs, gradients) =>
                (Quad)PolicyLosses.Actor(Actor, outputs, actions, null, advantages, 0, options.EntropyCoefficient, gradients, parameterGradients, totals), options.BatchOptions);
            Actor.Step(parameterGradients);

            List<Quad> values = rollout.Steps.Select(x => x.Value).ToList();
            Critic.TrainOutputs(states, (outputs, gradients) =>
                (Quad)PolicyLosses.Critic(outputs, values, estimate.Returns, 0, options.ValueCoefficient, gradients, totals), options.BatchOptions);

            return totals.ToStatistics(1, 1, false);
        }

        /// <summary>
        /// The actor's loss -mean(A ln π) - c_H mean(H) for the outputs of the policy network, with its gradient with
        /// respect to every output in <paramref name="outputGradients"/> when that is not null
        /// </summary>
        public Quad PolicyLoss(IReadOnlyList<Quad[]> outputs, IReadOnlyList<TAction> actions, IReadOnlyList<Quad> advantages, Quad[][] outputGradients = null) =>
            (Quad)PolicyLosses.Actor(Actor, outputs, actions, null, advantages, 0, options.EntropyCoefficient, outputGradients, null, null);
    }
}
