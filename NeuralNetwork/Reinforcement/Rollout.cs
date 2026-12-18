using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// One step of an agent collected for an on-policy update: in <see cref="State"/> it took <see cref="Action"/>,
    /// which had probability exp(<see cref="LogProbability"/>), received <see cref="Reward"/> and observed
    /// <see cref="NextState"/>
    /// </summary>
    public sealed class RolloutStep<TAction>
    {
        public Quad[] State { get; set; }

        public TAction Action { get; set; }

        public Quad Reward { get; set; }

        /// <summary>
        /// Observation after the action, also when the episode ended with it
        /// </summary>
        public Quad[] NextState { get; set; }

        public bool Terminated { get; set; }

        public bool Truncated { get; set; }

        /// <summary>
        /// ln π(a | s) under the policy that chose the action
        /// </summary>
        public Quad LogProbability { get; set; }

        /// <summary>
        /// V(s) of the critic when the step was taken; 0 without a critic
        /// </summary>
        public Quad Value { get; set; }
    }

    /// <summary>
    /// Steps collected by <see cref="RolloutCollector{TAction}"/>, possibly from several episodes, in the order they
    /// were taken
    /// </summary>
    public sealed class Rollout<TAction>
    {
        public List<RolloutStep<TAction>> Steps { get; } = new List<RolloutStep<TAction>>();

        /// <summary>
        /// Sum of the rewards of every episode that ended during the rollout
        /// </summary>
        public List<Quad> EpisodeReturns { get; } = new List<Quad>();

        /// <summary>
        /// Discounted returns of the steps; see <see cref="Returns.Discounted"/>. Truncated episodes and the end of the
        /// rollout bootstrap with <paramref name="critic"/>, or count nothing more without one
        /// </summary>
        public Quad[] DiscountedReturns(float discount, IVectorNetwork critic = null)
        {
            return Returns.Discounted(Steps.Select(x => x.Reward).ToList(), Steps.Select(x => x.Terminated).ToList(), Steps.Select(x => x.Truncated).ToList(),
                                      critic == null ? null : NextValues(critic), discount);
        }

        /// <summary>
        /// Generalized advantages of the steps with the values recorded in them and the critic for the observations
        /// after the last step of every episode; see <see cref="Returns.GeneralizedAdvantages"/>
        /// </summary>
        public AdvantageEstimate Advantages(IVectorNetwork critic, float discount, float lambda)
        {
            ArgumentNullException.ThrowIfNull(critic);
            return Returns.GeneralizedAdvantages(Steps.Select(x => x.Reward).ToList(), Steps.Select(x => x.Value).ToList(), NextValues(critic),
                                                 Steps.Select(x => x.Terminated).ToList(), Steps.Select(x => x.Truncated).ToList(), discount, lambda);
        }

        /// <summary>
        /// V(s_{t+1}) of every step: the recorded value of the next step within an episode, the critic's value of
        /// the observation where an episode was truncated or the rollout ends, 0 where it terminated
        /// </summary>
        public Quad[] NextValues(IVectorNetwork critic)
        {
            ArgumentNullException.ThrowIfNull(critic);
            var values = new Quad[Steps.Count];
            for (int t = 0; t < values.Length; t++)
            {
                RolloutStep<TAction> step = Steps[t];
                if (step.Terminated) values[t] = 0;
                else if (step.Truncated || t == values.Length - 1) values[t] = critic.Propagate(step.NextState)[0];
                else values[t] = Steps[t + 1].Value;
            }

            return values;
        }
    }

    /// <summary>
    /// Runs a policy in an environment and records its steps. The collector keeps the current observation between
    /// calls, so consecutive rollouts continue the same episode, and resets the environment when an episode ends
    /// </summary>
    public sealed class RolloutCollector<TAction>
    {
        private readonly Random random;
        private Quad[] observation;
        private double episodeReturn;

        /// <param name="critic">Gives V(s) for <see cref="RolloutStep{TAction}.Value"/>; null records 0</param>
        /// <param name="seed">Seed of the random numbers that draw the actions</param>
        public RolloutCollector(IEnvironment<TAction> environment, VectorPolicy<TAction> policy, IVectorNetwork critic = null, int? seed = null)
        {
            Environment = environment ?? throw new ArgumentNullException(nameof(environment));
            Policy = policy ?? throw new ArgumentNullException(nameof(policy));
            Critic = critic;
            random = seed.HasValue ? new Random(seed.Value) : new Random(Utils.NetworkUtils.Rand.Next());
        }

        public IEnvironment<TAction> Environment { get; }

        public VectorPolicy<TAction> Policy { get; }

        public IVectorNetwork Critic { get; }

        /// <summary>
        /// Episodes finished so far
        /// </summary>
        public int Episodes { get; private set; }

        /// <summary>
        /// Takes <paramref name="steps"/> steps with actions drawn from the policy
        /// </summary>
        public Rollout<TAction> Collect(int steps)
        {
            if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "Must be greater than 0");

            var rollout = new Rollout<TAction>();
            for (int t = 0; t < steps; t++)
            {
                observation ??= Environment.Reset();
                Quad[] state = observation;
                TAction action = Policy.Sample(state, random, out Quad logProbability);
                Quad value = Critic == null ? 0 : Critic.Propagate(state)[0];
                EnvironmentStep result = Environment.Step(action);

                rollout.Steps.Add(new RolloutStep<TAction>
                {
                    State = state, Action = action, Reward = result.Reward, NextState = result.Observation, Terminated = result.Terminated,
                    Truncated = result.Truncated && !result.Terminated, LogProbability = logProbability, Value = value
                });

                episodeReturn += result.Reward;
                observation = result.Observation;
                if (result.Done)
                {
                    rollout.EpisodeReturns.Add((Quad)episodeReturn);
                    episodeReturn = 0;
                    observation = null;
                    Episodes++;
                }
            }

            return rollout;
        }
    }
}
