using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// A world an agent acts in, one step at a time: <see cref="Reset"/> starts an episode and gives the first
    /// observation, <see cref="Step"/> applies an action. <typeparamref name="TAction"/> is <see cref="int"/> for a
    /// choice among a fixed set of actions (<see cref="CategoricalPolicy"/>) and <see cref="Quad"/>[] for continuous
    /// actions (<see cref="GaussianPolicy"/>)
    /// </summary>
    public interface IEnvironment<in TAction>
    {
        /// <summary>
        /// Starts a new episode and returns its first observation
        /// </summary>
        Quad[] Reset();

        /// <summary>
        /// Applies the action and returns what followed. After a step that terminated or truncated the episode,
        /// <see cref="Reset"/> must be called before the next step
        /// </summary>
        EnvironmentStep Step(TAction action);
    }

    /// <summary>
    /// What followed an action: the next observation, the reward and whether the episode is over. An episode is
    /// <see cref="Terminated"/> when it reached an end state, after which nothing more is to be expected, so the value
    /// of <see cref="Observation"/> is 0. It is <see cref="Truncated"/> when it was cut off for another reason, such as
    /// a time limit: the agent could have gone on, so returns and advantages still count the value of
    /// <see cref="Observation"/> (they bootstrap)
    /// </summary>
    public sealed class EnvironmentStep
    {
        public EnvironmentStep(Quad[] observation, Quad reward, bool terminated = false, bool truncated = false)
        {
            Observation = observation ?? throw new ArgumentNullException(nameof(observation));
            Reward = reward;
            Terminated = terminated;
            Truncated = truncated;
        }

        /// <summary>
        /// Observation after the action, also when the episode ended with it
        /// </summary>
        public Quad[] Observation { get; }

        public Quad Reward { get; }

        /// <summary>
        /// The episode reached an end state
        /// </summary>
        public bool Terminated { get; }

        /// <summary>
        /// The episode was cut off without reaching an end state; ignored when <see cref="Terminated"/>
        /// </summary>
        public bool Truncated { get; }

        /// <summary>
        /// The episode is over, either way
        /// </summary>
        public bool Done => Terminated || Truncated;
    }

    /// <summary>
    /// Truncates the episodes of another environment after a number of steps
    /// </summary>
    public sealed class TimeLimit<TAction> : IEnvironment<TAction>
    {
        private readonly IEnvironment<TAction> environment;
        private int steps;

        public TimeLimit(IEnvironment<TAction> environment, int maxSteps)
        {
            this.environment = environment ?? throw new ArgumentNullException(nameof(environment));
            if (maxSteps < 1) throw new ArgumentOutOfRangeException(nameof(maxSteps), maxSteps, "Must be greater than 0");
            MaxSteps = maxSteps;
        }

        public int MaxSteps { get; }

        public Quad[] Reset()
        {
            steps = 0;
            return environment.Reset();
        }

        public EnvironmentStep Step(TAction action)
        {
            EnvironmentStep step = environment.Step(action);
            steps++;
            if (step.Terminated || steps < MaxSteps) return step;
            return new EnvironmentStep(step.Observation, step.Reward, false, true);
        }
    }
}
