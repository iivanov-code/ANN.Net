using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Settings of <see cref="DeepQLearning"/>
    /// </summary>
    public sealed class DeepQLearningOptions
    {
        /// <summary>
        /// γ: how much a reward one step later is worth now
        /// </summary>
        public float Discount { get; set; } = 0.99f;

        /// <summary>
        /// Double DQN: the online network picks the best next action, the target network values it, which keeps the
        /// targets from overestimating
        /// </summary>
        public bool DoubleQ { get; set; }

        /// <summary>
        /// δ of the Huber loss of the TD error: quadratic (δ_TD² / 2) up to it and linear beyond. 0 uses the squared
        /// error δ_TD² of <see cref="LossFunctions.QValueLoss"/>
        /// </summary>
        public float HuberDelta { get; set; }

        /// <summary>
        /// Steps between hard copies of the online network into the target network; 0 never copies. Ignored when
        /// <see cref="TargetUpdateRate"/> is set
        /// </summary>
        public int TargetUpdateInterval { get; set; } = 100;

        /// <summary>
        /// τ of soft (Polyak) updates after every step: target ← τ online + (1 - τ) target. 0 uses hard copies
        /// </summary>
        public float TargetUpdateRate { get; set; }

        /// <summary>
        /// Threads and gradient clipping of the steps
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        internal void Validate()
        {
            if (!(Discount >= 0 && Discount <= 1)) throw new ArgumentOutOfRangeException(nameof(Discount), Discount, "Must be between 0 and 1");
            if (!(HuberDelta >= 0) || float.IsInfinity(HuberDelta)) throw new ArgumentOutOfRangeException(nameof(HuberDelta), "Must be finite and not negative");
            if (TargetUpdateInterval < 0) throw new ArgumentOutOfRangeException(nameof(TargetUpdateInterval), "Must not be negative");
            if (!(TargetUpdateRate >= 0 && TargetUpdateRate <= 1)) throw new ArgumentOutOfRangeException(nameof(TargetUpdateRate), "Must be between 0 and 1");
        }
    }

    /// <summary>
    /// What a <see cref="DeepQLearning"/> step did
    /// </summary>
    public sealed class QLearningStep
    {
        public QLearningStep(Quad loss, Quad[] errors)
        {
            Loss = loss;
            Errors = errors;
        }

        /// <summary>
        /// Weighted mean loss of the batch before the step
        /// </summary>
        public Quad Loss { get; }

        /// <summary>
        /// TD error target - Q(s, a) of every transition before the step, the new priorities of prioritized replay
        /// </summary>
        public Quad[] Errors { get; }
    }

    /// <summary>
    /// Deep Q-learning (DQN) on batches of <see cref="Transition"/>s, typically from a <see cref="ReplayBuffer{T}"/>
    /// or a <see cref="PrioritizedReplayBuffer{T}"/>: the network gives Q(s, a) for every action, and every step
    /// moves Q(s, a) towards r + γ^n max_a' Q_target(s', a') (or Q_target(s', argmax_a' Q(s', a')) with
    /// <see cref="DeepQLearningOptions.DoubleQ"/>), weighted by importance-sampling weights when given, with a squared or
    /// Huber loss. The target network follows the online network by hard copies or Polyak averaging
    /// (<see cref="NetworkParameters"/>)
    /// </summary>
    public sealed class DeepQLearning
    {
        private readonly DeepQLearningOptions options;

        /// <param name="targetNetwork">Network of the same architecture that gives the targets; it starts as a copy of
        /// <paramref name="network"/>. Null takes the targets from the online network itself</param>
        public DeepQLearning(IVectorNetwork network, IVectorNetwork targetNetwork = null, DeepQLearningOptions options = null)
        {
            Network = network ?? throw new ArgumentNullException(nameof(network));
            TargetNetwork = targetNetwork;
            this.options = options ?? new DeepQLearningOptions();
            this.options.Validate();
            if (targetNetwork != null) NetworkParameters.Copy(network, targetNetwork);
        }

        public IVectorNetwork Network { get; }

        public IVectorNetwork TargetNetwork { get; }

        /// <summary>
        /// Training steps taken
        /// </summary>
        public long Steps { get; private set; }

        /// <summary>
        /// ε-greedy action for a state; see <see cref="ExplorationSchedule.EpsilonGreedy"/>
        /// </summary>
        public int Act(Quad[] state, double epsilon, Random random) => ExplorationSchedule.EpsilonGreedy(Network.Propagate(state), epsilon, random);

        /// <summary>
        /// r + γ^n max Q_target(s', ·) of every transition (Double DQN: the target network's value of the online
        /// network's best action); r alone where the episode terminated
        /// </summary>
        public Quad[] Targets(IReadOnlyList<Transition> transitions)
        {
            ArgumentNullException.ThrowIfNull(transitions);
            IVectorNetwork target = TargetNetwork ?? Network;
            var targets = new Quad[transitions.Count];
            for (int i = 0; i < targets.Length; i++)
            {
                Transition transition = transitions[i] ?? throw new ArgumentException("Every transition must be given", nameof(transitions));
                double value = transition.Reward;
                if (transition.NextState != null)
                {
                    double next;
                    if (options.DoubleQ)
                    {
                        int best = ArgMax(Network.Propagate(transition.NextState));
                        next = target.Propagate(transition.NextState)[best];
                    }
                    else
                    {
                        next = target.Propagate(transition.NextState).Max();
                    }

                    value += Math.Pow(options.Discount, Math.Max(1, transition.Steps)) * next;
                }

                targets[i] = (Quad)value;
            }

            return targets;
        }

        /// <summary>
        /// One step on a batch; <paramref name="weights"/> are importance-sampling weights (null for 1). Updates the
        /// target network when it is due and returns the loss and the TD errors before the step
        /// </summary>
        public QLearningStep Train(IReadOnlyList<Transition> transitions, IReadOnlyList<Quad> weights = null)
        {
            ArgumentNullException.ThrowIfNull(transitions);
            if (weights != null && weights.Count != transitions.Count) throw new ArgumentException("Every transition needs a weight", nameof(weights));
            if (transitions.Count == 0) return new QLearningStep(0, Array.Empty<Quad>());

            Quad[] targets = Targets(transitions);
            int[] actions = transitions.Select(x => x.Action).ToArray();
            List<Quad[]> states = transitions.Select(x => x.State).ToList();
            var errors = new Quad[transitions.Count];
            Quad loss = Network.TrainOutputs(states, (outputs, gradients) => (Quad)Loss(outputs, actions, targets, weights, errors, gradients), options.BatchOptions);

            Steps++;
            if (TargetNetwork != null)
            {
                if (options.TargetUpdateRate > 0) NetworkParameters.Blend(Network, TargetNetwork, options.TargetUpdateRate);
                else if (options.TargetUpdateInterval > 0 && Steps % options.TargetUpdateInterval == 0) NetworkParameters.Copy(Network, TargetNetwork);
            }

            return new QLearningStep(loss, errors);
        }

        /// <summary>
        /// One step on a prioritized batch with its importance-sampling weights; the buffer gets the new priorities
        /// </summary>
        public QLearningStep Train(PrioritizedReplayBuffer<Transition> buffer, int batchSize)
        {
            ArgumentNullException.ThrowIfNull(buffer);
            PrioritizedBatch<Transition> batch = buffer.Sample(batchSize);
            QLearningStep step = Train(batch.Items, batch.Weights);
            buffer.UpdatePriorities(batch.Indices, step.Errors);
            return step;
        }

        /// <summary>
        /// Weighted mean of the squared or Huber loss of the TD errors, with its gradient with respect to the Q values
        /// when <paramref name="gradients"/> is not null
        /// </summary>
        public Quad Loss(IReadOnlyList<Quad[]> values, IReadOnlyList<int> actions, IReadOnlyList<Quad> targets, IReadOnlyList<Quad> weights = null, Quad[][] gradients = null) =>
            (Quad)Loss(values, actions, targets, weights, null, gradients);

        private static int ArgMax(Quad[] values)
        {
            int best = 0;
            for (int i = 1; i < values.Length; i++)
            {
                if (values[i] > values[best]) best = i;
            }

            return best;
        }

        private double Loss(IReadOnlyList<Quad[]> values, IReadOnlyList<int> actions, IReadOnlyList<Quad> targets, IReadOnlyList<Quad> weights, Quad[] errors,
                            Quad[][] gradients)
        {
            ArgumentNullException.ThrowIfNull(values);
            ArgumentNullException.ThrowIfNull(actions);
            ArgumentNullException.ThrowIfNull(targets);
            int n = values.Count;
            if (actions.Count != n || targets.Count != n || (weights != null && weights.Count != n))
                throw new ArgumentException("Every sample needs an action, a target and a weight", nameof(values));
            if (n == 0) return 0;

            double sum = 0;
            double delta = options.HuberDelta;
            for (int i = 0; i < n; i++)
            {
                if (actions[i] < 0 || actions[i] >= values[i].Length) throw new ArgumentOutOfRangeException(nameof(actions), actions[i], "No such action");
                double error = (double)values[i][actions[i]] - targets[i];
                double weight = weights == null ? 1 : (double)weights[i];
                double loss;
                double derivative;
                if (delta == 0)
                {
                    loss = error * error;
                    derivative = 2 * error;
                }
                else if (Math.Abs(error) <= delta)
                {
                    loss = 0.5 * error * error;
                    derivative = error;
                }
                else
                {
                    loss = delta * (Math.Abs(error) - (0.5 * delta));
                    derivative = delta * Math.Sign(error);
                }

                sum += weight * loss;
                if (errors != null) errors[i] = (Quad)(-error);
                if (gradients != null)
                {
                    gradients[i] = new Quad[values[i].Length];
                    gradients[i][actions[i]] = (Quad)(weight * derivative / n);
                }
            }

            return sum / n;
        }
    }
}
