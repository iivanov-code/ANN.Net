using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Models;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Turns the steps of an agent into n-step transitions: the transition of step t has the reward
    /// r_t + γ r_{t+1} + … + γ^(n-1) r_{t+n-1}, the state n steps later as <see cref="Transition.NextState"/> and
    /// <see cref="Transition.Steps"/> = n, so its Q-learning target is that reward plus γ^n max Q(s_{t+n}, ·). At
    /// the end of an episode the waiting steps are completed with fewer steps; their next state is null when the
    /// episode terminated and the last observation when it was truncated
    /// </summary>
    public sealed class NStepTransitions
    {
        private readonly List<(Quad[] State, int Action, Quad Reward)> pending = new List<(Quad[], int, Quad)>();

        public NStepTransitions(int steps, float discount)
        {
            if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "Must be greater than 0");
            if (!(discount >= 0 && discount <= 1)) throw new ArgumentOutOfRangeException(nameof(discount), discount, "Must be between 0 and 1");
            Steps = steps;
            Discount = discount;
        }

        public int Steps { get; }

        public float Discount { get; }

        /// <summary>
        /// Records a step and returns the transitions it completes: none while fewer than n steps wait, one after
        /// that, and all the waiting ones when the episode ends
        /// </summary>
        public IReadOnlyList<Transition> Add(Quad[] state, int action, Quad reward, Quad[] nextState, bool terminated, bool truncated = false)
        {
            ArgumentNullException.ThrowIfNull(state);
            if (!terminated) ArgumentNullException.ThrowIfNull(nextState);

            pending.Add((state, action, reward));
            var completed = new List<Transition>();
            if (terminated || truncated)
            {
                while (pending.Count > 0) completed.Add(Complete(pending.Count, terminated ? null : nextState));
            }
            else if (pending.Count == Steps)
            {
                completed.Add(Complete(Steps, nextState));
            }

            return completed;
        }

        /// <summary>
        /// Forgets the waiting steps, for an episode abandoned without its end
        /// </summary>
        public void Clear() => pending.Clear();

        private Transition Complete(int count, Quad[] nextState)
        {
            double reward = 0;
            double factor = 1;
            for (int k = 0; k < count; k++)
            {
                reward += factor * pending[k].Reward;
                factor *= Discount;
            }

            var transition = new Transition { State = pending[0].State, Action = pending[0].Action, Reward = (Quad)reward, NextState = nextState, Steps = count };
            pending.RemoveAt(0);
            return transition;
        }
    }
}
