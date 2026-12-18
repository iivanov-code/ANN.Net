using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// How ε of ε-greedy exploration falls from its start to its end
    /// </summary>
    public enum DecayType
    {
        /// <summary>
        /// Straight line from the start to the end over the decay steps, the end afterwards
        /// </summary>
        Linear,

        /// <summary>
        /// end + (start - end) · rate^step
        /// </summary>
        Exponential
    }

    /// <summary>
    /// ε of ε-greedy exploration as a function of the step
    /// </summary>
    public sealed class ExplorationSchedule
    {
        /// <param name="decay">For <see cref="DecayType.Linear"/> the steps to reach the end, for
        /// <see cref="DecayType.Exponential"/> the factor applied per step (between 0 and 1)</param>
        public ExplorationSchedule(float start, float end, double decay, DecayType type = DecayType.Linear)
        {
            if (!(start >= 0 && start <= 1)) throw new ArgumentOutOfRangeException(nameof(start), start, "Must be between 0 and 1");
            if (!(end >= 0 && end <= 1)) throw new ArgumentOutOfRangeException(nameof(end), end, "Must be between 0 and 1");
            if (!Enum.IsDefined(type)) throw new ArgumentOutOfRangeException(nameof(type), type, "Invalid value");
            if (type == DecayType.Linear && !(decay > 0)) throw new ArgumentOutOfRangeException(nameof(decay), decay, "The steps must be positive");
            if (type == DecayType.Exponential && !(decay >= 0 && decay <= 1)) throw new ArgumentOutOfRangeException(nameof(decay), decay, "The rate must be between 0 and 1");

            Start = start;
            End = end;
            Decay = decay;
            Type = type;
        }

        public float Start { get; }

        public float End { get; }

        public double Decay { get; }

        public DecayType Type { get; }

        /// <summary>
        /// ε at a step, counting from 0
        /// </summary>
        public double Epsilon(long step)
        {
            if (step < 0) throw new ArgumentOutOfRangeException(nameof(step), step, "Must not be negative");
            if (Type == DecayType.Exponential) return End + ((Start - End) * Math.Pow(Decay, step));
            return step >= Decay ? End : Start + ((End - Start) * step / Decay);
        }

        /// <summary>
        /// A random action with probability ε, otherwise the one with the largest value (the lowest index on ties)
        /// </summary>
        public static int EpsilonGreedy(Quad[] values, double epsilon, Random random)
        {
            ArgumentNullException.ThrowIfNull(values);
            ArgumentNullException.ThrowIfNull(random);
            if (values.Length == 0) throw new ArgumentException("There must be at least one action", nameof(values));
            if (random.NextDouble() < epsilon) return random.Next(values.Length);

            int best = 0;
            for (int i = 1; i < values.Length; i++)
            {
                if (values[i] > values[best]) best = i;
            }

            return best;
        }
    }
}
