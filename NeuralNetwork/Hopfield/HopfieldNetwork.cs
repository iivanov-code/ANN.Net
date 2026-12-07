using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Utils;

namespace ANN.Net.Hopfield
{
    /// <summary>
    /// Classic Hopfield network: units of -1 and 1, symmetric weights without self-connections, kept as an N x N array.
    /// A unit becomes the sign of its local field Σⱼ wᵢⱼ sⱼ and keeps its value on a field of exactly 0
    /// </summary>
    internal sealed class HopfieldNetwork : ANNetwork, IHopfieldNetwork
    {
        private readonly double[] weights;
        private readonly Random random;

        private HopfieldNetwork(HopfieldNetworkSettings settings)
        {
            Size = settings.Size;
            LearningRule = settings.LearningRule;
            Update = settings.Update;
            MaxSweeps = settings.MaxSweeps;
            weights = new double[Size * Size];
            random = settings.Seed.HasValue ? new Random(settings.Seed.Value) : new Random(NetworkUtils.Rand.Next());
        }

        public static HopfieldNetwork Build(HopfieldNetworkSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Size < 1) throw new ArgumentException("At least one unit is required", nameof(settings));
            if (settings.MaxSweeps < 1) throw new ArgumentException("At least one sweep is required", nameof(settings));
            if (!Enum.IsDefined(settings.LearningRule) || !Enum.IsDefined(settings.Update)) throw new ArgumentException("Unknown learning rule or update", nameof(settings));
            return new HopfieldNetwork(settings);
        }

        internal double[] Weights => weights;

        internal int MaxSweeps { get; }

        public int Size { get; }

        public int PatternCount { get; private set; }

        public HopfieldLearningRule LearningRule { get; }

        public HopfieldUpdate Update { get; }

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors => Array.Empty<Quad>();

        public Quad[] InputGradients => Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        internal void Restore(double[] saved, int patterns)
        {
            if (saved?.Length != weights.Length) throw new ArgumentException($"Expected {weights.Length} weights", nameof(saved));
            saved.CopyTo(weights, 0);
            PatternCount = patterns;
        }

        private static double Spin(Quad value) => value > 0 ? 1 : -1;

        public void Store(params Quad[] pattern)
        {
            GradientUtils.CheckLength(pattern, Size, nameof(pattern));
            double[] p = pattern.Select(Spin).ToArray();
            int n = Size;

            if (LearningRule == HopfieldLearningRule.Hebbian)
            {
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        if (i != j) weights[(i * n) + j] += p[i] * p[j] / n;
                    }
                }
            }
            else
            {
                // Storkey: Δwᵢⱼ = (pᵢpⱼ - pᵢhⱼᵢ - hᵢⱼpⱼ) / N with hᵢⱼ = Σ_{k≠i,j} wᵢₖpₖ, all from the weights before the pattern
                var fields = new double[n];
                for (int i = 0; i < n; i++)
                {
                    double sum = 0;
                    for (int k = 0; k < n; k++) sum += weights[(i * n) + k] * p[k];
                    fields[i] = sum;
                }

                var change = new double[n * n];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        if (i == j) continue;
                        double hij = fields[i] - (weights[(i * n) + j] * p[j]);
                        double hji = fields[j] - (weights[(j * n) + i] * p[i]);
                        change[(i * n) + j] = ((p[i] * p[j]) - (p[i] * hji) - (hij * p[j])) / n;
                    }
                }

                for (int i = 0; i < change.Length; i++) weights[i] += change[i];
            }

            PatternCount++;
        }

        public void Store(IEnumerable<Quad[]> patterns)
        {
            ArgumentNullException.ThrowIfNull(patterns);
            foreach (Quad[] pattern in patterns) Store(pattern);
        }

        public void Clear()
        {
            Array.Clear(weights);
            PatternCount = 0;
        }

        public HopfieldRecall Recall(params Quad[] cue)
        {
            GradientUtils.CheckLength(cue, Size, nameof(cue));
            return Settle(cue.Select(Spin).ToArray(), null);
        }

        public HopfieldRecall Recall(Quad?[] cue)
        {
            ArgumentNullException.ThrowIfNull(cue);
            if (cue.Length != Size) throw new ArgumentException($"Expected {Size} values (null for a missing one) but found {cue.Length}", nameof(cue));

            // missing units start at 0, which adds nothing to the fields, and take a sign in the first sweep
            double[] state = cue.Select(x => x.HasValue ? Spin(x.Value) : 0).ToArray();
            bool[] clamped = cue.Select(x => x.HasValue).ToArray();
            return Settle(state, clamped);
        }

        private double Field(double[] state, int i)
        {
            double sum = 0;
            int row = i * Size;
            for (int j = 0; j < Size; j++) sum += weights[row + j] * state[j];
            return sum;
        }

        private HopfieldRecall Settle(double[] state, bool[] clamped)
        {
            int n = Size;
            int[] order = Enumerable.Range(0, n).ToArray();
            int sweep = 0;
            bool converged = false;
            double[] previous = null;

            while (sweep < MaxSweeps && !converged)
            {
                sweep++;
                bool changed = false;
                if (Update == HopfieldUpdate.Asynchronous)
                {
                    random.Shuffle(order);
                    foreach (int i in order)
                    {
                        if (clamped?[i] == true) continue;
                        double field = Field(state, i);
                        double value = field > 0 ? 1 : field < 0 ? -1 : state[i] == 0 ? 1 : state[i];
                        if (value != state[i])
                        {
                            state[i] = value;
                            changed = true;
                        }
                    }
                }
                else
                {
                    var next = (double[])state.Clone();
                    for (int i = 0; i < n; i++)
                    {
                        if (clamped?[i] == true) continue;
                        double field = Field(state, i);
                        next[i] = field > 0 ? 1 : field < 0 ? -1 : state[i] == 0 ? 1 : state[i];
                    }

                    changed = !next.SequenceEqual(state);

                    // a two-state swing never settles
                    if (changed && previous != null && next.SequenceEqual(previous))
                    {
                        state = next;
                        break;
                    }

                    previous = state;
                    state = next;
                }

                converged = !changed;
            }

            Quad[] result = state.Select(x => (Quad)x).ToArray();
            Values = result;
            return new HopfieldRecall((Quad[])result.Clone(), converged, sweep, Energy(result));
        }

        public Quad Energy(params Quad[] state)
        {
            GradientUtils.CheckLength(state, Size, nameof(state));
            double[] s = state.Select(Spin).ToArray();
            double energy = 0;
            for (int i = 0; i < Size; i++) energy -= s[i] * Field(s, i) / 2;
            return (Quad)energy;
        }

        public Quad[] Propagate(params Quad[] values) => Recall(values).State;

        public Quad Backpropagate(params Quad[] targets)
        {
            throw new NotSupportedException("A Hopfield network stores patterns with Store; it does not train by backpropagation");
        }
    }
}
