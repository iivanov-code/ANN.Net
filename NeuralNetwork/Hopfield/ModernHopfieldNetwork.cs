using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Utils;

namespace ANN.Net.Hopfield
{
    /// <summary>
    /// Modern Hopfield network with its patterns kept row by row
    /// </summary>
    internal sealed class ModernHopfieldNetwork : ANNetwork, IModernHopfieldNetwork
    {
        private readonly List<double> patterns = new List<double>();
        private float beta;

        private ModernHopfieldNetwork(ModernHopfieldNetworkSettings settings)
        {
            PatternSize = settings.PatternSize;
            Beta = settings.Beta;
        }

        public static ModernHopfieldNetwork Build(ModernHopfieldNetworkSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.PatternSize < 1) throw new ArgumentException("Patterns need at least one value", nameof(settings));
            if (!float.IsFinite(settings.Beta) || settings.Beta <= 0) throw new ArgumentException("β must be positive", nameof(settings));
            return new ModernHopfieldNetwork(settings);
        }

        internal IReadOnlyList<double> Patterns => patterns;

        public int PatternSize { get; }

        public int PatternCount => patterns.Count / PatternSize;

        public float Beta
        {
            get => beta;
            set
            {
                if (!float.IsFinite(value) || value <= 0) throw new ArgumentOutOfRangeException(nameof(value), "β must be positive");
                beta = value;
            }
        }

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors => Array.Empty<Quad>();

        public Quad[] InputGradients => Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        public void Store(params Quad[] pattern)
        {
            GradientUtils.CheckLength(pattern, PatternSize, nameof(pattern));
            patterns.AddRange(pattern.Select(x => (double)x));
        }

        public void Store(IEnumerable<Quad[]> patternList)
        {
            ArgumentNullException.ThrowIfNull(patternList);
            foreach (Quad[] pattern in patternList) Store(pattern);
        }

        public void Clear() => patterns.Clear();

        private ReadOnlySpan<double> Memory => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(patterns);

        private void RequirePatterns()
        {
            if (PatternCount == 0) throw new InvalidOperationException("No pattern is stored");
        }

        public Quad[] Attention(params Quad[] query)
        {
            GradientUtils.CheckLength(query, PatternSize, nameof(query));
            RequirePatterns();
            return HopfieldMath.Attention(Memory, PatternCount, PatternSize, query.Select(x => (double)x).ToArray(), beta).Select(x => (Quad)x).ToArray();
        }

        public Quad[] Retrieve(Quad[] query, int steps = 1)
        {
            GradientUtils.CheckLength(query, PatternSize, nameof(query));
            return RetrieveFrom(query.Select(x => (double)x).ToArray(), steps);
        }

        public Quad[] Retrieve(Quad?[] query, int steps = 1)
        {
            ArgumentNullException.ThrowIfNull(query);
            if (query.Length != PatternSize) throw new ArgumentException($"Expected {PatternSize} values (null for a missing one) but found {query.Length}", nameof(query));
            return RetrieveFrom(query.Select(x => x.HasValue ? (double)x.Value : 0).ToArray(), steps);
        }

        private Quad[] RetrieveFrom(double[] state, int steps)
        {
            if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "At least one step is required");
            RequirePatterns();
            for (int step = 0; step < steps; step++)
            {
                state = HopfieldMath.Mix(Memory, PatternCount, PatternSize, HopfieldMath.Attention(Memory, PatternCount, PatternSize, state, beta));
            }

            Values = state.Select(x => (Quad)x).ToArray();
            return (Quad[])Values.Clone();
        }

        public Quad Energy(params Quad[] state)
        {
            GradientUtils.CheckLength(state, PatternSize, nameof(state));
            RequirePatterns();
            double[] xi = state.Select(x => (double)x).ToArray();
            var dots = new double[PatternCount];
            ReadOnlySpan<double> memory = Memory;
            for (int m = 0; m < dots.Length; m++)
            {
                for (int i = 0; i < PatternSize; i++) dots[m] += memory[(m * PatternSize) + i] * xi[i];
            }

            return (Quad)(-HopfieldMath.LogSumExp(dots, beta) + (xi.Sum(x => x * x) / 2));
        }

        public Quad[] Propagate(params Quad[] values) => Retrieve(values);

        public Quad Backpropagate(params Quad[] targets)
        {
            throw new NotSupportedException("A modern Hopfield network stores patterns with Store; use a Hopfield layer to learn them by backpropagation");
        }
    }
}
