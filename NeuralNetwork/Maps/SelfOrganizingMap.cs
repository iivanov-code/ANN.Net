using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Utils;

namespace ANN.Net.Maps
{
    /// <summary>
    /// Kohonen self-organizing map. Nodes sit at points of the plane: (x, y) on a rectangular grid, (x + ½ (y mod 2),
    /// y √3/2) on a hexagonal one, so that neighbours are one step apart on both; a torus takes the shortest way around.
    /// Prototypes are kept node by node in double precision
    /// </summary>
    internal sealed class SelfOrganizingMap : ANNetwork, ISelfOrganizingMap
    {
        private static readonly double RowHeight = Math.Sqrt(3) / 2;

        private readonly double[] prototypes;
        private readonly double[] pointX, pointY;
        private readonly Random random;
        private readonly int[] labels;
        private bool initialized;

        private SelfOrganizingMap(SelfOrganizingMapSettings settings)
        {
            Settings = settings;
            InputSize = settings.InputSize;
            Width = settings.Width;
            Height = settings.Height;
            prototypes = new double[NodeCount * InputSize];
            random = settings.Seed.HasValue ? new Random(settings.Seed.Value) : new Random(NetworkUtils.Rand.Next());
            labels = Enumerable.Repeat(-1, NodeCount).ToArray();

            pointX = new double[NodeCount];
            pointY = new double[NodeCount];
            for (int node = 0; node < NodeCount; node++)
            {
                (int x, int y) = Coordinates(node);
                bool hexagonal = settings.Topology == SomTopology.Hexagonal;
                pointX[node] = x + (hexagonal && y % 2 == 1 ? 0.5 : 0);
                pointY[node] = hexagonal ? y * RowHeight : y;
            }
        }

        public static SelfOrganizingMap Build(SelfOrganizingMapSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.InputSize < 1) throw new ArgumentException("At least one input is required", nameof(settings));
            if (settings.Width < 1 || settings.Height < 1 || (long)settings.Width * settings.Height > 1_000_000)
                throw new ArgumentException("The grid needs between 1 and 1,000,000 nodes", nameof(settings));
            if (!Enum.IsDefined(settings.Topology) || !Enum.IsDefined(settings.Neighborhood) || !Enum.IsDefined(settings.Decay) || !Enum.IsDefined(settings.Initialization))
                throw new ArgumentException("Unknown topology, neighbourhood, decay or initialization", nameof(settings));
            if (settings.Toroidal && settings.Topology == SomTopology.Hexagonal && settings.Height % 2 == 1)
                throw new ArgumentException("A hexagonal torus needs an even height", nameof(settings));
            if (!(settings.InitialRadius >= 0) || !(settings.FinalRadius > 0) || !float.IsFinite(settings.InitialRadius))
                throw new ArgumentException("The radii must be finite, the final one above 0", nameof(settings));
            if (!(settings.InitialLearningRate > 0 && settings.InitialLearningRate <= 1) || !(settings.FinalLearningRate > 0 && settings.FinalLearningRate <= 1))
                throw new ArgumentException("The learning rates must be in (0, 1]", nameof(settings));

            return new SelfOrganizingMap(settings);
        }

        internal SelfOrganizingMapSettings Settings { get; }

        internal double[] Prototypes => prototypes;

        internal bool Initialized => initialized;

        public int InputSize { get; }

        public int Width { get; }

        public int Height { get; }

        public int NodeCount => Width * Height;

        public SomTopology Topology => Settings.Topology;

        public bool Toroidal => Settings.Toroidal;

        public IReadOnlyList<int> NodeLabels => labels;

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors => Array.Empty<Quad>();

        public Quad[] InputGradients => Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        private double InitialRadius => Settings.InitialRadius > 0 ? Settings.InitialRadius : Math.Max(1, Math.Max(Width, Height) / 2.0);

        // grid

        public (int X, int Y) Coordinates(int node)
        {
            CheckNode(node);
            return (node % Width, node / Width);
        }

        public Quad[] Prototype(int node)
        {
            CheckNode(node);
            return prototypes.AsSpan(node * InputSize, InputSize).ToArray().Select(x => (Quad)x).ToArray();
        }

        private void CheckNode(int node)
        {
            if (node < 0 || node >= NodeCount) throw new ArgumentOutOfRangeException(nameof(node));
        }

        public double GridDistance(int first, int second)
        {
            CheckNode(first);
            CheckNode(second);
            return Distance(first, second);
        }

        private double Distance(int first, int second)
        {
            double dx = Math.Abs(pointX[first] - pointX[second]), dy = Math.Abs(pointY[first] - pointY[second]);
            if (Settings.Toroidal)
            {
                double periodX = Width, periodY = Topology == SomTopology.Hexagonal ? Height * RowHeight : Height;
                dx = Math.Min(dx, periodX - dx);
                dy = Math.Min(dy, periodY - dy);
            }

            return Math.Sqrt((dx * dx) + (dy * dy));
        }

        private bool AreNeighbours(int first, int second) => first != second && Distance(first, second) < 1.01;

        private double Neighbourhood(double distance, double radius) => Settings.Neighborhood == SomNeighborhood.Gaussian
            ? Math.Exp(-(distance * distance) / (2 * radius * radius))
            : distance <= radius ? 1 : 0;

        private double Scheduled(double first, double last, int step, int steps)
        {
            if (steps <= 1) return last;
            double t = (double)step / (steps - 1);
            return Settings.Decay == SomDecay.Exponential ? first * Math.Pow(last / first, t) : first + ((last - first) * t);
        }

        // matching

        private double SquaredDistance(ReadOnlySpan<Quad> input, int node)
        {
            ReadOnlySpan<double> prototype = prototypes.AsSpan(node * InputSize, InputSize);
            double sum = 0;
            for (int i = 0; i < InputSize; i++)
            {
                double d = (double)input[i] - prototype[i];
                sum += d * d;
            }

            return sum;
        }

        /// <summary>
        /// Best and second best node; the lower index wins a tie
        /// </summary>
        private (int Best, int Second) Matching(ReadOnlySpan<Quad> input)
        {
            int best = -1, second = -1;
            double bestDistance = double.PositiveInfinity, secondDistance = double.PositiveInfinity;
            for (int node = 0; node < NodeCount; node++)
            {
                double d = SquaredDistance(input, node);
                if (d < bestDistance)
                {
                    second = best;
                    secondDistance = bestDistance;
                    best = node;
                    bestDistance = d;
                }
                else if (d < secondDistance)
                {
                    second = node;
                    secondDistance = d;
                }
            }

            return (best, second);
        }

        public int BestMatchingUnit(params Quad[] input)
        {
            GradientUtils.CheckLength(input, InputSize, nameof(input));
            return Matching(input).Best;
        }

        public Quad[] Distances(params Quad[] input)
        {
            GradientUtils.CheckLength(input, InputSize, nameof(input));
            return Enumerable.Range(0, NodeCount).Select(node => (Quad)Math.Sqrt(SquaredDistance(input, node))).ToArray();
        }

        public Quad[] Propagate(params Quad[] values)
        {
            (int x, int y) = Coordinates(BestMatchingUnit(values));
            Values = new Quad[] { x, y };
            return (Quad[])Values.Clone();
        }

        public Quad Backpropagate(params Quad[] targets)
        {
            throw new NotSupportedException("A self-organizing map trains with Train or TrainBatch, not by backpropagation");
        }

        // initialization

        private void Check(IReadOnlyList<Quad[]> data)
        {
            ArgumentNullException.ThrowIfNull(data);
            if (data.Count == 0) throw new ArgumentException("At least one sample is required", nameof(data));
            foreach (Quad[] sample in data) GradientUtils.CheckLength(sample, InputSize, nameof(data));
        }

        public void Initialize(IReadOnlyList<Quad[]> data)
        {
            Check(data);
            if (Settings.Initialization == SomInitialization.Linear) InitializeLinear(data);
            else InitializeRandom(data);
            initialized = true;
        }

        private void InitializeRandom(IReadOnlyList<Quad[]> data)
        {
            for (int i = 0; i < InputSize; i++)
            {
                double min = data.Min(x => (double)x[i]), max = data.Max(x => (double)x[i]);
                for (int node = 0; node < NodeCount; node++) prototypes[(node * InputSize) + i] = min + ((max - min) * random.NextDouble());
            }
        }

        /// <summary>
        /// Mean plus the grid spread over ±2 standard deviations along the two main directions of the data, found by power
        /// iteration on its covariance (the second after removing the first)
        /// </summary>
        private void InitializeLinear(IReadOnlyList<Quad[]> data)
        {
            int n = InputSize;
            var mean = new double[n];
            foreach (Quad[] x in data)
            {
                for (int i = 0; i < n; i++) mean[i] += (double)x[i] / data.Count;
            }

            var covariance = new double[n * n];
            foreach (Quad[] x in data)
            {
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++) covariance[(i * n) + j] += ((double)x[i] - mean[i]) * ((double)x[j] - mean[j]) / data.Count;
                }
            }

            (double[] first, double firstValue) = Principal(covariance, n, null);
            (double[] second, double secondValue) = n > 1 ? Principal(covariance, n, first) : (new double[n], 0);
            double spreadX = 2 * Math.Sqrt(Math.Max(firstValue, 0)), spreadY = 2 * Math.Sqrt(Math.Max(secondValue, 0));

            // the longer side of the grid follows the main direction
            bool widthFirst = Width >= Height;
            double maxX = pointX.Max(), maxY = pointY.Max();
            for (int node = 0; node < NodeCount; node++)
            {
                double u = maxX > 0 ? ((2 * pointX[node]) / maxX) - 1 : 0, v = maxY > 0 ? ((2 * pointY[node]) / maxY) - 1 : 0;
                double a = widthFirst ? u : v, b = widthFirst ? v : u;
                for (int i = 0; i < n; i++) prototypes[(node * n) + i] = mean[i] + (a * spreadX * first[i]) + (b * spreadY * second[i]);
            }
        }

        private (double[] Vector, double Value) Principal(double[] covariance, int n, double[] removed)
        {
            var vector = Enumerable.Range(0, n).Select(i => 1 + (0.1 * i)).ToArray();
            double value = 0;
            for (int iteration = 0; iteration < 500; iteration++)
            {
                if (removed != null)
                {
                    double projection = vector.Zip(removed, (a, b) => a * b).Sum();
                    for (int i = 0; i < n; i++) vector[i] -= projection * removed[i];
                }

                var next = new double[n];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++) next[i] += covariance[(i * n) + j] * vector[j];
                }

                double norm = Math.Sqrt(next.Sum(x => x * x));
                if (norm < 1e-300) return (new double[n], 0);
                for (int i = 0; i < n; i++) next[i] /= norm;
                value = norm;
                vector = next;
            }

            return (vector, value);
        }

        // training

        public Quad Train(IReadOnlyList<Quad[]> data, int epochs)
        {
            Check(data);
            if (epochs < 1) throw new ArgumentOutOfRangeException(nameof(epochs), "At least one epoch is required");
            if (!initialized) Initialize(data);

            int steps = epochs * data.Count, step = 0;
            int[] order = Enumerable.Range(0, data.Count).ToArray();
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                random.Shuffle(order);
                foreach (int index in order)
                {
                    Quad[] x = data[index];
                    double rate = Scheduled(Settings.InitialLearningRate, Settings.FinalLearningRate, step, steps);
                    double radius = Scheduled(InitialRadius, Settings.FinalRadius, step, steps);
                    step++;

                    int best = Matching(x).Best;
                    for (int node = 0; node < NodeCount; node++)
                    {
                        double influence = rate * Neighbourhood(Distance(best, node), radius);
                        if (influence < 1e-12) continue;
                        Span<double> prototype = prototypes.AsSpan(node * InputSize, InputSize);
                        for (int i = 0; i < InputSize; i++) prototype[i] += influence * ((double)x[i] - prototype[i]);
                    }
                }
            }

            return QuantizationError(data);
        }

        public Quad TrainBatch(IReadOnlyList<Quad[]> data, int epochs)
        {
            Check(data);
            if (epochs < 1) throw new ArgumentOutOfRangeException(nameof(epochs), "At least one epoch is required");
            if (!initialized) Initialize(data);

            var bests = new int[data.Count];
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                double radius = Scheduled(InitialRadius, Settings.FinalRadius, epoch, epochs);
                Parallel.For(0, data.Count, s => bests[s] = Matching(data[s]).Best);

                // every prototype is a weighted mean, its samples added in order, so the result does not depend on the threads
                Parallel.For(0, NodeCount, node =>
                {
                    var sum = new double[InputSize];
                    double weight = 0;
                    for (int s = 0; s < data.Count; s++)
                    {
                        double h = Neighbourhood(Distance(bests[s], node), radius);
                        if (h == 0) continue;
                        weight += h;
                        for (int i = 0; i < InputSize; i++) sum[i] += h * (double)data[s][i];
                    }

                    if (weight > 0)
                    {
                        for (int i = 0; i < InputSize; i++) prototypes[(node * InputSize) + i] = sum[i] / weight;
                    }
                });
            }

            return QuantizationError(data);
        }

        // quality

        public Quad QuantizationError(IReadOnlyList<Quad[]> data)
        {
            Check(data);
            return (Quad)data.Average(x => Math.Sqrt(SquaredDistance(x, Matching(x).Best)));
        }

        public Quad TopographicError(IReadOnlyList<Quad[]> data)
        {
            Check(data);
            if (NodeCount < 2) return 0;
            return (Quad)data.Average(x =>
            {
                (int best, int second) = Matching(x);
                return AreNeighbours(best, second) ? 0.0 : 1.0;
            });
        }

        public Quad[] UMatrix()
        {
            var result = new Quad[NodeCount];
            for (int node = 0; node < NodeCount; node++)
            {
                double sum = 0;
                int count = 0;
                for (int other = 0; other < NodeCount; other++)
                {
                    if (!AreNeighbours(node, other)) continue;
                    double d = 0;
                    for (int i = 0; i < InputSize; i++)
                    {
                        double difference = prototypes[(node * InputSize) + i] - prototypes[(other * InputSize) + i];
                        d += difference * difference;
                    }

                    sum += Math.Sqrt(d);
                    count++;
                }

                result[node] = count == 0 ? 0 : (Quad)(sum / count);
            }

            return result;
        }

        // labels

        public void Label(IReadOnlyList<Quad[]> data, IReadOnlyList<int> sampleLabels)
        {
            Check(data);
            ArgumentNullException.ThrowIfNull(sampleLabels);
            if (sampleLabels.Count != data.Count) throw new ArgumentException("Every sample needs a label", nameof(sampleLabels));
            if (sampleLabels.Any(x => x < 0)) throw new ArgumentException("Labels must not be negative", nameof(sampleLabels));

            var votes = new Dictionary<int, int>[NodeCount];
            for (int s = 0; s < data.Count; s++)
            {
                int best = Matching(data[s]).Best;
                votes[best] ??= new Dictionary<int, int>();
                votes[best][sampleLabels[s]] = votes[best].GetValueOrDefault(sampleLabels[s]) + 1;
            }

            for (int node = 0; node < NodeCount; node++)
            {
                labels[node] = votes[node] == null ? -1 : votes[node].OrderByDescending(x => x.Value).ThenBy(x => x.Key).First().Key;
            }

            // nodes no sample chose take the label of the nearest labelled prototype
            int[] labelled = Enumerable.Range(0, NodeCount).Where(node => votes[node] != null).ToArray();
            for (int node = 0; node < NodeCount; node++)
            {
                if (votes[node] != null) continue;
                Quad[] prototype = Prototype(node);
                labels[node] = labels[labelled.OrderBy(other => SquaredDistance(prototype, other)).First()];
            }
        }

        public int Classify(params Quad[] input) => labels[BestMatchingUnit(input)];

        internal void Restore(double[] saved, IReadOnlyList<int> savedLabels)
        {
            if (saved?.Length != prototypes.Length) throw new ArgumentException($"Expected {prototypes.Length} prototype values", nameof(saved));
            saved.CopyTo(prototypes, 0);
            initialized = true;
            if (savedLabels != null)
            {
                if (savedLabels.Count != NodeCount) throw new ArgumentException("One label is needed per node", nameof(savedLabels));
                for (int node = 0; node < NodeCount; node++) labels[node] = savedLabels[node];
            }
        }
    }
}
