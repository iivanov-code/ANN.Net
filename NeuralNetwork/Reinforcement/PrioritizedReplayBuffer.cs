using System;
using System.Collections.Generic;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// A batch drawn from a <see cref="PrioritizedReplayBuffer{T}"/>
    /// </summary>
    public sealed class PrioritizedBatch<T>
    {
        public PrioritizedBatch(IReadOnlyList<T> items, int[] indices, Quad[] weights)
        {
            Items = items;
            Indices = indices;
            Weights = weights;
        }

        public IReadOnlyList<T> Items { get; }

        /// <summary>
        /// Positions of the items in the buffer, for <see cref="PrioritizedReplayBuffer{T}.UpdatePriorities"/>
        /// </summary>
        public int[] Indices { get; }

        /// <summary>
        /// Importance-sampling weights (N P(i))^-β, divided by the largest weight of the batch
        /// </summary>
        public Quad[] Weights { get; }
    }

    /// <summary>
    /// Prioritized experience replay (Schaul et al., 2016, proportional variant): item i is drawn with probability
    /// P(i) = p_i^α / Σ p_k^α, where p_i = |δ_i| + ε comes from its last TD error, and new items get the largest
    /// priority seen so far so they are replayed at least once. The bias of the non-uniform draws is corrected by the
    /// importance-sampling weights (N P(i))^-β, normalized by the largest weight of the batch, with β annealed linearly
    /// from its start to 1 over <see cref="BetaSteps"/> batches. Draws are stratified: the total priority is split into
    /// as many equal segments as the batch has items and one item is drawn from each
    /// </summary>
    public sealed class PrioritizedReplayBuffer<T>
    {
        private readonly T[] items;
        private readonly SumTree tree;
        private readonly Random random;
        private int next;
        private double maxPriority = 1;
        private long batches;

        /// <param name="alpha">α: 0 draws uniformly, 1 fully in proportion to the priorities</param>
        /// <param name="beta">β at the start: how much of the sampling bias the weights correct</param>
        /// <param name="betaSteps">Batches over which β grows to 1; 0 keeps it fixed</param>
        /// <param name="epsilon">ε added to |δ| so that no item stops being drawn</param>
        /// <param name="seed">Seed of the sampling; null draws one</param>
        public PrioritizedReplayBuffer(int capacity, float alpha = 0.6f, float beta = 0.4f, long betaSteps = 100_000, float epsilon = 1e-6f, int? seed = null)
        {
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Must be greater than 0");
            if (!(alpha >= 0) || float.IsInfinity(alpha)) throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Must be finite and not negative");
            if (!(beta >= 0 && beta <= 1)) throw new ArgumentOutOfRangeException(nameof(beta), beta, "Must be between 0 and 1");
            if (betaSteps < 0) throw new ArgumentOutOfRangeException(nameof(betaSteps), betaSteps, "Must not be negative");
            if (!(epsilon > 0) || float.IsInfinity(epsilon)) throw new ArgumentOutOfRangeException(nameof(epsilon), epsilon, "Must be positive");

            items = new T[capacity];
            tree = new SumTree(capacity);
            random = seed.HasValue ? new Random(seed.Value) : new Random(Utils.NetworkUtils.Rand.Next());
            Alpha = alpha;
            BetaStart = beta;
            BetaSteps = betaSteps;
            Epsilon = epsilon;
        }

        public int Capacity => items.Length;

        public int Count { get; private set; }

        public float Alpha { get; }

        public float BetaStart { get; }

        public long BetaSteps { get; }

        public float Epsilon { get; }

        /// <summary>
        /// β of the next batch
        /// </summary>
        public double Beta => BetaSteps == 0 ? BetaStart : Math.Min(1, BetaStart + ((1 - BetaStart) * batches / (double)BetaSteps));

        /// <summary>
        /// p_i^α of every position; their sum is the normalizer of P(i)
        /// </summary>
        public SumTree Priorities => tree;

        public T this[int index]
        {
            get
            {
                if (index < 0 || index >= Count) throw new ArgumentOutOfRangeException(nameof(index), index, "Outside the buffer");
                return items[index];
            }
        }

        /// <summary>
        /// Stores an item with the largest priority so far (1 at first), overwriting the oldest when the buffer is
        /// full; returns its position
        /// </summary>
        public int Add(T item)
        {
            int index = next;
            items[index] = item;
            tree.Update(index, Math.Pow(maxPriority, Alpha));
            next = (next + 1) % items.Length;
            Count = Math.Min(Count + 1, items.Length);
            return index;
        }

        /// <summary>
        /// Probability P(i) that a draw gives the item at a position
        /// </summary>
        public double Probability(int index) => tree[index] / tree.Total;

        /// <summary>
        /// Draws <paramref name="batchSize"/> items by priority, with their importance-sampling weights, and moves β on
        /// </summary>
        public PrioritizedBatch<T> Sample(int batchSize)
        {
            if (batchSize < 1) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Must be greater than 0");
            if (Count == 0) throw new InvalidOperationException("The buffer is empty");

            double beta = Beta;
            double total = tree.Total;
            double segment = total / batchSize;
            var batch = new T[batchSize];
            var indices = new int[batchSize];
            var weights = new double[batchSize];
            double maxWeight = 0;
            for (int k = 0; k < batchSize; k++)
            {
                int index = Math.Min(tree.Find((k + random.NextDouble()) * segment), Count - 1);
                indices[k] = index;
                batch[k] = items[index];
                weights[k] = Math.Pow(Count * Probability(index), -beta);
                maxWeight = Math.Max(maxWeight, weights[k]);
            }

            var normalized = new Quad[batchSize];
            for (int k = 0; k < batchSize; k++) normalized[k] = (Quad)(weights[k] / maxWeight);
            batches++;
            return new PrioritizedBatch<T>(batch, indices, normalized);
        }

        /// <summary>
        /// New priorities |δ| + ε from the TD errors of the items of a batch
        /// </summary>
        public void UpdatePriorities(IReadOnlyList<int> indices, IReadOnlyList<Quad> errors)
        {
            ArgumentNullException.ThrowIfNull(indices);
            ArgumentNullException.ThrowIfNull(errors);
            if (indices.Count != errors.Count) throw new ArgumentException("Every index needs an error", nameof(errors));

            for (int i = 0; i < indices.Count; i++)
            {
                if (indices[i] < 0 || indices[i] >= Count) throw new ArgumentOutOfRangeException(nameof(indices), indices[i], "Outside the buffer");
                double priority = Math.Abs((double)errors[i]) + Epsilon;
                if (!double.IsFinite(priority)) throw new ArgumentException("Errors must be finite", nameof(errors));
                maxPriority = Math.Max(maxPriority, priority);
                tree.Update(indices[i], Math.Pow(priority, Alpha));
            }
        }
    }
}
