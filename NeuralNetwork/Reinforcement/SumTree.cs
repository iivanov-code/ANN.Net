using System;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Binary tree of priorities in which every node holds the sum of its children, so changing a priority, the total
    /// and finding the item where a running sum crosses a value all take O(log n): the index of
    /// <see cref="PrioritizedReplayBuffer{T}"/>
    /// </summary>
    public sealed class SumTree
    {
        private readonly double[] nodes;
        private readonly int leaves;

        public SumTree(int capacity)
        {
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Must be greater than 0");
            Capacity = capacity;
            leaves = 1;
            while (leaves < capacity) leaves *= 2;
            nodes = new double[2 * leaves];
        }

        public int Capacity { get; }

        /// <summary>
        /// Sum of all priorities
        /// </summary>
        public double Total => nodes[1];

        public double this[int index]
        {
            get
            {
                CheckIndex(index);
                return nodes[leaves + index];
            }
        }

        /// <summary>
        /// Sets the priority of an item and updates the sums above it
        /// </summary>
        public void Update(int index, double priority)
        {
            CheckIndex(index);
            if (!(priority >= 0) || double.IsInfinity(priority)) throw new ArgumentOutOfRangeException(nameof(priority), priority, "Must be finite and not negative");

            int node = leaves + index;
            nodes[node] = priority;
            for (node /= 2; node >= 1; node /= 2) nodes[node] = nodes[2 * node] + nodes[(2 * node) + 1];
        }

        /// <summary>
        /// Sum of the priorities of the items before <paramref name="index"/>
        /// </summary>
        public double Prefix(int index)
        {
            if (index < 0 || index > Capacity) throw new ArgumentOutOfRangeException(nameof(index), index, "Outside the tree");

            double sum = 0;
            int node = leaves + index;
            while (node > 1)
            {
                if (node % 2 == 1) sum += nodes[node - 1];
                node /= 2;
            }

            return sum;
        }

        /// <summary>
        /// The item i with Prefix(i) &lt;= <paramref name="prefixSum"/> &lt; Prefix(i + 1), skipping items of priority 0;
        /// a value at or beyond the total gives the last item with a priority
        /// </summary>
        public int Find(double prefixSum)
        {
            if (!(Total > 0)) throw new InvalidOperationException("All priorities are 0");

            prefixSum = Math.Max(prefixSum, 0);
            int node = 1;
            while (node < leaves)
            {
                int left = 2 * node;
                if (prefixSum < nodes[left] || nodes[left + 1] <= 0)
                {
                    node = left;
                }
                else
                {
                    prefixSum -= nodes[left];
                    node = left + 1;
                }
            }

            return node - leaves;
        }

        private void CheckIndex(int index)
        {
            if (index < 0 || index >= Capacity) throw new ArgumentOutOfRangeException(nameof(index), index, "Outside the tree");
        }
    }
}
