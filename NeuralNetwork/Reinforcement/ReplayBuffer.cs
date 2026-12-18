using System;
using System.Collections.Generic;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Experience replay: a ring buffer that keeps the last <see cref="Capacity"/> items (the oldest is overwritten
    /// first) and draws uniform random batches from them, with replacement, from seeded random numbers
    /// </summary>
    public sealed class ReplayBuffer<T>
    {
        private readonly T[] items;
        private readonly Random random;
        private int next;

        /// <param name="seed">Seed of the sampling; null draws one</param>
        public ReplayBuffer(int capacity, int? seed = null)
        {
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Must be greater than 0");
            items = new T[capacity];
            random = seed.HasValue ? new Random(seed.Value) : new Random(Utils.NetworkUtils.Rand.Next());
        }

        public int Capacity => items.Length;

        public int Count { get; private set; }

        /// <summary>
        /// Item at a position of the buffer, 0 to <see cref="Count"/> - 1; positions are reused when the buffer wraps
        /// </summary>
        public T this[int index]
        {
            get
            {
                if (index < 0 || index >= Count) throw new ArgumentOutOfRangeException(nameof(index), index, "Outside the buffer");
                return items[index];
            }
        }

        /// <summary>
        /// Stores an item, overwriting the oldest when the buffer is full; returns its position
        /// </summary>
        public int Add(T item)
        {
            int index = next;
            items[index] = item;
            next = (next + 1) % items.Length;
            Count = Math.Min(Count + 1, items.Length);
            return index;
        }

        public void AddRange(IEnumerable<T> collection)
        {
            ArgumentNullException.ThrowIfNull(collection);
            foreach (T item in collection) Add(item);
        }

        /// <summary>
        /// <paramref name="batchSize"/> items drawn uniformly, with replacement
        /// </summary>
        public IReadOnlyList<T> Sample(int batchSize)
        {
            if (batchSize < 1) throw new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "Must be greater than 0");
            if (Count == 0) throw new InvalidOperationException("The buffer is empty");

            var batch = new T[batchSize];
            for (int i = 0; i < batchSize; i++) batch[i] = items[random.Next(Count)];
            return batch;
        }

        public void Clear()
        {
            Array.Clear(items);
            Count = 0;
            next = 0;
        }
    }
}
