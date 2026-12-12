using System;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Which positions a query position may attend to, for one propagation of a transformer. It replaces the causal mask
    /// of the settings; a window or sparse pattern of the settings still applies on top of it
    /// </summary>
    public sealed class AttentionMask
    {
        private readonly Func<int, int, bool> allows;

        private AttentionMask(Func<int, int, bool> allows, string description)
        {
            this.allows = allows;
            this.Description = description;
        }

        public string Description { get; }

        /// <summary>
        /// Whether position <paramref name="query"/> may attend to position <paramref name="key"/>
        /// </summary>
        public bool Allows(int query, int key) => this.allows(query, key);

        /// <summary>
        /// Every position attends to every position
        /// </summary>
        public static AttentionMask Full { get; } = new AttentionMask((_, _) => true, "full");

        /// <summary>
        /// Every position attends to itself and the positions before it
        /// </summary>
        public static AttentionMask Causal { get; } = new AttentionMask((q, k) => k <= q, "causal");

        /// <summary>
        /// Prefix language model (UniLM, T5 prefix-LM): the first <paramref name="prefixLength"/> positions (the prompt)
        /// attend to each other in both directions, and the positions after them attend causally
        /// </summary>
        public static AttentionMask Prefix(int prefixLength)
        {
            if (prefixLength < 0) throw new ArgumentOutOfRangeException(nameof(prefixLength), prefixLength, "Must not be negative");
            return new AttentionMask((q, k) => k <= q || k < prefixLength, $"prefix {prefixLength}");
        }

        /// <summary>
        /// Positions attend to those less than <paramref name="size"/> steps away, only to earlier ones when
        /// <paramref name="causal"/>
        /// </summary>
        public static AttentionMask SlidingWindow(int size, bool causal)
        {
            if (size < 1) throw new ArgumentOutOfRangeException(nameof(size), size, "Must be at least 1");
            return causal
                ? new AttentionMask((q, k) => k <= q && q - k < size, $"causal window {size}")
                : new AttentionMask((q, k) => Math.Abs(q - k) < size, $"window {size}");
        }

        /// <summary>
        /// allowed[query, key]; positions beyond the matrix are not allowed
        /// </summary>
        public static AttentionMask FromMatrix(bool[,] allowed)
        {
            ArgumentNullException.ThrowIfNull(allowed);
            var copy = (bool[,])allowed.Clone();
            return new AttentionMask((q, k) => q < copy.GetLength(0) && k < copy.GetLength(1) && copy[q, k], "matrix");
        }

        public static AttentionMask FromFunction(Func<int, int, bool> allows)
        {
            ArgumentNullException.ThrowIfNull(allows);
            return new AttentionMask(allows, "function");
        }

        /// <summary>
        /// Positions both masks allow
        /// </summary>
        public AttentionMask And(AttentionMask other)
        {
            ArgumentNullException.ThrowIfNull(other);
            return new AttentionMask((q, k) => this.allows(q, k) && other.allows(q, k), $"{this.Description} and {other.Description}");
        }

        public override string ToString() => this.Description;
    }
}
