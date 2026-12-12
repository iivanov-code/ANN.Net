namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How the attention weights are computed
    /// </summary>
    public enum AttentionAlgorithm
    {
        /// <summary>
        /// Exact soft-max attention that keeps every weight of the sequence for training: memory grows with the square
        /// of the length. The weights can be read after a propagation
        /// </summary>
        Standard = 0,

        /// <summary>
        /// Exact soft-max attention computed key by key with a running maximum and sum (as in FlashAttention), keeping
        /// one value per query and head instead of every weight; training recomputes the weights, so memory grows
        /// linearly with the length. The outputs equal those of <see cref="Standard"/> up to rounding
        /// </summary>
        MemoryEfficient = 1,

        /// <summary>
        /// Linear attention with positive random features (Performer, FAVOR+): exp(q·k) is approximated by φ(q)·φ(k), so
        /// time and memory grow linearly with the length, and decoding keeps a fixed-size state instead of every key.
        /// An approximation of soft-max attention that becomes closer with more features. It cannot use ALiBi,
        /// relative biases, windows, sparse patterns, attention masks other than causal, or attention dropout
        /// </summary>
        Linear = 2
    }
}
