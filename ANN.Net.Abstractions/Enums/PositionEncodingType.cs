namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a transformer knows where a token is in the sequence
    /// </summary>
    public enum PositionEncodingType
    {
        /// <summary>
        /// Fixed sines and cosines added to the inputs of the first block ("Attention Is All You Need")
        /// </summary>
        Sinusoidal = 0,

        /// <summary>
        /// Rotary position embedding (RoPE, as in LLaMA): every query and key is rotated by an angle that grows with its
        /// position, so their dot product depends on the distance between them. Dimensions i and i + d/2 of a head form
        /// one rotated pair
        /// </summary>
        Rotary = 1,

        /// <summary>
        /// Attention with linear biases (ALiBi): every score is lowered by the distance between the positions times a
        /// slope of the head (2^(-8k/h) for head k of h); it extrapolates to longer sequences than it was trained on
        /// </summary>
        ALiBi = 2,

        /// <summary>
        /// A learned bias per head and per bucket of relative distance added to every score (T5): small distances have
        /// a bucket each, larger ones share logarithmically wider buckets up to the maximum distance
        /// </summary>
        RelativeBias = 3,

        /// <summary>
        /// No position information: the network sees the tokens as a set, or only through a causal mask
        /// </summary>
        None = 4
    }
}
