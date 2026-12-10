namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Decodes a sequence one position at a time. A transformer keeps the keys and values of the positions it has seen
    /// (a key-value cache) and a recurrent network its state, so every position costs one step instead of a propagation
    /// of the whole sequence. The outputs equal those of propagating the sequence up to that position, without dropout.
    /// A session reads the weights of its network as they are; it is not meant to be used while the network trains, and,
    /// like Propagate, it replaces what the network kept for Backpropagate
    /// </summary>
    public interface IDecodingSession
    {
        /// <summary>
        /// Positions decoded so far
        /// </summary>
        int Length { get; }

        /// <summary>
        /// Longest sequence the session can decode
        /// </summary>
        int MaxLength { get; }

        /// <summary>
        /// Appends the input vector of the next position and returns its output vector
        /// </summary>
        Quad[] Next(Quad[] input);
    }

    /// <summary>
    /// A sequence network that can decode one position at a time; see <see cref="IDecodingSession"/>
    /// </summary>
    public interface IIncrementalDecoder
    {
        /// <summary>
        /// True when the output of every position depends only on the positions up to it: a transformer with a causal
        /// mask, or a recurrent network that reads forward
        /// </summary>
        bool CanDecodeIncrementally { get; }

        /// <summary>
        /// Starts decoding an empty sequence. Throws <see cref="System.InvalidOperationException"/> when
        /// <see cref="CanDecodeIncrementally"/> is false
        /// </summary>
        IDecodingSession BeginDecoding();
    }
}
