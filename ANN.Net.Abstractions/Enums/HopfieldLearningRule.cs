namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a classic Hopfield network stores a pattern in its weights
    /// </summary>
    public enum HopfieldLearningRule
    {
        /// <summary>
        /// Hebb's rule: W += p pᵀ / N. Recall breaks down beyond about 0.14 N random patterns
        /// </summary>
        Hebbian = 0,

        /// <summary>
        /// Storkey's rule (1997): Hebb's rule minus the local fields the pattern meets, so new patterns disturb the stored
        /// ones less and more of them fit
        /// </summary>
        Storkey = 1,
    }

    /// <summary>
    /// How a classic Hopfield network updates its units during recall
    /// </summary>
    public enum HopfieldUpdate
    {
        /// <summary>
        /// One unit at a time, in a random order every sweep; the energy never rises, so recall always settles
        /// </summary>
        Asynchronous = 0,

        /// <summary>
        /// All units at once from the previous state; faster, but it can swing between two states without settling
        /// </summary>
        Synchronous = 1,
    }
}
