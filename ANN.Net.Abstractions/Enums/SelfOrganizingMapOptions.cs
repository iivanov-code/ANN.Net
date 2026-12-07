namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Layout of the nodes of a self-organizing map
    /// </summary>
    public enum SomTopology
    {
        /// <summary>
        /// A square grid: every inner node has 4 neighbours
        /// </summary>
        Rectangular = 0,

        /// <summary>
        /// Every other row shifted by half a node: every inner node has 6 neighbours at the same distance, which keeps
        /// shapes rounder
        /// </summary>
        Hexagonal = 1,
    }

    /// <summary>
    /// How strongly a node moves with the best-matching unit at grid distance d and radius σ
    /// </summary>
    public enum SomNeighborhood
    {
        /// <summary>
        /// e^(-d² / 2σ²)
        /// </summary>
        Gaussian = 0,

        /// <summary>
        /// 1 within the radius, 0 beyond
        /// </summary>
        Bubble = 1,
    }

    /// <summary>
    /// How the learning rate and the radius go from their first to their last value over training
    /// </summary>
    public enum SomDecay
    {
        Exponential = 0,

        Linear = 1,
    }

    /// <summary>
    /// Starting prototypes of a self-organizing map
    /// </summary>
    public enum SomInitialization
    {
        /// <summary>
        /// Uniformly random within the range of every input of the data
        /// </summary>
        Random = 0,

        /// <summary>
        /// Spread over the plane of the data's two main directions (principal components) around its mean, so the map
        /// starts out ordered and needs less training
        /// </summary>
        Linear = 1,
    }
}
