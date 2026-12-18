namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// The distribution the latent vectors of a generator are drawn from
    /// </summary>
    public enum LatentDistribution
    {
        /// <summary>
        /// Every value from the standard normal distribution N(0, 1)
        /// </summary>
        Normal = 0,

        /// <summary>
        /// Every value uniformly from [-1, 1]
        /// </summary>
        Uniform = 1
    }
}
