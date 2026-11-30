namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// The middle of a variational autoencoder, built by <c>NetworkFactory.BuildLatentSampler</c>: takes the means μ and
    /// the log-variances ln σ² of the latent values from the encoder (2 · <see cref="LatentSize"/> values, the means
    /// first) and passes z = μ + σ · ε on, with ε drawn from N(0, 1) at every propagation. It has no weights. When the
    /// gradient comes back it also adds <see cref="KullbackLeiblerWeight"/> times the gradient of the
    /// Kullback-Leibler divergence KL = ½ Σ (μ² + σ² - ln σ² - 1) of N(μ, σ²) from N(0, 1), which keeps the latent
    /// values close to N(0, 1). Put it in a node of a nested network between an encoder and a decoder
    /// </summary>
    public interface ILatentSampler : IVectorNetwork
    {
        int LatentSize { get; }

        /// <summary>
        /// Weight of the Kullback-Leibler divergence in the loss the networks before the sampler learn from
        /// </summary>
        float KullbackLeiblerWeight { get; set; }

        /// <summary>
        /// When false, z = μ: the most likely latent values, without noise, to reconstruct inputs once training is over
        /// </summary>
        bool Sampling { get; set; }

        /// <summary>
        /// KL of the last propagation, before weighting
        /// </summary>
        Quad LastKullbackLeibler { get; }

        /// <summary>
        /// Values drawn from N(0, 1) with the sampler's random numbers, for example a latent vector to generate from
        /// </summary>
        Quad[] StandardNormal(int count);
    }
}
