namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Variational autoencoder (Kingma and Welling 2014) built by <c>NetworkFactory.BuildVariationalAutoencoder</c>: a
    /// nested network of an encoder, an <see cref="ILatentSampler"/> and a decoder. <see cref="INetwork.Propagate"/>
    /// reconstructs the input through a random latent vector and <see cref="INetwork.Backpropagate"/> trains towards
    /// the targets, which are the inputs for a plain autoencoder (see <see cref="Train"/>) and the clean inputs for a
    /// denoising one. Training minimises the reconstruction loss + β · KL / n, n the number of outputs: the loss
    /// functions marked "mean" divide by n as well, so with them and β = 1 that is the negative evidence lower bound
    /// of the paper divided by n
    /// </summary>
    public interface IVariationalAutoencoder : INestedNetwork
    {
        int LatentSize { get; }

        IVectorNetwork Encoder { get; }

        ILatentSampler Sampler { get; }

        IVectorNetwork Decoder { get; }

        /// <summary>
        /// Weight β of the Kullback-Leibler divergence: 1 for a plain VAE, more for a β-VAE whose latent values are more
        /// independent, less for sharper reconstructions
        /// </summary>
        float Beta { get; set; }

        /// <summary>
        /// One training step on an input that is its own target; returns the loss before the step, the reconstruction
        /// loss + β · KL / n
        /// </summary>
        Quad Train(params Quad[] input);

        /// <summary>
        /// Means and log-variances of the latent values of an input
        /// </summary>
        (Quad[] Mean, Quad[] LogVariance) Encode(params Quad[] input);

        /// <summary>
        /// Output of the decoder for a latent vector
        /// </summary>
        Quad[] Decode(params Quad[] latent);

        /// <summary>
        /// The input decoded from its most likely latent values, without noise
        /// </summary>
        Quad[] Reconstruct(params Quad[] input);

        /// <summary>
        /// A new output decoded from a latent vector drawn from N(0, 1)
        /// </summary>
        Quad[] Generate();
    }
}
