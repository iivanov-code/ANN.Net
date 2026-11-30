using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A variational autoencoder made of two vector networks: the encoder gives 2 · d values, the means and then the
    /// log-variances of the d latent values, and the decoder turns d latent values into the output
    /// </summary>
    public class VariationalAutoencoderSettings
    {
        /// <summary>
        /// Gives the means and the log-variances of the latent values; its outputs should be unbounded, for example
        /// with the identity activation
        /// </summary>
        public IVectorNetwork Encoder { get; set; }

        /// <summary>
        /// Takes the latent values; the number of latent values is its input size
        /// </summary>
        public IVectorNetwork Decoder { get; set; }

        /// <summary>
        /// Weight of the Kullback-Leibler divergence, see <see cref="IVariationalAutoencoder.Beta"/>
        /// </summary>
        public float Beta { get; set; } = 1;

        /// <summary>
        /// Loss of the reconstruction: <see cref="LossFunctionTypes.BinaryCrossEntropy"/> for values between 0 and 1
        /// with a sigmoid decoder output, <see cref="LossFunctionTypes.MeanSquared"/> for other values
        /// </summary>
        public LossFunctionTypes LossType { get; set; } = LossFunctionTypes.BinaryCrossEntropy;

        public LossOptions LossOptions { get; set; }

        /// <summary>
        /// Seed of the noise of the sampler; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
