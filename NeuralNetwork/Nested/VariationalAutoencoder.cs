using System;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Nested
{
    /// <summary>
    /// Nested network of three nodes: the encoder (node 1) reads the input, the sampler (node 2) the encoder, and the
    /// decoder (node 3) the sampler; the decoder gives the output. The sampler weighs KL with β / n, n the number of
    /// outputs, so that it matches losses that take the mean over the outputs
    /// </summary>
    internal sealed class VariationalAutoencoder : NestedNetwork, IVariationalAutoencoder
    {
        internal const uint EncoderNode = 1, SamplerNode = 2, DecoderNode = 3;

        private readonly LatentSampler sampler;
        private float beta;

        private VariationalAutoencoder(NestedNetwork network, float beta)
            : base(network)
        {
            if (Nodes.Count != 3 || !Nodes.TryGetValue(SamplerNode, out IVectorNetwork node) || node is not LatentSampler latent
                || !Nodes.ContainsKey(EncoderNode) || !Nodes.ContainsKey(DecoderNode) || OutputIds.Count != 1 || OutputIds[0] != DecoderNode)
                throw new ArgumentException("A variational autoencoder is an encoder, a sampler and a decoder", nameof(network));

            sampler = latent;
            Encoder = Nodes[EncoderNode];
            Decoder = Nodes[DecoderNode];
            Beta = beta;
        }

        public int LatentSize => sampler.LatentSize;

        public IVectorNetwork Encoder { get; }

        public ILatentSampler Sampler => sampler;

        public IVectorNetwork Decoder { get; }

        public float Beta
        {
            get => beta;
            set
            {
                if (!float.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(nameof(value), "β must be finite and not negative");
                beta = value;
                sampler.KullbackLeiblerWeight = value / OutputSize;
            }
        }

        public static VariationalAutoencoder Build(VariationalAutoencoderSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Encoder == null || settings.Decoder == null)
                throw new ArgumentException("An encoder and a decoder are required", nameof(settings));
            if (!float.IsFinite(settings.Beta) || settings.Beta < 0)
                throw new ArgumentException("β must be finite and not negative", nameof(settings));

            int latentSize = settings.Decoder.InputSize;
            if (settings.Encoder.OutputSize != 2 * latentSize)
            {
                throw new ArgumentException(
                    $"The decoder takes {latentSize} latent values, so the encoder must give {2 * latentSize}: their means and log-variances, but it gives {settings.Encoder.OutputSize}",
                    nameof(settings));
            }

            var sampler = new LatentSampler(latentSize, 0, settings.Seed);
            NestedNetwork network = Build(new NestedNetworkSettings
            {
                InputSize = settings.Encoder.InputSize,
                Nodes =
                {
                    new NestedNode(EncoderNode, settings.Encoder, NestedNetworkSettings.InputNode),
                    new NestedNode(SamplerNode, sampler, EncoderNode),
                    new NestedNode(DecoderNode, settings.Decoder, SamplerNode),
                },
                Outputs = { DecoderNode },
                LossType = settings.LossType,
                LossOptions = settings.LossOptions,
            });

            return new VariationalAutoencoder(network, settings.Beta);
        }

        /// <summary>
        /// A loaded nested network with the structure of a variational autoencoder
        /// </summary>
        internal static VariationalAutoencoder FromNested(NestedNetwork network, float beta) => new VariationalAutoencoder(network, beta);

        public Quad Train(params Quad[] input)
        {
            if (InputSize != OutputSize)
                throw new InvalidOperationException($"The input ({InputSize} values) cannot be the target of the output ({OutputSize} values); use Propagate and Backpropagate");

            Propagate(input);
            Quad reconstruction = Backpropagate(input);
            return reconstruction + (Quad)(beta * (double)sampler.LastKullbackLeibler / OutputSize);
        }

        public (Quad[] Mean, Quad[] LogVariance) Encode(params Quad[] input)
        {
            Quad[] statistics = Encoder.Propagate(input);
            return (statistics.Take(LatentSize).ToArray(), statistics.Skip(LatentSize).Take(LatentSize).ToArray());
        }

        public Quad[] Decode(params Quad[] latent)
        {
            return (Quad[])Decoder.Propagate(latent).Clone();
        }

        public Quad[] Reconstruct(params Quad[] input)
        {
            bool sampling = sampler.Sampling;
            sampler.Sampling = false;
            try
            {
                return Propagate(input);
            }
            finally
            {
                sampler.Sampling = sampling;
            }
        }

        public Quad[] Generate()
        {
            return Decode(sampler.StandardNormal(LatentSize));
        }
    }
}
