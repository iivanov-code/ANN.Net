using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Nested;

namespace ANN.Net.Serialization
{
    internal sealed class NestedDocument
    {
        public int InputSize { get; set; }

        public LossFunctionTypes LossType { get; set; }

        public LossOptions LossOptions { get; set; }

        public List<NestedNodeDocument> Nodes { get; set; } = new List<NestedNodeDocument>();

        public List<uint> Outputs { get; set; } = new List<uint>();

        /// <summary>
        /// β of a variational autoencoder (<c>NetworkFactory.BuildVariationalAutoencoder</c>), which loads as one again;
        /// absent for other nested networks
        /// </summary>
        public float? VariationalBeta { get; set; }
    }

    /// <summary>
    /// A latent sampler, which has no weights; a loaded sampler draws new random numbers
    /// </summary>
    internal sealed class LatentSamplerDocument
    {
        public int LatentSize { get; set; }

        public float KullbackLeiblerWeight { get; set; }
    }

    internal sealed class NestedNodeDocument
    {
        public uint Id { get; set; }

        public List<uint> Inputs { get; set; }

        public NodeCombination Combination { get; set; }

        /// <summary>
        /// The network inside the node, as it would be saved on its own
        /// </summary>
        public NetworkDocument Network { get; set; }

        /// <summary>
        /// Set instead of <see cref="Network"/> for a node that holds a latent sampler
        /// </summary>
        public LatentSamplerDocument Sampler { get; set; }
    }

    /// <summary>
    /// Nested networks keep the document of the network of every node, so they nest in the file as they do in memory
    /// </summary>
    internal static class NestedSerializer
    {
        public static NestedDocument ToDocument(NestedNetwork network)
        {
            return new NestedDocument
            {
                InputSize = network.InputSize,
                LossType = network.LossType,
                LossOptions = network.LossOptions,
                Outputs = network.OutputIds.ToList(),
                VariationalBeta = (network as VariationalAutoencoder)?.Beta,
                Nodes = network.NodeList.Select(node => new NestedNodeDocument
                {
                    Id = node.Id,
                    Inputs = node.Inputs.ToList(),
                    Combination = node.Combination,
                    Sampler = node.Network is LatentSampler sampler
                        ? new LatentSamplerDocument { LatentSize = sampler.LatentSize, KullbackLeiblerWeight = sampler.KullbackLeiblerWeight }
                        : null,
                    Network = node.Network switch
                    {
                        LatentSampler => null,
                        INetwork inner => NetworkSerializer.ToDocument(inner),
                        _ => throw new NotSupportedException($"Node {node.Id} holds a {node.Network.GetType().Name}, which cannot be saved (transformers cannot be saved yet)")
                    }
                }).ToList()
            };
        }

        public static NestedNetwork FromDocument(NestedDocument document, Func<NetworkDocument, INetwork> load)
        {
            if (document?.Nodes == null || document.Outputs == null) throw new InvalidDataException("The nested network has no nodes");

            var settings = new NestedNetworkSettings { InputSize = document.InputSize, LossType = document.LossType, LossOptions = document.LossOptions, Outputs = document.Outputs };
            foreach (NestedNodeDocument node in document.Nodes)
            {
                if (node == null) throw new InvalidDataException("A node of the nested network is missing");
                IVectorNetwork network;
                if (node.Sampler != null)
                {
                    if (node.Sampler.LatentSize < 1 || !float.IsFinite(node.Sampler.KullbackLeiblerWeight) || node.Sampler.KullbackLeiblerWeight < 0)
                        throw new InvalidDataException($"The latent sampler of node {node.Id} is invalid");
                    network = new LatentSampler(node.Sampler.LatentSize, node.Sampler.KullbackLeiblerWeight, seed: null);
                }
                else if (node.Network == null)
                {
                    throw new InvalidDataException("A node of the nested network has no network");
                }
                else if (load(node.Network) is IVectorNetwork loaded)
                {
                    network = loaded;
                }
                else
                {
                    throw new InvalidDataException($"The network of node {node.Id} cannot be inside a nested network");
                }

                settings.Nodes.Add(new NestedNode { Id = node.Id, Network = network, Inputs = node.Inputs ?? new List<uint>(), Combination = node.Combination });
            }

            try
            {
                NestedNetwork network = NestedNetwork.Build(settings);
                return document.VariationalBeta is float beta ? VariationalAutoencoder.FromNested(network, beta) : network;
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid nested network: {exception.Message}", exception);
            }
        }
    }
}
