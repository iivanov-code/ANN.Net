using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Experts;

namespace ANN.Net.Serialization
{
    internal sealed class MixtureOfExpertsDocument
    {
        public NetworkDocument Gate { get; set; }

        public List<NetworkDocument> Experts { get; set; } = new List<NetworkDocument>();

        public int ExpertsPerInput { get; set; }

        public float LoadBalancingWeight { get; set; }

        /// <summary>
        /// Running shares of the experts that the load balancing loss uses, so training continues where it stopped
        /// </summary>
        public double[] RunningShares { get; set; }

        public LossFunctionTypes LossType { get; set; }

        public LossOptions LossOptions { get; set; }
    }

    /// <summary>
    /// A mixture of experts keeps the document of its gate and of every expert, as a nested network keeps its nodes
    /// </summary>
    internal static class MixtureOfExpertsSerializer
    {
        public static MixtureOfExpertsDocument ToDocument(MixtureOfExpertsNetwork network)
        {
            return new MixtureOfExpertsDocument
            {
                Gate = Saved(network.Gate, "gate"),
                Experts = network.Experts.Select((x, i) => Saved(x, $"expert {i}")).ToList(),
                ExpertsPerInput = network.ExpertsPerInput,
                LoadBalancingWeight = network.LoadBalancingWeight,
                RunningShares = network.RunningShares.ToArray(),
                LossType = network.LossType,
                LossOptions = network.LossOptions
            };
        }

        private static NetworkDocument Saved(IVectorNetwork network, string name)
        {
            return network is INetwork saved
                ? NetworkSerializer.ToDocument(saved)
                : throw new NotSupportedException($"The {name} is a {network.GetType().Name}, which cannot be saved (transformers cannot be saved yet)");
        }

        public static MixtureOfExpertsNetwork FromDocument(MixtureOfExpertsDocument document, Func<NetworkDocument, INetwork> load)
        {
            if (document?.Gate == null || document.Experts == null) throw new InvalidDataException("The mixture of experts has no gate or experts");

            var settings = new MixtureOfExpertsSettings
            {
                Gate = Loaded(document.Gate, load, "gate"),
                ExpertsPerInput = document.ExpertsPerInput,
                LoadBalancingWeight = document.LoadBalancingWeight,
                LossType = document.LossType,
                LossOptions = document.LossOptions
            };
            for (int i = 0; i < document.Experts.Count; i++) settings.Experts.Add(Loaded(document.Experts[i], load, $"expert {i}"));

            try
            {
                return MixtureOfExpertsNetwork.Restore(settings, document.RunningShares);
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid mixture of experts: {exception.Message}", exception);
            }
        }

        private static IVectorNetwork Loaded(NetworkDocument document, Func<NetworkDocument, INetwork> load, string name)
        {
            if (document == null) throw new InvalidDataException($"The {name} of the mixture of experts is missing");
            return load(document) as IVectorNetwork ?? throw new InvalidDataException($"The {name} cannot be part of a mixture of experts");
        }
    }
}
