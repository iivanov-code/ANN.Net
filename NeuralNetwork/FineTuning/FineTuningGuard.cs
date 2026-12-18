using System;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// Compacting and exporting read the base weights of a network, so they refuse networks whose adapters are not part
    /// of them
    /// </summary>
    internal static class FineTuningGuard
    {
        public static void RequireNoAdapters(object network)
        {
            switch (network)
            {
                case ILoraNetwork { Lora: not null }:
                    throw new InvalidOperationException("The network has LoRA adapters; merge them into its weights with MergeLora first");
                case IAdapterNetwork { Adapters: not null }:
                    throw new NotSupportedException("Networks with bottleneck adapters cannot be compacted or exported; remove the adapters first");
                case INestedNetwork nested:
                    foreach (IVectorNetwork node in nested.Nodes.Values) RequireNoAdapters(node is Nested.SequenceVectorNetwork sequence ? sequence.Network : node);
                    break;
                case Experts.MixtureOfExpertsNetwork mixture:
                    RequireNoAdapters(mixture.Gate);
                    foreach (IVectorNetwork expert in mixture.Experts) RequireNoAdapters(expert);
                    break;
            }
        }
    }
}
