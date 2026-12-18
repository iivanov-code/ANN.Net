using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;
using ANN.Net.Optimizers;

namespace ANN.Net.Matrix
{
    /// <summary>
    /// Freezing and LoRA. The tensors are named "layers.i.weights" and "layers.i.biases"; the last layer is the output
    /// layer
    /// </summary>
    internal sealed partial class MatrixNetwork : ILoraNetwork
    {
        private LoraSettings lora;

        /// <summary>
        /// Every trainable tensor and dropout, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = Replicate(context);
            return context;
        }

        public IReadOnlyList<INetworkTensor> Tensors => NetworkTensor.From(EnumerateTensors());

        public LoraSettings Lora => lora?.Clone();

        /// <summary>
        /// The hidden layers for <see cref="LoraTargets.Dense"/>, the output layer for <see cref="LoraTargets.Head"/>
        /// </summary>
        internal IEnumerable<ILoraTarget> LoraTargetsOf(LoraTargets targets)
        {
            for (int l = 0; l < Layers.Count; l++)
            {
                LoraTargets kind = l == Layers.Count - 1 ? LoraTargets.Head : LoraTargets.Dense;
                if ((targets & kind) != 0) yield return Layers[l];
            }
        }

        public void ApplyLora(LoraSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            LoraOperations.Apply(this, lora, settings, LoraTargetsOf(settings.Targets).ToList(), mode, Optimizers);
            lora = settings.Clone();
            trainer = null;
        }

        public void MergeLora() => RemoveLora(merge: true);

        public void RemoveLora() => RemoveLora(merge: false);

        private void RemoveLora(bool merge)
        {
            LoraOperations.Remove(LoraTargetsOf(LoraTargets.All), Optimizers, merge);
            lora = null;
            trainer = null;
        }
    }
}
