using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Freezing and LoRA. The tensors are named "layers.i.k" by the index i of the layer (the dense output layer is
    /// the last one) and k of the tensor in the layer; dense layers name theirs "layers.i.weights" and "layers.i.biases".
    /// A frozen batch normalization layer normalizes with its running averages, which stop changing, also in training
    /// mode (the "eval mode" of frozen batch normalization in PyTorch fine-tuning). LoRA adapts the dense layers;
    /// convolution kernels are not adapted
    /// </summary>
    internal sealed partial class ConvolutionalNetwork : ILoraNetwork
    {
        private LoraSettings lora;

        /// <summary>
        /// Every trainable tensor and dropout, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new ConvolutionalNetwork(this, context);
            return context;
        }

        public IReadOnlyList<INetworkTensor> Tensors => NetworkTensor.From(EnumerateTensors());

        public LoraSettings Lora => lora?.Clone();

        /// <summary>
        /// The dense layers <paramref name="targets"/> selects: the last layer, when it is dense, is the head
        /// </summary>
        internal IEnumerable<ILoraTarget> LoraTargetsOf(LoraTargets targets)
        {
            for (int l = 0; l < Layers.Count; l++)
            {
                if (Layers[l] is not DenseLayer dense) continue;

                LoraTargets kind = l == Layers.Count - 1 ? LoraTargets.Head : LoraTargets.Dense;
                if ((targets & kind) != 0) yield return dense;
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
