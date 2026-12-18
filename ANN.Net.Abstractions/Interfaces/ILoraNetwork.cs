using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A network whose weight matrices can be fine-tuned with low-rank adaptation (LoRA); see <see cref="LoraSettings"/>
    /// </summary>
    public interface ILoraNetwork : IFreezableNetwork
    {
        /// <summary>
        /// The settings of the LoRA adapters the network has, or null
        /// </summary>
        LoraSettings Lora { get; }

        /// <summary>
        /// Adds a LoRA adapter to every weight matrix <see cref="LoraSettings.Targets"/> selects and freezes every other
        /// tensor. The adapters' tensors are named after the matrix they adapt with ".loraA" and ".loraB" added. The
        /// network computes exactly what it computed before until the adapters train. Throws when the network already
        /// has adapters or the targets select no matrix
        /// </summary>
        void ApplyLora(LoraSettings settings);

        /// <summary>
        /// Adds every adapter's update (α / r) A B to the weights it adapts and removes the adapters, so the network is an
        /// ordinary network again, which compacts and exports like any other. Frozen tensors stay frozen
        /// </summary>
        void MergeLora();

        /// <summary>
        /// Removes the adapters without merging them: the network computes what the base network computed
        /// </summary>
        void RemoveLora();
    }

    /// <summary>
    /// A transformer that can be fine-tuned with bottleneck adapters; see <see cref="AdapterSettings"/>
    /// </summary>
    public interface IAdapterNetwork : IFreezableNetwork
    {
        /// <summary>
        /// The settings of the bottleneck adapters the network has, or null
        /// </summary>
        AdapterSettings Adapters { get; }

        /// <summary>
        /// Inserts bottleneck adapters into every block and freezes every other tensor. Their tensors are named
        /// "blocks.i.attentionAdapter..." and "blocks.i.feedForwardAdapter..." (with "crossAttentionAdapter" in the
        /// decoder blocks of an encoder-decoder transformer). Throws when the network already has adapters
        /// </summary>
        void AddAdapters(AdapterSettings settings);

        /// <summary>
        /// Removes the bottleneck adapters
        /// </summary>
        void RemoveAdapters();
    }
}
