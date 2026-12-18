using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// File contents of the adapters of a network without its base weights
    /// </summary>
    internal sealed class AdapterDocument
    {
        public string Format { get; set; }

        public int Version { get; set; }

        public LoraSettings Lora { get; set; }

        public AdapterSettings Adapters { get; set; }

        /// <summary>
        /// Every tensor of the adapters by its name in the network
        /// </summary>
        public List<AdapterTensorDocument> Tensors { get; set; } = new List<AdapterTensorDocument>();
    }

    internal sealed class AdapterTensorDocument
    {
        public string Name { get; set; }

        public ParametersDocument Parameters { get; set; }
    }
}
