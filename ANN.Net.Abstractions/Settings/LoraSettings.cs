using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Low-rank adaptation (LoRA): every targeted weight matrix W computes x W + (α / r) dropout(x) A B, with A of
    /// inputs x <see cref="Rank"/> drawn at random and B of <see cref="Rank"/> x outputs starting at zero. The base
    /// weights are frozen; only A and B train. The adapters can be merged into the base weights afterwards
    /// </summary>
    public sealed class LoraSettings
    {
        /// <summary>
        /// Rank r of the update, at least 1
        /// </summary>
        public int Rank { get; set; } = 8;

        /// <summary>
        /// Scale α of the update, which is multiplied by α / r
        /// </summary>
        public float Alpha { get; set; } = 16;

        /// <summary>
        /// Dropout rate in [0, 1) on the inputs of the low-rank path in training mode
        /// </summary>
        public float Dropout { get; set; }

        /// <summary>
        /// The weight matrices to adapt
        /// </summary>
        public LoraTargets Targets { get; set; } = LoraTargets.Query | LoraTargets.Value;

        /// <summary>
        /// How the matrices A are drawn
        /// </summary>
        public LoraInitialization Initialization { get; set; } = LoraInitialization.Kaiming;

        /// <summary>
        /// Seed of the random matrices A and of the dropout; null draws from the shared random numbers
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Learning rate of the adapter matrices; null takes the learning rate of the weights each one adapts
        /// </summary>
        public float? LearningRate { get; set; }

        /// <summary>
        /// The update scale α / r
        /// </summary>
        public float Scale => Alpha / Rank;

        public LoraSettings Clone() => (LoraSettings)MemberwiseClone();
    }

    /// <summary>
    /// Bottleneck adapters (Houlsby et al.): after a sub-layer of a transformer block its output h becomes
    /// h + f(h W_down + b_down) W_up + b_up with W_up and b_up starting at zero, so the network starts out unchanged.
    /// The rest of the network is frozen; only the adapters train
    /// </summary>
    public sealed class AdapterSettings
    {
        /// <summary>
        /// Width of the bottleneck, at least 1
        /// </summary>
        public int BottleneckDimension { get; set; } = 16;

        /// <summary>
        /// Nonlinearity f of the bottleneck
        /// </summary>
        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        /// <summary>
        /// Adapter on the output of every attention sub-layer (self- and cross-attention)
        /// </summary>
        public bool AfterAttention { get; set; } = true;

        /// <summary>
        /// Adapter on the output of every feed-forward sub-layer
        /// </summary>
        public bool AfterFeedForward { get; set; } = true;

        /// <summary>
        /// Seed of the down-projections; null draws from the shared random numbers
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Learning rate of the adapters; null takes the learning rate of the network's output projection
        /// </summary>
        public float? LearningRate { get; set; }

        public AdapterSettings Clone() => (AdapterSettings)MemberwiseClone();
    }
}
