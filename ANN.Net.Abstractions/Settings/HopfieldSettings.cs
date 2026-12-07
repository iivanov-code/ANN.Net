using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A classic Hopfield network (Hopfield 1982): <see cref="Size"/> units of value -1 or 1, every one connected to
    /// every other by a symmetric weight and none to itself
    /// </summary>
    public class HopfieldNetworkSettings
    {
        public int Size { get; set; }

        public HopfieldLearningRule LearningRule { get; set; } = HopfieldLearningRule.Hebbian;

        public HopfieldUpdate Update { get; set; } = HopfieldUpdate.Asynchronous;

        /// <summary>
        /// Most sweeps over all units in one recall, if it has not settled before
        /// </summary>
        public int MaxSweeps { get; set; } = 100;

        /// <summary>
        /// Seed of the order in which asynchronous recall visits the units; random when null
        /// </summary>
        public int? Seed { get; set; }
    }

    /// <summary>
    /// A modern Hopfield network (dense associative memory, Ramsauer et al. 2020): stored patterns of
    /// <see cref="PatternSize"/> real values, retrieved with ξ ← Xᵀ softmax(β X ξ)
    /// </summary>
    public class ModernHopfieldNetworkSettings
    {
        public int PatternSize { get; set; }

        /// <summary>
        /// Inverse temperature β: large values retrieve single patterns, small ones blend similar patterns
        /// </summary>
        public float Beta { get; set; } = 1;
    }

    /// <summary>
    /// A trainable Hopfield layer (Ramsauer et al. 2020): <see cref="MemorySize"/> stored patterns that learn by
    /// backpropagation. The output is the retrieval Vᵀ softmax(β X ξ) of the input ξ, with V = X (the output is a
    /// retrieved pattern) or, with an <see cref="OutputSize"/>, separate learned values for every stored pattern
    /// </summary>
    public class HopfieldLayerSettings
    {
        public int InputSize { get; set; }

        /// <summary>
        /// Number of stored patterns
        /// </summary>
        public int MemorySize { get; set; }

        /// <summary>
        /// 0: the output is a retrieved pattern of <see cref="InputSize"/> values. Otherwise every stored pattern has its
        /// own learned value vector of this size, and the output is their attention-weighted mix
        /// </summary>
        public int OutputSize { get; set; }

        public float Beta { get; set; } = 1;

        /// <summary>
        /// Standard deviation of the random starting patterns and values
        /// </summary>
        public float InitialScale { get; set; } = 0.5f;

        public OptimizerTypes OptimizerType { get; set; } = OptimizerTypes.Normal;

        public LossFunctionTypes LossType { get; set; } = LossFunctionTypes.Squared;

        public LossOptions LossOptions { get; set; }

        /// <summary>
        /// Seed of the starting patterns; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
