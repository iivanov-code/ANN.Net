namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How the initial weights are drawn
    /// </summary>
    public enum WeightInitType
    {
        /// <summary>
        /// Glorot (Xavier) uniform: U(-a, a) with a = sqrt(6 / (fan-in + fan-out)); suits tanh and sigmoid layers
        /// </summary>
        Xavier = 0,

        Random = 1,

        /// <summary>
        /// He (Kaiming) uniform: U(-a, a) with a = sqrt(6 / fan-in), which keeps the variance of the signal from layer to
        /// layer through ReLU-like activations (ReLU, leaky ReLU, GELU, Swish), so deep ReLU networks start training
        /// where Xavier weights shrink the signal
        /// </summary>
        He = 2
    }
}
