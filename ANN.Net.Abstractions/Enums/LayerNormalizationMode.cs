namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// What a layer normalization of a convolutional network normalizes over
    /// </summary>
    public enum LayerNormalizationMode
    {
        /// <summary>
        /// Every position (frame, row and column) on its own, over its channels, as the LayerNorm of ConvNeXt
        /// ("channels first"): the values of one position are a token, normalized as a transformer normalizes it. The
        /// scale and shift are one per channel
        /// </summary>
        Channels = 0,

        /// <summary>
        /// Every sample over all its values, channels x depth x height x width, as PyTorch's
        /// <c>nn.LayerNorm([C, H, W])</c>: the scale and shift are one per value. Group normalization with one group
        /// normalizes over the same values with one scale and shift per channel
        /// </summary>
        AllFeatures = 1
    }
}
