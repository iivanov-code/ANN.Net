namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How the decoder of a U-Net merges the saved features of the encoder level of its resolution
    /// </summary>
    public enum UNetSkipMerge
    {
        /// <summary>
        /// Concatenation of the channels, as in U-Net
        /// </summary>
        Concatenate = 0,

        /// <summary>
        /// Elementwise addition, as in LinkNet and feature pyramid networks: fewer channels and weights
        /// </summary>
        Add = 1
    }
}
