namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// The normalization after every convolution of a U-Net
    /// </summary>
    public enum UNetNormalization
    {
        /// <summary>
        /// No normalization: the convolutions apply the activation themselves
        /// </summary>
        None = 0,

        /// <summary>
        /// Batch normalization, as in most segmentation U-Nets
        /// </summary>
        Batch = 1,

        /// <summary>
        /// Group normalization, as in the U-Nets of diffusion models; it uses no statistics of other samples
        /// </summary>
        Group = 2
    }
}
