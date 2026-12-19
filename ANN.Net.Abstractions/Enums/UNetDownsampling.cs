namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a U-Net halves the resolution from one level to the next
    /// </summary>
    public enum UNetDownsampling
    {
        /// <summary>
        /// 2 x 2 (x 2) max pooling with stride 2, as in the original U-Net
        /// </summary>
        MaxPooling = 0,

        /// <summary>
        /// A 3 x 3 (x 3) convolution with stride 2 that keeps the channels, followed by the normalization and activation
        /// </summary>
        StridedConvolution = 1
    }
}
