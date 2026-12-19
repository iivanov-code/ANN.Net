namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a U-Net doubles the resolution from one level to the next on its way up
    /// </summary>
    public enum UNetUpsampling
    {
        /// <summary>
        /// A 2 x 2 (x 2) transposed convolution with stride 2 to the channels of the level, as in the original U-Net
        /// </summary>
        TransposedConvolution = 0,

        /// <summary>
        /// Upsampling by 2 (<see cref="UpsamplingMode"/> of the settings) followed by a 3 x 3 (x 3) convolution to the
        /// channels of the level, which avoids the checkerboard patterns of transposed convolutions
        /// </summary>
        UpsampleConvolution = 1
    }
}
