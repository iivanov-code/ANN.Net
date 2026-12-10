namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How an upsampling layer fills the positions between the input values
    /// </summary>
    public enum UpsamplingMode
    {
        /// <summary>
        /// Every input value is repeated over its block of scale x scale outputs
        /// </summary>
        Nearest = 0,

        /// <summary>
        /// Every output mixes the four nearest input values by distance, with pixel centers aligned as in PyTorch's
        /// bilinear mode with align_corners=False
        /// </summary>
        Bilinear = 1
    }
}
