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
        Bilinear = 1,

        /// <summary>
        /// For 3-D upsampling: every output mixes the eight nearest input values by distance along the depth, the rows
        /// and the columns, as PyTorch's trilinear mode with align_corners=False
        /// </summary>
        Trilinear = 2
    }
}
