namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a skip merge fits the saved values to the positions of the layer before it
    /// </summary>
    public enum SkipAlignment
    {
        /// <summary>
        /// The saved values must have the depth, height and width of the values they merge with
        /// </summary>
        Exact = 0,

        /// <summary>
        /// The middle of the saved values, as large as the values they merge with, as the original U-Net (Ronneberger
        /// et al. 2015) crops the features of its unpadded convolutions; an odd difference leaves the extra row (column,
        /// frame) at the end
        /// </summary>
        CenterCrop = 1,

        /// <summary>
        /// The averages over blocks of positions, when every saved size is a whole multiple of the size it merges with:
        /// for example values of the input given to a deeper, smaller level
        /// </summary>
        AveragePool = 2
    }
}
