namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Normalization of the vectors inside transformer blocks
    /// </summary>
    public enum NormalizationType
    {
        /// <summary>
        /// Layer normalization: subtracts the mean, divides by the standard deviation, then applies a learned gain and
        /// offset per dimension
        /// </summary>
        LayerNorm = 0,

        /// <summary>
        /// Root-mean-square normalization (as in LLaMA): divides by the root mean square and applies a learned gain, with
        /// no mean and no offset; cheaper and as good in practice
        /// </summary>
        RMSNorm = 1
    }
}
