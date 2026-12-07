namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Kind of the visible units of a restricted Boltzmann machine
    /// </summary>
    public enum VisibleUnitType
    {
        /// <summary>
        /// Binary units, on with probability sigmoid(b + W h): for values between 0 and 1 such as pixels
        /// </summary>
        Binary = 0,

        /// <summary>
        /// Gaussian units of variance 1 around b + W h: for real values, best standardized to mean 0 and variance 1
        /// </summary>
        Gaussian = 1,
    }
}
