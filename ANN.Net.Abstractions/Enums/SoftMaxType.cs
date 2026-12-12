namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a network with <c>OutputApplySoftMax</c> turns the weighted sums of its outputs into a distribution
    /// </summary>
    public enum SoftMaxType
    {
        /// <summary>
        /// Every output divided by the sum of all outputs, as ANN.Net networks always did. The outputs are not activated,
        /// so they only form a distribution while every weighted sum is positive
        /// </summary>
        DivideBySum = 0,

        /// <summary>
        /// The soft-max of the weighted sums, exp(zᵢ) / Σ exp(zⱼ), as other libraries compute it; with the cross entropy
        /// loss the gradient of the weighted sums is the output minus the target
        /// </summary>
        Exponential = 1
    }
}
