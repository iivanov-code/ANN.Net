namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Number format the weights are rounded to in quantization-aware training
    /// </summary>
    public enum QuantizationFormat
    {
        /// <summary>
        /// 32-bit floats: no rounding, ordinary training
        /// </summary>
        None = 0,

        /// <summary>
        /// IEEE 16-bit floats (float16): 11 significant bits, about 3 decimal digits, up to ±65504
        /// </summary>
        Half = 1,

        /// <summary>
        /// Brain floats (bfloat16): the exponent range of 32-bit floats with 8 significant bits, about 2 decimal digits
        /// </summary>
        BFloat16 = 2,

        /// <summary>
        /// 8-bit integers with one scale per neuron or filter (symmetric, max|w| / 127), as compact networks of
        /// <c>WeightPrecision.Int8</c> store them
        /// </summary>
        Int8 = 3
    }
}
