using System;

namespace ANN.Net.Utils
{
    /// <summary>
    /// Rounding to number formats narrower than 32-bit floats
    /// </summary>
    internal static class LowPrecision
    {
        /// <summary>
        /// The nearest bfloat16 (the upper 16 bits of a float), ties to even, as a float. NaN stays NaN and values beyond
        /// the largest bfloat16 become infinite, as in hardware conversions
        /// </summary>
        public static float ToBFloat16(float value)
        {
            if (float.IsNaN(value)) return value;

            uint bits = BitConverter.SingleToUInt32Bits(value);
            uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
            return BitConverter.UInt32BitsToSingle((bits + rounding) & 0xFFFF0000u);
        }
    }
}
