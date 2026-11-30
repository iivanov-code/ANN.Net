using System;
using System.Numerics;
using System.Runtime.InteropServices;

namespace ANN.Net.Utils
{
    /// <summary>
    /// Portable SIMD loops (<see cref="Vector{T}"/>, whatever width the processor has). Every element is computed with
    /// the same operations in the same order as the plain loop, a multiplication and then an addition, so the results
    /// are the same on every processor and with or without SIMD
    /// </summary>
    internal static class VectorMath
    {
        public static Span<float> Floats(Span<Quad> values) => MemoryMarshal.Cast<Quad, float>(values);

        public static ReadOnlySpan<float> Floats(ReadOnlySpan<Quad> values) => MemoryMarshal.Cast<Quad, float>(values);

        /// <summary>
        /// output[i] += x * row[i]
        /// </summary>
        public static void Axpy(float x, ReadOnlySpan<float> row, Span<float> output)
        {
            int length = row.Length, i = 0;
            if (Vector.IsHardwareAccelerated && length >= Vector<float>.Count)
            {
                var factor = new Vector<float>(x);
                ref float source = ref MemoryMarshal.GetReference(row);
                ref float target = ref MemoryMarshal.GetReference(output);
                for (; i <= length - Vector<float>.Count; i += Vector<float>.Count)
                {
                    (Vector.LoadUnsafe(ref target, (nuint)i) + (factor * Vector.LoadUnsafe(ref source, (nuint)i))).StoreUnsafe(ref target, (nuint)i);
                }
            }

            for (; i < length; i++) output[i] += x * row[i];
        }

        /// <summary>
        /// output[i] += x * row[i]
        /// </summary>
        public static void Axpy(Quad x, ReadOnlySpan<Quad> row, Span<Quad> output) => Axpy((float)x, Floats(row), Floats(output));

        /// <summary>
        /// output[i] = x * row[i]
        /// </summary>
        public static void Scale(Quad x, ReadOnlySpan<Quad> row, Span<Quad> output)
        {
            ReadOnlySpan<float> source = Floats(row);
            Span<float> target = Floats(output);
            float factor = x;
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                for (; i <= source.Length - Vector<float>.Count; i += Vector<float>.Count)
                {
                    (new Vector<float>(source.Slice(i)) * factor).CopyTo(target.Slice(i));
                }
            }

            for (; i < source.Length; i++) target[i] = source[i] * factor;
        }

        /// <summary>
        /// The first and last output position (row or column) whose input position, output · stride - padding + kernel
        /// offset, lies inside an input of <paramref name="inputLength"/>; first &gt; last when there is none
        /// </summary>
        public static (int First, int Last) ConvolutionRange(int offset, int stride, int padding, int inputLength, int outputLength)
        {
            int shift = padding - offset;
            int first = shift <= 0 ? 0 : (shift + stride - 1) / stride;
            int top = inputLength - 1 + shift;
            int last = top < 0 ? -1 : Math.Min(outputLength - 1, top / stride);
            return (first, last);
        }
    }
}
