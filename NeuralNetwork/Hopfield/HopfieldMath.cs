using System;

namespace ANN.Net.Hopfield
{
    /// <summary>
    /// The retrieval of modern Hopfield networks: attention p = softmax(β X ξ) over the stored patterns (rows of X) and
    /// the output Vᵀ p, in double precision
    /// </summary>
    internal static class HopfieldMath
    {
        /// <param name="keys">Patterns, row by row: count x size</param>
        public static double[] Attention(ReadOnlySpan<double> keys, int count, int size, ReadOnlySpan<double> query, double beta)
        {
            var scores = new double[count];
            double max = double.NegativeInfinity;
            for (int m = 0; m < count; m++)
            {
                double dot = 0;
                ReadOnlySpan<double> row = keys.Slice(m * size, size);
                for (int i = 0; i < size; i++) dot += row[i] * query[i];
                scores[m] = beta * dot;
                max = Math.Max(max, scores[m]);
            }

            double sum = 0;
            for (int m = 0; m < count; m++)
            {
                scores[m] = Math.Exp(scores[m] - max);
                sum += scores[m];
            }

            for (int m = 0; m < count; m++) scores[m] /= sum;
            return scores;
        }

        /// <summary>
        /// Σₘ pₘ Vₘ
        /// </summary>
        public static double[] Mix(ReadOnlySpan<double> values, int count, int size, double[] attention)
        {
            var result = new double[size];
            for (int m = 0; m < count; m++)
            {
                ReadOnlySpan<double> row = values.Slice(m * size, size);
                for (int i = 0; i < size; i++) result[i] += attention[m] * row[i];
            }

            return result;
        }

        /// <summary>
        /// lse(β, z) = ln Σ e^(β zₘ) / β, without overflow
        /// </summary>
        public static double LogSumExp(double[] z, double beta)
        {
            double max = double.NegativeInfinity;
            foreach (double x in z) max = Math.Max(max, beta * x);
            double sum = 0;
            foreach (double x in z) sum += Math.Exp((beta * x) - max);
            return (max + Math.Log(sum)) / beta;
        }
    }
}
