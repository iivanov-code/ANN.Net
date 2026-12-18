using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Generative
{
    /// <summary>
    /// The losses of <see cref="GanLossType"/> for one raw discriminator output d, with their derivatives by d
    /// </summary>
    internal static class GanLosses
    {
        /// <summary>
        /// Loss of a real sample; <paramref name="label"/> is 1 minus the label smoothing
        /// </summary>
        public static (double Loss, double Gradient) Real(GanLossType type, double d, double label)
        {
            return type switch
            {
                // binary cross entropy with target y on a logit: softplus(d) - y d
                GanLossType.NonSaturating or GanLossType.Minimax => (Softplus(d) - (label * d), Sigmoid(d) - label),
                GanLossType.LeastSquares => (0.5 * (d - label) * (d - label), d - label),
                GanLossType.Hinge => d < 1 ? (1 - d, -1) : (0, 0),
                GanLossType.Wasserstein => (-d, -1),
                _ => throw new ArgumentOutOfRangeException(nameof(type))
            };
        }

        /// <summary>
        /// Loss of a generated sample for the discriminator
        /// </summary>
        public static (double Loss, double Gradient) Fake(GanLossType type, double d)
        {
            return type switch
            {
                GanLossType.NonSaturating or GanLossType.Minimax => (Softplus(d), Sigmoid(d)),
                GanLossType.LeastSquares => (0.5 * d * d, d),
                GanLossType.Hinge => d > -1 ? (1 + d, 1) : (0, 0),
                GanLossType.Wasserstein => (d, 1),
                _ => throw new ArgumentOutOfRangeException(nameof(type))
            };
        }

        /// <summary>
        /// Loss of a generated sample for the generator
        /// </summary>
        public static (double Loss, double Gradient) Generator(GanLossType type, double d)
        {
            return type switch
            {
                // -ln σ(d)
                GanLossType.NonSaturating => (Softplus(-d), Sigmoid(d) - 1),
                // ln(1 - σ(d))
                GanLossType.Minimax => (-Softplus(d), -Sigmoid(d)),
                GanLossType.LeastSquares => (0.5 * (d - 1) * (d - 1), d - 1),
                GanLossType.Hinge or GanLossType.Wasserstein => (-d, -1),
                _ => throw new ArgumentOutOfRangeException(nameof(type))
            };
        }

        /// <summary>
        /// ln(1 + e^x) without overflow
        /// </summary>
        public static double Softplus(double x) => x > 0 ? x + Math.Log(1 + Math.Exp(-x)) : Math.Log(1 + Math.Exp(x));

        public static double Sigmoid(double x) => x >= 0 ? 1 / (1 + Math.Exp(-x)) : Math.Exp(x) / (1 + Math.Exp(x));
    }
}
