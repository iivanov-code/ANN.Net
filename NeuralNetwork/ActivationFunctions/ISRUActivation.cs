using System;
using ANN.Net.Abstractions.Attributes;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.ActivationFunctions
{
    /// <summary>
    /// Inverse square root unit
    /// </summary>
    [ActivationType(Type = ActivationTypes.ISRU)]
    public class ISRUActivation : IActivationFunction
    {
        private Quad alpha;

        /// <summary>
        /// Shared instance with alpha = 1, used by networks that pick activations by <c>ActivationTypes</c>
        /// </summary>
        public static ISRUActivation Instance { get; } = new ISRUActivation(1);

        public ISRUActivation(Quad alpha)
        {
            this.alpha = alpha;
            this.MinValue = -(Quad)(1 / Math.Sqrt(alpha));
            this.MaxValue = (Quad)(1 / Math.Sqrt(alpha));
        }

        public Quad MinValue { get; }

        public Quad MaxValue { get; }

        public Quad Activation(ref Quad x)
        {
            return (Quad)(x / Math.Sqrt(1 + (alpha * ((double)x * x))));
        }

        public Quad Derivative(Quad x)
        {
            double root = 1 / Math.Sqrt(1 + (alpha * ((double)x * x)));
            return (Quad)(root * root * root);
        }
    }
}
