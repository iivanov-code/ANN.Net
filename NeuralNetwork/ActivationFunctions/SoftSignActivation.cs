using System;
using ANN.Net.Abstractions.Attributes;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.ActivationFunctions
{
    [Serializable]
    [ActivationType(Type = ActivationTypes.SoftSign)]
    internal class SoftSignActivation : BaseActivation<SoftSignActivation>, IActivationFunction
    {
        public Quad MinValue => -1;

        public Quad MaxValue => 1;

        public Quad Activation(ref Quad x)
        {
            return x / (1 + Math.Abs(x));
        }

        public Quad Derivative(Quad x)
        {
            float denominator = 1 + Math.Abs((float)x);
            return (Quad)(1 / ((double)denominator * denominator));
        }
    }
}
