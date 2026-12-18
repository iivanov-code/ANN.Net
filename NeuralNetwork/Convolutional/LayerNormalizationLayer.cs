using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Layer normalization of a feature map followed by an activation. <see cref="LayerNormalizationMode.Channels"/>
    /// normalizes every position over its channels and scales and shifts every channel; <see cref="LayerNormalizationMode.AllFeatures"/>
    /// normalizes the whole sample and scales and shifts every value. The statistics are those of the current sample in
    /// training and inference alike
    /// </summary>
    [Serializable]
    internal sealed class LayerNormalizationLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] normalized;
        private double[] inverseDeviations;

        public LayerNormalizationLayer(Shape shape, LayerNormalizationMode mode, float epsilon, ActivationTypes activationType, OptimizerTypes optimizerType,
                                       ICollection<LearningRateOptimizer> optimizers)
        {
            if (mode != LayerNormalizationMode.Channels && mode != LayerNormalizationMode.AllFeatures)
                throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown layer normalization mode");
            if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon), epsilon, "Must be positive");

            InputShape = shape;
            OutputShape = shape;
            Mode = mode;
            Epsilon = epsilon;
            activation = new Activation(activationType);
            int count = mode == LayerNormalizationMode.Channels ? shape.Channels : shape.Size;
            Gamma = new Parameters(count, optimizerType, optimizers, () => 1);
            Beta = new Parameters(count, optimizerType, optimizers, () => 0);
        }

        private LayerNormalizationLayer(LayerNormalizationLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Mode = master.Mode;
            Epsilon = master.Epsilon;
            activation = new Activation(master.ActivationType);
            Gamma = new Parameters(master.Gamma, context);
            Beta = new Parameters(master.Beta, context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new LayerNormalizationLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public LayerNormalizationMode Mode { get; }

        public float Epsilon { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// One scale per channel (<see cref="LayerNormalizationMode.Channels"/>) or per value
        /// </summary>
        public Parameters Gamma { get; }

        public Parameters Beta { get; }

        /// <summary>
        /// The groups normalized together: the positions, each over the channels <c>Positions</c> apart, or the whole
        /// sample
        /// </summary>
        private (int Count, int Length, int Step) Layout => Mode == LayerNormalizationMode.Channels
            ? (InputShape.Positions, InputShape.Channels, InputShape.Positions)
            : (1, InputShape.Size, 1);

        /// <summary>
        /// Index of the scale and shift of value <paramref name="i"/>
        /// </summary>
        private int AffineIndex(int i) => Mode == LayerNormalizationMode.Channels ? i / InputShape.Positions : i;

        public Quad[] Propagate(Quad[] input)
        {
            (int count, int length, int step) = Layout;
            int stride = Mode == LayerNormalizationMode.Channels ? 1 : 0;
            normalized = new Quad[input.Length];
            inverseDeviations = new double[count];
            var outputs = new Quad[input.Length];

            for (int g = 0; g < count; g++)
            {
                int start = g * stride;
                double sum = 0, squares = 0;
                for (int k = 0, i = start; k < length; k++, i += step) sum += (float)input[i];
                double mean = sum / length;
                for (int k = 0, i = start; k < length; k++, i += step)
                {
                    double deviation = (float)input[i] - mean;
                    squares += deviation * deviation;
                }

                double inverse = 1 / Math.Sqrt((squares / length) + Epsilon);
                inverseDeviations[g] = inverse;
                for (int k = 0, i = start; k < length; k++, i += step)
                {
                    int a = AffineIndex(i);
                    normalized[i] = (Quad)(((float)input[i] - mean) * inverse);
                    outputs[i] = (Gamma.Values[a] * normalized[i]) + Beta.Values[a];
                }
            }

            return activation.Apply(outputs);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (normalized == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[] gradient = activation.Backpropagate(outputGradient);
            (int count, int length, int step) = Layout;
            int stride = Mode == LayerNormalizationMode.Channels ? 1 : 0;
            var inputGradient = new Quad[gradient.Length];
            var gammaGradients = new double[Gamma.Values.Length];
            var betaGradients = new double[Beta.Values.Length];

            for (int i = 0; i < gradient.Length; i++)
            {
                int a = AffineIndex(i);
                gammaGradients[a] += (float)gradient[i] * (float)normalized[i];
                betaGradients[a] += (float)gradient[i];
            }

            for (int g = 0; g < count; g++)
            {
                int start = g * stride;
                double inverse = inverseDeviations[g], sum = 0, sumNormalized = 0;
                for (int k = 0, i = start; k < length; k++, i += step)
                {
                    double value = (float)gradient[i] * (float)Gamma.Values[AffineIndex(i)];
                    sum += value;
                    sumNormalized += value * (float)normalized[i];
                }

                for (int k = 0, i = start; k < length; k++, i += step)
                {
                    double value = (float)gradient[i] * (float)Gamma.Values[AffineIndex(i)];
                    inputGradient[i] = (Quad)(inverse / length * ((length * value) - sum - ((float)normalized[i] * sumNormalized)));
                }
            }

            Gamma.Update(Array.ConvertAll(gammaGradients, x => (Quad)x));
            Beta.Update(Array.ConvertAll(betaGradients, x => (Quad)x));
            return inputGradient;
        }
    }
}
