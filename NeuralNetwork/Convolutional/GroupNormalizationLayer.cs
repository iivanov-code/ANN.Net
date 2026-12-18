using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Group normalization: the channels are split into <see cref="Groups"/> groups of neighbouring channels, every group
    /// is normalized with the mean and (biased) variance of its values (its channels over all their positions), every
    /// channel is scaled by its gamma and shifted by its beta, and an activation follows. One group is a layer
    /// normalization over channels x depth x height x width with a scale and shift per channel, one group per channel
    /// instance normalization. The statistics are those of the current sample in training and inference alike
    /// </summary>
    [Serializable]
    internal sealed class GroupNormalizationLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] normalized;
        private double[] inverseDeviations;

        public GroupNormalizationLayer(Shape shape, int groups, float epsilon, ActivationTypes activationType, OptimizerTypes optimizerType,
                                       ICollection<LearningRateOptimizer> optimizers)
        {
            if (groups < 1 || shape.Channels % groups != 0)
                throw new ArgumentOutOfRangeException(nameof(groups), groups, $"Must divide the {shape.Channels} channels");
            if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon), epsilon, "Must be positive");

            InputShape = shape;
            OutputShape = shape;
            Groups = groups;
            Epsilon = epsilon;
            activation = new Activation(activationType);
            Gamma = new Parameters(shape.Channels, optimizerType, optimizers, () => 1);
            Beta = new Parameters(shape.Channels, optimizerType, optimizers, () => 0);
        }

        private GroupNormalizationLayer(GroupNormalizationLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Groups = master.Groups;
            Epsilon = master.Epsilon;
            activation = new Activation(master.ActivationType);
            Gamma = new Parameters(master.Gamma, context);
            Beta = new Parameters(master.Beta, context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new GroupNormalizationLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int Groups { get; }

        public float Epsilon { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// One scale per channel
        /// </summary>
        public Parameters Gamma { get; }

        /// <summary>
        /// One shift per channel
        /// </summary>
        public Parameters Beta { get; }

        /// <summary>
        /// Values of one group: its channels times their positions, which are contiguous in channel-major order
        /// </summary>
        private int GroupSize => InputShape.Channels / Groups * InputShape.Positions;

        public Quad[] Propagate(Quad[] input)
        {
            int size = GroupSize, positions = InputShape.Positions;
            normalized = new Quad[input.Length];
            inverseDeviations = new double[Groups];
            var outputs = new Quad[input.Length];

            for (int g = 0; g < Groups; g++)
            {
                int start = g * size;
                double sum = 0, squares = 0;
                for (int i = start; i < start + size; i++) sum += (float)input[i];
                double mean = sum / size;
                for (int i = start; i < start + size; i++)
                {
                    double deviation = (float)input[i] - mean;
                    squares += deviation * deviation;
                }

                double inverse = 1 / Math.Sqrt((squares / size) + Epsilon);
                inverseDeviations[g] = inverse;
                for (int i = start; i < start + size; i++)
                {
                    int channel = i / positions;
                    normalized[i] = (Quad)(((float)input[i] - mean) * inverse);
                    outputs[i] = (Gamma.Values[channel] * normalized[i]) + Beta.Values[channel];
                }
            }

            return activation.Apply(outputs);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (normalized == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[] gradient = activation.Backpropagate(outputGradient);
            int size = GroupSize, positions = InputShape.Positions, channels = InputShape.Channels;
            var inputGradient = new Quad[gradient.Length];
            var gammaGradients = new Quad[channels];
            var betaGradients = new Quad[channels];

            for (int c = 0; c < channels; c++)
            {
                double sumGradient = 0, sumGradientNormalized = 0;
                for (int i = c * positions; i < (c + 1) * positions; i++)
                {
                    sumGradient += (float)gradient[i];
                    sumGradientNormalized += (float)gradient[i] * (float)normalized[i];
                }

                gammaGradients[c] = (Quad)sumGradientNormalized;
                betaGradients[c] = (Quad)sumGradient;
            }

            for (int g = 0; g < Groups; g++)
            {
                int start = g * size;
                double inverse = inverseDeviations[g];

                // gradients with respect to the normalized values, which depend on every value of the group through the
                // mean and the variance
                double sum = 0, sumNormalized = 0;
                for (int i = start; i < start + size; i++)
                {
                    double value = (float)gradient[i] * (float)Gamma.Values[i / positions];
                    sum += value;
                    sumNormalized += value * (float)normalized[i];
                }

                for (int i = start; i < start + size; i++)
                {
                    double value = (float)gradient[i] * (float)Gamma.Values[i / positions];
                    inputGradient[i] = (Quad)(inverse / size * ((size * value) - sum - ((float)normalized[i] * sumNormalized)));
                }
            }

            Gamma.Update(gammaGradients);
            Beta.Update(betaGradients);
            return inputGradient;
        }
    }
}
