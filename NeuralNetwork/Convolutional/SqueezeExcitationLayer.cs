using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Squeeze-and-excitation: the average of every channel goes through <see cref="Reduce"/> (channels to hidden
    /// neurons, with an activation) and <see cref="Expand"/> (hidden neurons to channels, sigmoid), and every channel of
    /// the input is multiplied by its result
    /// </summary>
    [Serializable]
    internal sealed class SqueezeExcitationLayer : IConvolutionalLayer
    {
        private readonly GlobalAveragePoolingLayer squeeze;
        private Quad[] lastInput, scales;

        public SqueezeExcitationLayer(Shape shape, int hidden, ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                      ICollection<LearningRateOptimizer> optimizers)
        {
            if (hidden < 1) throw new ArgumentOutOfRangeException(nameof(hidden), hidden, "Must be at least 1");

            InputShape = shape;
            OutputShape = shape;
            squeeze = new GlobalAveragePoolingLayer(shape);
            Reduce = new DenseLayer(squeeze.OutputShape, hidden, activationType, optimizerType, initializationType, optimizers);
            Expand = new DenseLayer(Reduce.OutputShape, shape.Channels, ActivationTypes.Sigmoid, optimizerType, initializationType, optimizers);
        }

        private SqueezeExcitationLayer(SqueezeExcitationLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            squeeze = new GlobalAveragePoolingLayer(master.InputShape);
            Reduce = (DenseLayer)master.Reduce.Replicate(context);
            Expand = (DenseLayer)master.Expand.Replicate(context);
        }

        /// <summary>
        /// The hidden neurons for a reduction of the channels; at least one
        /// </summary>
        public static int Hidden(int channels, int reduction, int hidden)
        {
            if (hidden > 0) return hidden;
            if (reduction < 1) throw new ArgumentOutOfRangeException(nameof(reduction), reduction, "The reduction must be at least 1");
            return Math.Max(1, channels / reduction);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new SqueezeExcitationLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        /// <summary>
        /// Channels to hidden neurons
        /// </summary>
        public DenseLayer Reduce { get; }

        /// <summary>
        /// Hidden neurons to the sigmoid scale of every channel
        /// </summary>
        public DenseLayer Expand { get; }

        public int HiddenChannels => Reduce.OutputShape.Size;

        public ActivationTypes ActivationType => Reduce.ActivationType;

        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            scales = Expand.Propagate(Reduce.Propagate(squeeze.Propagate(input)));

            int positions = InputShape.Positions;
            var output = new Quad[input.Length];
            for (int i = 0; i < output.Length; i++) output[i] = input[i] * scales[i / positions];
            return output;
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int positions = InputShape.Positions;
            var scaleGradients = new Quad[InputShape.Channels];
            var inputGradient = new Quad[lastInput.Length];
            for (int c = 0; c < scaleGradients.Length; c++)
            {
                double sum = 0;
                for (int i = c * positions; i < (c + 1) * positions; i++)
                {
                    sum += (float)outputGradient[i] * (float)lastInput[i];
                    inputGradient[i] = outputGradient[i] * scales[c];
                }

                scaleGradients[c] = (Quad)sum;
            }

            // every value also changes its channel's average, which every scale depends on
            Quad[] averaged = squeeze.Backpropagate(Reduce.Backpropagate(Expand.Backpropagate(scaleGradients)));
            for (int i = 0; i < inputGradient.Length; i++) inputGradient[i] += averaged[i];
            return inputGradient;
        }
    }
}
