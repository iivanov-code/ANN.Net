using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Transformers;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Fully connected layer over the flattened input
    /// </summary>
    [Serializable]
    internal sealed class DenseLayer : IConvolutionalLayer, FineTuning.ILoraTarget
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        public DenseLayer(Shape inputShape, int neuronsCount, ActivationTypes activationType, OptimizerTypes optimizerType,
                          WeightInitType initializationType, ICollection<LearningRateOptimizer> optimizers)
        {
            if (neuronsCount < 1) throw new ArgumentOutOfRangeException(nameof(neuronsCount), neuronsCount, "Must be at least 1");

            InputShape = inputShape;
            OutputShape = new Shape(neuronsCount, 1, 1);
            activation = new Activation(activationType);

            int inputs = inputShape.Size;
            Weights = new Parameters(inputs * neuronsCount, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, inputs, neuronsCount),
                                     quantizationChannels: neuronsCount);
            Biases = new Parameters(neuronsCount, optimizerType, optimizers, () => 0);
        }

        private DenseLayer(DenseLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context, "weights");
            Biases = new Parameters(master.Biases, context, "biases");
            Lora = master.Lora?.Replicate(context);
        }

        /// <summary>
        /// LoRA adapter of the weights, or null
        /// </summary>
        public FineTuning.LoraAdapter Lora { get; set; }

        int FineTuning.ILoraTarget.InputsCount => InputShape.Size;

        int FineTuning.ILoraTarget.OutputsCount => OutputShape.Size;

        Span<Quad> FineTuning.ILoraTarget.WeightSpan => Weights.Values;

        ArrayOptimizer FineTuning.ILoraTarget.WeightOptimizer => Weights.Optimizer;

        public IConvolutionalLayer Replicate(ReplicaContext context) => new DenseLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in input, output order: the weight from input i to neuron j is at i * neurons + j
        /// </summary>
        public Parameters Weights { get; }

        public Parameters Biases { get; }

        /// <summary>
        /// Weight gradients kept between images; every value is written before it is read
        /// </summary>
        [NonSerialized]
        private Quad[] weightGradientBuffer;

        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            int inputs = InputShape.Size, outputs = OutputShape.Size;
            var sums = (Quad[])Biases.Values.Clone();

            // row by row: every sum still starts with its bias and adds its products in input order
            for (int i = 0; i < inputs; i++)
            {
                VectorMath.Axpy(input[i], Weights.Values.AsSpan(i * outputs, outputs), sums);
            }

            Lora?.Add(input, sums);
            return activation.Apply(sums);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[] gradient = activation.Backpropagate(outputGradient);
            int inputs = InputShape.Size, outputs = OutputShape.Size;
            var inputGradient = new Quad[inputs];
            Quad[] weightGradients = weightGradientBuffer ??= new Quad[Weights.Values.Length];
            // a frozen matrix needs no gradient of its own
            bool trainWeights = !Weights.Optimizer.Frozen;

            for (int i = 0; i < inputs; i++)
            {
                for (int j = 0; j < outputs; j++)
                {
                    int index = (i * outputs) + j;
                    if (trainWeights) weightGradients[index] = gradient[j] * lastInput[i];
                    inputGradient[i] += gradient[j] * Weights.Values[index];
                }
            }

            Lora?.Backpropagate(gradient, inputGradient);
            Weights.Update(weightGradients);
            Biases.Update(gradient);
            return inputGradient;
        }
    }
}
