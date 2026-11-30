using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// 2-D transposed convolution: input value (c, y, x) adds weight[c, f, ky, kx] times itself to output
    /// (f, y · stride - padding + ky, x · stride - padding + kx), where that lies inside the output, and every filter adds
    /// its bias. It is the input gradient of a <see cref="ConvolutionLayer"/> with the same weights, kernel, stride and
    /// padding, and the ConvTranspose of PyTorch and ONNX
    /// </summary>
    [Serializable]
    internal sealed class TransposedConvolutionLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        public TransposedConvolutionLayer(Shape inputShape, int filters, int kernelHeight, int kernelWidth, int stride, int padding, int outputPadding,
                                          ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                          ICollection<LearningRateOptimizer> optimizers, bool useBias = true)
        {
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (kernelHeight < 1 || kernelWidth < 1) throw new ArgumentOutOfRangeException(nameof(kernelHeight), "The kernel must be at least 1 x 1");
            if (stride < 1) throw new ArgumentOutOfRangeException(nameof(stride), stride, "Must be at least 1");
            if (padding < 0 || padding >= kernelHeight || padding >= kernelWidth)
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Must be at least 0 and smaller than the kernel");
            if (outputPadding < 0 || outputPadding >= stride)
                throw new ArgumentOutOfRangeException(nameof(outputPadding), outputPadding, "Must be at least 0 and smaller than the stride");

            int outputHeight = ((inputShape.Height - 1) * stride) - (2 * padding) + kernelHeight + outputPadding;
            int outputWidth = ((inputShape.Width - 1) * stride) - (2 * padding) + kernelWidth + outputPadding;
            if (outputHeight < 1 || outputWidth < 1)
                throw new ArgumentException($"The padding leaves nothing of the output of the {inputShape} input");

            InputShape = inputShape;
            OutputShape = new Shape(filters, outputHeight, outputWidth);
            KernelHeight = kernelHeight;
            KernelWidth = kernelWidth;
            Stride = stride;
            Padding = padding;
            OutputPadding = outputPadding;
            activation = new Activation(activationType);

            // every output value receives about channels · kernel / stride² products
            int fanIn = Math.Max(1, inputShape.Channels * kernelHeight * kernelWidth / (stride * stride));
            int fanOut = Math.Max(1, filters * kernelHeight * kernelWidth / (stride * stride));
            Weights = new Parameters(inputShape.Channels * filters * kernelHeight * kernelWidth, optimizerType, optimizers,
                                     () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut));
            Biases = useBias ? new Parameters(filters, optimizerType, optimizers, () => 0) : null;
        }

        private TransposedConvolutionLayer(TransposedConvolutionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            KernelHeight = master.KernelHeight;
            KernelWidth = master.KernelWidth;
            Stride = master.Stride;
            Padding = master.Padding;
            OutputPadding = master.OutputPadding;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context);
            Biases = master.Biases == null ? null : new Parameters(master.Biases, context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new TransposedConvolutionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int KernelHeight { get; }

        public int KernelWidth { get; }

        public int Stride { get; }

        public int Padding { get; }

        public int OutputPadding { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in input channel, filter, kernel row, kernel column order (as in ONNX ConvTranspose)
        /// </summary>
        public Parameters Weights { get; }

        /// <summary>
        /// One bias per filter, or null without bias
        /// </summary>
        public Parameters Biases { get; }

        private int WeightIndex(int channel, int filter, int row, int column)
        {
            return (((((channel * OutputShape.Channels) + filter) * KernelHeight) + row) * KernelWidth) + column;
        }

        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            Shape output = OutputShape;
            var sums = new Quad[output.Size];
            int positions = output.Height * output.Width;

            if (Biases != null)
            {
                for (int f = 0; f < output.Channels; f++) Array.Fill(sums, Biases.Values[f], f * positions, positions);
            }

            ForEachPair((inputIndex, outputIndex, weightIndex) => sums[outputIndex] += input[inputIndex] * Weights.Values[weightIndex]);
            return activation.Apply(sums);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[] gradient = activation.Backpropagate(outputGradient);
            Shape output = OutputShape;
            int positions = output.Height * output.Width;
            var inputGradient = new Quad[InputShape.Size];
            var weightGradients = new Quad[Weights.Values.Length];

            ForEachPair((inputIndex, outputIndex, weightIndex) =>
            {
                weightGradients[weightIndex] += gradient[outputIndex] * lastInput[inputIndex];
                inputGradient[inputIndex] += gradient[outputIndex] * Weights.Values[weightIndex];
            });

            if (Biases != null)
            {
                var biasGradients = new Quad[output.Channels];
                for (int f = 0; f < output.Channels; f++)
                {
                    for (int i = f * positions; i < (f + 1) * positions; i++) biasGradients[f] += gradient[i];
                }

                Biases.Update(biasGradients);
            }

            Weights.Update(weightGradients);
            return inputGradient;
        }

        /// <summary>
        /// Calls <paramref name="action"/> with the indexes of every input value, output value and weight that are
        /// multiplied together; outputs cut off by the padding are skipped
        /// </summary>
        private void ForEachPair(Action<int, int, int> action)
        {
            Shape input = InputShape, output = OutputShape;
            for (int c = 0; c < input.Channels; c++)
            {
                for (int iy = 0; iy < input.Height; iy++)
                {
                    for (int ix = 0; ix < input.Width; ix++)
                    {
                        int inputIndex = input.Index(c, iy, ix);
                        for (int f = 0; f < output.Channels; f++)
                        {
                            for (int ky = 0; ky < KernelHeight; ky++)
                            {
                                int oy = (iy * Stride) - Padding + ky;
                                if (oy < 0 || oy >= output.Height) continue;

                                for (int kx = 0; kx < KernelWidth; kx++)
                                {
                                    int ox = (ix * Stride) - Padding + kx;
                                    if (ox < 0 || ox >= output.Width) continue;

                                    action(inputIndex, output.Index(f, oy, ox), WeightIndex(c, f, ky, kx));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
