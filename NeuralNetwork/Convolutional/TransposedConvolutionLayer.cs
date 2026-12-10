using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using ANN.Net.Utils;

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
                                     () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut),
                                     quantizationChannels: filters * kernelHeight * kernelWidth);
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

        /// <summary>
        /// Weight by weight: weight[c, f, ky, kx] scales input channel c and adds it to output channel f shifted by the
        /// kernel position, so with stride 1 a row of inputs adds to a contiguous row of outputs
        /// </summary>
        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            Shape output = OutputShape;
            var sums = new Quad[output.Size];
            int positions = output.Height * output.Width;
            Quad[] weights = Weights.Values;

            if (Biases != null)
            {
                for (int f = 0; f < output.Channels; f++) Array.Fill(sums, Biases.Values[f], f * positions, positions);
            }

            for (int c = 0; c < InputShape.Channels; c++)
            {
                for (int f = 0; f < output.Channels; f++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride, Padding, output.Height, InputShape.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            (int first, int last) = VectorMath.ConvolutionRange(kx, Stride, Padding, output.Width, InputShape.Width);
                            if (first > last) continue;

                            Quad weight = weights[WeightIndex(c, f, ky, kx)];
                            for (int iy = firstRow; iy <= lastRow; iy++)
                            {
                                int oy = (iy * Stride) - Padding + ky;
                                int source = InputShape.Index(c, iy, first), target = output.Index(f, oy, (first * Stride) - Padding + kx);
                                if (Stride == 1)
                                {
                                    VectorMath.Axpy(weight, input.AsSpan(source, last - first + 1), sums.AsSpan(target, last - first + 1));
                                    continue;
                                }

                                for (int ix = first; ix <= last; ix++, target += Stride) sums[target] += input[source++] * weight;
                            }
                        }
                    }
                }
            }

            return activation.Apply(sums);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[] gradient = activation.Backpropagate(outputGradient);
            Shape output = OutputShape;
            int positions = output.Height * output.Width;
            Quad[] weights = Weights.Values;
            var inputGradient = new Quad[InputShape.Size];
            Quad[] weightGradients = weightGradientBuffer ??= new Quad[weights.Length];

            for (int c = 0; c < InputShape.Channels; c++)
            {
                for (int f = 0; f < output.Channels; f++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride, Padding, output.Height, InputShape.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            int weightIndex = WeightIndex(c, f, ky, kx);
                            (int first, int last) = VectorMath.ConvolutionRange(kx, Stride, Padding, output.Width, InputShape.Width);
                            Quad weight = weights[weightIndex];
                            Quad weightGradient = 0;

                            for (int iy = firstRow; first <= last && iy <= lastRow; iy++)
                            {
                                int oy = (iy * Stride) - Padding + ky;
                                int source = InputShape.Index(c, iy, first), at = output.Index(f, oy, (first * Stride) - Padding + kx);
                                if (Stride == 1)
                                {
                                    int count = last - first + 1;
                                    for (int i = 0; i < count; i++) weightGradient += gradient[at + i] * lastInput[source + i];
                                    VectorMath.Axpy(weight, gradient.AsSpan(at, count), inputGradient.AsSpan(source, count));
                                    continue;
                                }

                                for (int ix = first; ix <= last; ix++, source++, at += Stride)
                                {
                                    weightGradient += gradient[at] * lastInput[source];
                                    inputGradient[source] += gradient[at] * weight;
                                }
                            }

                            // also 0 for a kernel position that never reaches the output
                            weightGradients[weightIndex] = weightGradient;
                        }
                    }
                }
            }

            if (Biases != null)
            {
                Quad[] biasGradients = biasGradientBuffer ??= new Quad[output.Channels];
                for (int f = 0; f < output.Channels; f++)
                {
                    Quad sum = 0;
                    for (int i = f * positions; i < (f + 1) * positions; i++) sum += gradient[i];
                    biasGradients[f] = sum;
                }

                Biases.Update(biasGradients);
            }

            Weights.Update(weightGradients);
            return inputGradient;
        }

        /// <summary>
        /// Gradient arrays kept from one image to the next; every value is written before it is read
        /// </summary>
        private Quad[] weightGradientBuffer, biasGradientBuffer;
    }
}
