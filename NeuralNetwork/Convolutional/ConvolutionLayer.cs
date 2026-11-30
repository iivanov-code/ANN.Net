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
    /// 2-D convolution with zero padding; every filter has one weight per input channel and kernel position, shared by
    /// all output positions, and one bias
    /// </summary>
    [Serializable]
    internal sealed class ConvolutionLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        public ConvolutionLayer(Shape inputShape, int filters, int kernelHeight, int kernelWidth, int stride, int padding,
                                ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                ICollection<LearningRateOptimizer> optimizers, bool useBias = true)
        {
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (kernelHeight < 1 || kernelWidth < 1) throw new ArgumentOutOfRangeException(nameof(kernelHeight), "The kernel must be at least 1 x 1");
            if (stride < 1) throw new ArgumentOutOfRangeException(nameof(stride), stride, "Must be at least 1");
            if (padding < 0 || padding >= kernelHeight || padding >= kernelWidth)
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Must be at least 0 and smaller than the kernel");

            int outputHeight = ((inputShape.Height + (2 * padding) - kernelHeight) / stride) + 1;
            int outputWidth = ((inputShape.Width + (2 * padding) - kernelWidth) / stride) + 1;
            if (inputShape.Height + (2 * padding) < kernelHeight || inputShape.Width + (2 * padding) < kernelWidth)
                throw new ArgumentException($"A {kernelHeight}x{kernelWidth} kernel does not fit the {inputShape} input");

            InputShape = inputShape;
            OutputShape = new Shape(filters, outputHeight, outputWidth);
            KernelHeight = kernelHeight;
            KernelWidth = kernelWidth;
            Stride = stride;
            Padding = padding;
            activation = new Activation(activationType);

            int fanIn = inputShape.Channels * kernelHeight * kernelWidth;
            int fanOut = filters * kernelHeight * kernelWidth;
            Weights = new Parameters(filters * fanIn, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut));
            Biases = useBias ? new Parameters(filters, optimizerType, optimizers, () => 0) : null;
        }

        private ConvolutionLayer(ConvolutionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            KernelHeight = master.KernelHeight;
            KernelWidth = master.KernelWidth;
            Stride = master.Stride;
            Padding = master.Padding;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context);
            Biases = master.Biases == null ? null : new Parameters(master.Biases, context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new ConvolutionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int KernelHeight { get; }

        public int KernelWidth { get; }

        public int Stride { get; }

        public int Padding { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in filter, channel, kernel row, kernel column order (as in ONNX)
        /// </summary>
        public Parameters Weights { get; }

        /// <summary>
        /// One bias per filter, or null for a convolution without bias
        /// </summary>
        public Parameters Biases { get; }

        private int WeightIndex(int filter, int channel, int row, int column)
        {
            return (((((filter * InputShape.Channels) + channel) * KernelHeight) + row) * KernelWidth) + column;
        }

        /// <summary>
        /// Every output starts with its bias and adds input · weight for the kernel positions in channel, kernel row,
        /// kernel column order; positions in the zero padding add nothing and are skipped. The loops run weight by
        /// weight, so a row of outputs takes one weight and, with stride 1, a contiguous row of inputs
        /// </summary>
        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            Shape output = OutputShape;
            var sums = new Quad[output.Size];
            int positions = output.Height * output.Width;
            Quad[] weights = Weights.Values;

            for (int f = 0; f < output.Channels; f++)
            {
                if (Biases != null) Array.Fill(sums, Biases.Values[f], f * positions, positions);

                for (int c = 0; c < InputShape.Channels; c++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride, Padding, InputShape.Height, output.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            (int first, int last) = VectorMath.ConvolutionRange(kx, Stride, Padding, InputShape.Width, output.Width);
                            if (first > last) continue;

                            Quad weight = weights[WeightIndex(f, c, ky, kx)];
                            for (int oy = firstRow; oy <= lastRow; oy++)
                            {
                                int iy = (oy * Stride) - Padding + ky;
                                int target = output.Index(f, oy, first), source = InputShape.Index(c, iy, (first * Stride) - Padding + kx);
                                if (Stride == 1)
                                {
                                    VectorMath.Axpy(weight, input.AsSpan(source, last - first + 1), sums.AsSpan(target, last - first + 1));
                                    continue;
                                }

                                for (int ox = first; ox <= last; ox++, source += Stride) sums[target++] += input[source] * weight;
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
            Quad[] weightGradients = WeightGradients();

            for (int f = 0; f < output.Channels; f++)
            {
                for (int c = 0; c < InputShape.Channels; c++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride, Padding, InputShape.Height, output.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            int weightIndex = WeightIndex(f, c, ky, kx);
                            (int first, int last) = VectorMath.ConvolutionRange(kx, Stride, Padding, InputShape.Width, output.Width);
                            if (first > last)
                            {
                                // a kernel column that only ever covers padding
                                weightGradients[weightIndex] = 0;
                                continue;
                            }

                            // the weight gradient adds its products in output order, as when every output is visited in turn
                            Quad weight = weights[weightIndex];
                            Quad weightGradient = 0;
                            for (int oy = firstRow; oy <= lastRow; oy++)
                            {
                                int iy = (oy * Stride) - Padding + ky;
                                int at = output.Index(f, oy, first), source = InputShape.Index(c, iy, (first * Stride) - Padding + kx);
                                if (Stride == 1)
                                {
                                    int count = last - first + 1;
                                    for (int i = 0; i < count; i++) weightGradient += gradient[at + i] * lastInput[source + i];
                                    VectorMath.Axpy(weight, gradient.AsSpan(at, count), inputGradient.AsSpan(source, count));
                                    continue;
                                }

                                for (int ox = first; ox <= last; ox++, at++, source += Stride)
                                {
                                    weightGradient += gradient[at] * lastInput[source];
                                    inputGradient[source] += gradient[at] * weight;
                                }
                            }

                            weightGradients[weightIndex] = weightGradient;
                        }
                    }
                }
            }

            if (Biases != null)
            {
                Quad[] biasGradients = BiasGradients();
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

        private Quad[] weightGradientBuffer, biasGradientBuffer;

        /// <summary>
        /// Gradient arrays kept from one image to the next; every value is written before it is read
        /// </summary>
        private Quad[] WeightGradients() => weightGradientBuffer ??= new Quad[Weights.Values.Length];

        private Quad[] BiasGradients() => biasGradientBuffer ??= new Quad[OutputShape.Channels];
    }
}
