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
    /// 2-D or 3-D transposed convolution: input value (c, z, y, x) adds weight[c, f, kd, ky, kx] times itself to output
    /// (f, z · stride - padding + kd, y · stride - padding + ky, x · stride - padding + kx), where that lies inside the
    /// output, and every filter adds its bias. It is the input gradient of a <see cref="ConvolutionLayer"/> with the same
    /// weights, kernel, stride and padding, and the ConvTranspose of PyTorch and ONNX. The 2-D layer is the 3-D one with
    /// a kernel one frame deep over an image one frame deep
    /// </summary>
    [Serializable]
    internal sealed class TransposedConvolutionLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        /// <summary>
        /// 2-D transposed convolution of an image, with the same stride, padding and output padding for rows and columns
        /// </summary>
        public TransposedConvolutionLayer(Shape inputShape, int filters, int kernelHeight, int kernelWidth, int stride, int padding, int outputPadding,
                                          ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                          ICollection<LearningRateOptimizer> optimizers, bool useBias = true)
            : this(inputShape, filters, new Triple(1, kernelHeight, kernelWidth), new Triple(1, stride, stride), new Triple(0, padding, padding),
                   new Triple(0, outputPadding, outputPadding), false, activationType, optimizerType, initializationType, optimizers, useBias)
        {
        }

        /// <param name="threeDimensional">Whether the layer is what <c>TransposedConvolution3DLayerSettings</c> builds; a
        /// 2-D layer needs an input one frame deep and a kernel without depth</param>
        public TransposedConvolutionLayer(Shape inputShape, int filters, Triple kernel, Triple stride, Triple padding, Triple outputPadding, bool threeDimensional,
                                          ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                          ICollection<LearningRateOptimizer> optimizers, bool useBias = true)
        {
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (!kernel.All(x => x >= 1))
                throw new ArgumentOutOfRangeException(nameof(kernel), threeDimensional ? "The kernel must be at least 1 x 1 x 1" : "The kernel must be at least 1 x 1");
            if (!stride.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(stride), Describe(stride, threeDimensional), "Must be at least 1");
            if (!padding.All(x => x >= 0) || padding.Depth >= kernel.Depth || padding.Height >= kernel.Height || padding.Width >= kernel.Width)
                throw new ArgumentOutOfRangeException(nameof(padding), Describe(padding, threeDimensional), "Must be at least 0 and smaller than the kernel");
            if (!outputPadding.All(x => x >= 0) || outputPadding.Depth >= stride.Depth || outputPadding.Height >= stride.Height || outputPadding.Width >= stride.Width)
                throw new ArgumentOutOfRangeException(nameof(outputPadding), Describe(outputPadding, threeDimensional), "Must be at least 0 and smaller than the stride");
            if (!threeDimensional && (kernel.Depth != 1 || stride.Depth != 1 || padding.Depth != 0 || outputPadding.Depth != 0))
                throw new ArgumentException("A 2-D transposed convolution has no depth; use a 3-D transposed convolution", nameof(kernel));
            if (!threeDimensional && inputShape.Depth != 1)
                throw new ArgumentException($"2-D layers need an input one frame deep, not the {inputShape} volume; use 3-D layers for volumes", nameof(inputShape));

            int outputDepth = ((inputShape.Depth - 1) * stride.Depth) - (2 * padding.Depth) + kernel.Depth + outputPadding.Depth;
            int outputHeight = ((inputShape.Height - 1) * stride.Height) - (2 * padding.Height) + kernel.Height + outputPadding.Height;
            int outputWidth = ((inputShape.Width - 1) * stride.Width) - (2 * padding.Width) + kernel.Width + outputPadding.Width;
            if (outputDepth < 1 || outputHeight < 1 || outputWidth < 1)
                throw new ArgumentException($"The padding leaves nothing of the output of the {inputShape} input");

            InputShape = inputShape;
            OutputShape = new Shape(filters, outputDepth, outputHeight, outputWidth);
            Kernel = kernel;
            Stride = stride;
            Padding = padding;
            OutputPadding = outputPadding;
            IsThreeDimensional = threeDimensional;
            activation = new Activation(activationType);

            // every output value receives about channels · kernel / stride³ products
            int fanIn = Math.Max(1, inputShape.Channels * kernel.Volume / stride.Volume);
            int fanOut = Math.Max(1, filters * kernel.Volume / stride.Volume);
            Weights = new Parameters(inputShape.Channels * filters * kernel.Volume, optimizerType, optimizers,
                                     () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut),
                                     quantizationChannels: filters * kernel.Volume);
            Biases = useBias ? new Parameters(filters, optimizerType, optimizers, () => 0) : null;
        }

        private TransposedConvolutionLayer(TransposedConvolutionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Kernel = master.Kernel;
            Stride = master.Stride;
            Padding = master.Padding;
            OutputPadding = master.OutputPadding;
            IsThreeDimensional = master.IsThreeDimensional;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context, "kernels");
            Biases = master.Biases == null ? null : new Parameters(master.Biases, context, "biases");
        }

        private static string Describe(Triple value, bool threeDimensional) => threeDimensional ? value.ToString() : value.Plane.ToString();

        public IConvolutionalLayer Replicate(ReplicaContext context) => new TransposedConvolutionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        /// <summary>
        /// Frames, rows and columns of the kernel; one frame for a 2-D layer
        /// </summary>
        public Triple Kernel { get; }

        public int KernelHeight => Kernel.Height;

        public int KernelWidth => Kernel.Width;

        public Triple Stride { get; }

        public Triple Padding { get; }

        /// <summary>
        /// Frames, rows and columns added at the back, bottom and right of the output
        /// </summary>
        public Triple OutputPadding { get; }

        /// <summary>
        /// Whether the layer is what <c>TransposedConvolution3DLayerSettings</c> builds
        /// </summary>
        public bool IsThreeDimensional { get; }

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in input channel, filter, kernel frame, kernel row, kernel column order (as in ONNX ConvTranspose)
        /// </summary>
        public Parameters Weights { get; }

        /// <summary>
        /// One bias per filter, or null without bias
        /// </summary>
        public Parameters Biases { get; }

        private int WeightIndex(int channel, int filter, int frame, int row, int column)
        {
            return (((((((channel * OutputShape.Channels) + filter) * Kernel.Depth) + frame) * Kernel.Height) + row) * Kernel.Width) + column;
        }

        /// <summary>
        /// Weight by weight: weight[c, f, kd, ky, kx] scales input channel c and adds it to output channel f shifted by
        /// the kernel position, so with stride 1 a row of inputs adds to a contiguous row of outputs
        /// </summary>
        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            Shape output = OutputShape;
            var sums = new Quad[output.Size];
            int positions = output.Positions;
            Quad[] weights = Weights.Values;

            if (Biases != null)
            {
                for (int f = 0; f < output.Channels; f++) Array.Fill(sums, Biases.Values[f], f * positions, positions);
            }

            for (int c = 0; c < InputShape.Channels; c++)
            {
                for (int f = 0; f < output.Channels; f++)
                {
                    for (int kd = 0; kd < Kernel.Depth; kd++)
                    {
                        (int firstFrame, int lastFrame) = VectorMath.ConvolutionRange(kd, Stride.Depth, Padding.Depth, output.Depth, InputShape.Depth);
                        for (int ky = 0; ky < Kernel.Height; ky++)
                        {
                            (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride.Height, Padding.Height, output.Height, InputShape.Height);
                            for (int kx = 0; kx < Kernel.Width; kx++)
                            {
                                (int first, int last) = VectorMath.ConvolutionRange(kx, Stride.Width, Padding.Width, output.Width, InputShape.Width);
                                if (first > last) continue;

                                Quad weight = weights[WeightIndex(c, f, kd, ky, kx)];
                                for (int iz = firstFrame; iz <= lastFrame; iz++)
                                {
                                    int oz = (iz * Stride.Depth) - Padding.Depth + kd;
                                    for (int iy = firstRow; iy <= lastRow; iy++)
                                    {
                                        int oy = (iy * Stride.Height) - Padding.Height + ky;
                                        int source = InputShape.Index(c, iz, iy, first), target = output.Index(f, oz, oy, (first * Stride.Width) - Padding.Width + kx);
                                        if (Stride.Width == 1)
                                        {
                                            VectorMath.Axpy(weight, input.AsSpan(source, last - first + 1), sums.AsSpan(target, last - first + 1));
                                            continue;
                                        }

                                        for (int ix = first; ix <= last; ix++, target += Stride.Width) sums[target] += input[source++] * weight;
                                    }
                                }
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
            int positions = output.Positions;
            Quad[] weights = Weights.Values;
            var inputGradient = new Quad[InputShape.Size];
            Quad[] weightGradients = weightGradientBuffer ??= new Quad[weights.Length];

            for (int c = 0; c < InputShape.Channels; c++)
            {
                for (int f = 0; f < output.Channels; f++)
                {
                    for (int kd = 0; kd < Kernel.Depth; kd++)
                    {
                        (int firstFrame, int lastFrame) = VectorMath.ConvolutionRange(kd, Stride.Depth, Padding.Depth, output.Depth, InputShape.Depth);
                        for (int ky = 0; ky < Kernel.Height; ky++)
                        {
                            (int firstRow, int lastRow) = VectorMath.ConvolutionRange(ky, Stride.Height, Padding.Height, output.Height, InputShape.Height);
                            for (int kx = 0; kx < Kernel.Width; kx++)
                            {
                                int weightIndex = WeightIndex(c, f, kd, ky, kx);
                                (int first, int last) = VectorMath.ConvolutionRange(kx, Stride.Width, Padding.Width, output.Width, InputShape.Width);
                                Quad weight = weights[weightIndex];
                                Quad weightGradient = 0;

                                for (int iz = firstFrame; first <= last && iz <= lastFrame; iz++)
                                {
                                    int oz = (iz * Stride.Depth) - Padding.Depth + kd;
                                    for (int iy = firstRow; iy <= lastRow; iy++)
                                    {
                                        int oy = (iy * Stride.Height) - Padding.Height + ky;
                                        int source = InputShape.Index(c, iz, iy, first), at = output.Index(f, oz, oy, (first * Stride.Width) - Padding.Width + kx);
                                        if (Stride.Width == 1)
                                        {
                                            int count = last - first + 1;
                                            for (int i = 0; i < count; i++) weightGradient += gradient[at + i] * lastInput[source + i];
                                            VectorMath.Axpy(weight, gradient.AsSpan(at, count), inputGradient.AsSpan(source, count));
                                            continue;
                                        }

                                        for (int ix = first; ix <= last; ix++, source++, at += Stride.Width)
                                        {
                                            weightGradient += gradient[at] * lastInput[source];
                                            inputGradient[source] += gradient[at] * weight;
                                        }
                                    }
                                }

                                // also 0 for a kernel position that never reaches the output
                                weightGradients[weightIndex] = weightGradient;
                            }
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
