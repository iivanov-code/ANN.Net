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
    /// 2-D or 3-D convolution with zero padding; every filter has one weight per input channel of its group and kernel
    /// position, shared by all output positions, and one bias. The input channels and the filters are split into
    /// <see cref="Groups"/> equal groups, and every filter reads only the channels of its group: one group is an
    /// ordinary convolution, as many groups as channels a depthwise one. Kernel position (kd, ky, kx) reads the input
    /// <see cref="Dilation"/> frames, rows and columns apart. A 2-D convolution is a 3-D one whose kernel is one frame
    /// deep, over an image one frame deep
    /// </summary>
    [Serializable]
    internal sealed class ConvolutionLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        /// <summary>
        /// 2-D convolution of an image
        /// </summary>
        public ConvolutionLayer(Shape inputShape, int filters, int kernelHeight, int kernelWidth, Pair stride, Pair padding,
                                ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                ICollection<LearningRateOptimizer> optimizers, bool useBias = true, Pair? dilation = null, int groups = 1)
            : this(inputShape, filters, new Triple(1, kernelHeight, kernelWidth), Triple.Planar(1, stride), Triple.Planar(0, padding),
                   Triple.Planar(1, dilation ?? 1), groups, false, activationType, optimizerType, initializationType, optimizers, useBias)
        {
        }

        /// <param name="threeDimensional">Whether the layer is what <c>Convolution3DLayerSettings</c> builds; a 2-D
        /// layer needs an input one frame deep and a kernel without depth</param>
        public ConvolutionLayer(Shape inputShape, int filters, Triple kernel, Triple stride, Triple padding, Triple dilation, int groups, bool threeDimensional,
                                ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                ICollection<LearningRateOptimizer> optimizers, bool useBias = true)
        {
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (!kernel.All(x => x >= 1))
                throw new ArgumentOutOfRangeException(nameof(kernel), threeDimensional ? "The kernel must be at least 1 x 1 x 1" : "The kernel must be at least 1 x 1");
            if (!stride.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(stride), Describe(stride, threeDimensional), "Must be at least 1");
            if (!dilation.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(dilation), Describe(dilation, threeDimensional), "Must be at least 1");
            if (groups < 1 || inputShape.Channels % groups != 0 || filters % groups != 0)
                throw new ArgumentOutOfRangeException(nameof(groups), groups, $"Must divide both the {inputShape.Channels} input channels and the {filters} filters");
            if (!threeDimensional && (kernel.Depth != 1 || stride.Depth != 1 || padding.Depth != 0 || dilation.Depth != 1))
                throw new ArgumentException("A 2-D convolution has no depth; use a 3-D convolution", nameof(kernel));
            if (!threeDimensional && inputShape.Depth != 1)
                throw new ArgumentException($"2-D layers need an input one frame deep, not the {inputShape} volume; use 3-D layers for volumes", nameof(inputShape));

            // the frames, rows and columns a kernel covers, with the gaps of its dilation
            var extent = new Triple((dilation.Depth * (kernel.Depth - 1)) + 1, (dilation.Height * (kernel.Height - 1)) + 1, (dilation.Width * (kernel.Width - 1)) + 1);
            if (padding.Depth < 0 || padding.Height < 0 || padding.Width < 0 || padding.Depth >= extent.Depth || padding.Height >= extent.Height || padding.Width >= extent.Width)
                throw new ArgumentOutOfRangeException(nameof(padding), Describe(padding, threeDimensional), "Must be at least 0 and smaller than the kernel");
            if (inputShape.Depth + (2 * padding.Depth) < extent.Depth || inputShape.Height + (2 * padding.Height) < extent.Height
                || inputShape.Width + (2 * padding.Width) < extent.Width)
            {
                throw new ArgumentException(threeDimensional
                    ? $"A {kernel.Depth}x{kernel.Height}x{kernel.Width} kernel with dilation {dilation} does not fit the {inputShape} input"
                    : $"A {kernel.Height}x{kernel.Width} kernel with dilation {dilation.Plane} does not fit the {inputShape} input");
            }

            InputShape = inputShape;
            OutputShape = new Shape(filters,
                                    ((inputShape.Depth + (2 * padding.Depth) - extent.Depth) / stride.Depth) + 1,
                                    ((inputShape.Height + (2 * padding.Height) - extent.Height) / stride.Height) + 1,
                                    ((inputShape.Width + (2 * padding.Width) - extent.Width) / stride.Width) + 1);
            Kernel = kernel;
            Stride = stride;
            Padding = padding;
            Dilation = dilation;
            Groups = groups;
            IsThreeDimensional = threeDimensional;
            activation = new Activation(activationType);

            int fanIn = ChannelsPerGroup * kernel.Volume;
            int fanOut = filters / groups * kernel.Volume;
            Weights = new Parameters(filters * fanIn, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut),
                                     quantizationChannels: filters, quantizationStride: fanIn);
            Biases = useBias ? new Parameters(filters, optimizerType, optimizers, () => 0) : null;
        }

        private ConvolutionLayer(ConvolutionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Kernel = master.Kernel;
            Stride = master.Stride;
            Padding = master.Padding;
            Dilation = master.Dilation;
            Groups = master.Groups;
            IsThreeDimensional = master.IsThreeDimensional;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context, "kernels");
            Biases = master.Biases == null ? null : new Parameters(master.Biases, context, "biases");
        }

        private static string Describe(Triple value, bool threeDimensional) => threeDimensional ? value.ToString() : value.Plane.ToString();

        public IConvolutionalLayer Replicate(ReplicaContext context) => new ConvolutionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        /// <summary>
        /// Frames, rows and columns of the kernel; one frame for a 2-D convolution
        /// </summary>
        public Triple Kernel { get; }

        public int KernelDepth => Kernel.Depth;

        public int KernelHeight => Kernel.Height;

        public int KernelWidth => Kernel.Width;

        public Triple Stride { get; }

        public Triple Padding { get; }

        public Triple Dilation { get; }

        public int Groups { get; }

        /// <summary>
        /// Whether the layer is what <c>Convolution3DLayerSettings</c> builds
        /// </summary>
        public bool IsThreeDimensional { get; }

        /// <summary>
        /// Input channels every filter reads
        /// </summary>
        public int ChannelsPerGroup => InputShape.Channels / Groups;

        /// <summary>
        /// Whether the layer is what <c>Convolution1DLayerSettings</c> builds: a kernel one row high that only moves
        /// along the columns of a one-row input
        /// </summary>
        public bool IsOneDimensional => !IsThreeDimensional && !(Stride.IsSquare && Padding.IsSquare && Dilation.IsSquare);

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in filter, channel of its group, kernel frame, kernel row, kernel column order (as in ONNX)
        /// </summary>
        public Parameters Weights { get; }

        /// <summary>
        /// One bias per filter, or null for a convolution without bias
        /// </summary>
        public Parameters Biases { get; }

        private int WeightIndex(int filter, int channel, int frame, int row, int column)
        {
            return (((((((filter * ChannelsPerGroup) + channel) * Kernel.Depth) + frame) * Kernel.Height) + row) * Kernel.Width) + column;
        }

        /// <summary>
        /// Every output starts with its bias and adds input · weight for the kernel positions in channel, kernel frame,
        /// kernel row, kernel column order; positions in the zero padding add nothing and are skipped. The loops run
        /// weight by weight, so a row of outputs takes one weight and, with stride 1, a contiguous row of inputs
        /// </summary>
        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            Shape output = OutputShape;
            var sums = new Quad[output.Size];
            int positions = output.Positions;
            Quad[] weights = Weights.Values;

            int filtersPerGroup = output.Channels / Groups, channels = ChannelsPerGroup;
            for (int f = 0; f < output.Channels; f++)
            {
                if (Biases != null) Array.Fill(sums, Biases.Values[f], f * positions, positions);

                int firstChannel = f / filtersPerGroup * channels;
                for (int c = 0; c < channels; c++)
                {
                    for (int kd = 0; kd < Kernel.Depth; kd++)
                    {
                        int frameOffset = kd * Dilation.Depth;
                        (int firstFrame, int lastFrame) = VectorMath.ConvolutionRange(frameOffset, Stride.Depth, Padding.Depth, InputShape.Depth, output.Depth);
                        for (int ky = 0; ky < Kernel.Height; ky++)
                        {
                            int rowOffset = ky * Dilation.Height;
                            (int firstRow, int lastRow) = VectorMath.ConvolutionRange(rowOffset, Stride.Height, Padding.Height, InputShape.Height, output.Height);
                            for (int kx = 0; kx < Kernel.Width; kx++)
                            {
                                int columnOffset = kx * Dilation.Width;
                                (int first, int last) = VectorMath.ConvolutionRange(columnOffset, Stride.Width, Padding.Width, InputShape.Width, output.Width);
                                if (first > last) continue;

                                Quad weight = weights[WeightIndex(f, c, kd, ky, kx)];
                                for (int od = firstFrame; od <= lastFrame; od++)
                                {
                                    int id = (od * Stride.Depth) - Padding.Depth + frameOffset;
                                    for (int oy = firstRow; oy <= lastRow; oy++)
                                    {
                                        int iy = (oy * Stride.Height) - Padding.Height + rowOffset;
                                        int target = output.Index(f, od, oy, first);
                                        int source = InputShape.Index(firstChannel + c, id, iy, (first * Stride.Width) - Padding.Width + columnOffset);
                                        if (Stride.Width == 1)
                                        {
                                            VectorMath.Axpy(weight, input.AsSpan(source, last - first + 1), sums.AsSpan(target, last - first + 1));
                                            continue;
                                        }

                                        for (int ox = first; ox <= last; ox++, source += Stride.Width) sums[target++] += input[source] * weight;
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
            Quad[] weightGradients = WeightGradients();

            int filtersPerGroup = output.Channels / Groups, channels = ChannelsPerGroup;
            for (int f = 0; f < output.Channels; f++)
            {
                int firstChannel = f / filtersPerGroup * channels;
                for (int c = 0; c < channels; c++)
                {
                    for (int kd = 0; kd < Kernel.Depth; kd++)
                    {
                        int frameOffset = kd * Dilation.Depth;
                        (int firstFrame, int lastFrame) = VectorMath.ConvolutionRange(frameOffset, Stride.Depth, Padding.Depth, InputShape.Depth, output.Depth);
                        for (int ky = 0; ky < Kernel.Height; ky++)
                        {
                            int rowOffset = ky * Dilation.Height;
                            (int firstRow, int lastRow) = VectorMath.ConvolutionRange(rowOffset, Stride.Height, Padding.Height, InputShape.Height, output.Height);
                            for (int kx = 0; kx < Kernel.Width; kx++)
                            {
                                int weightIndex = WeightIndex(f, c, kd, ky, kx);
                                int columnOffset = kx * Dilation.Width;
                                (int first, int last) = VectorMath.ConvolutionRange(columnOffset, Stride.Width, Padding.Width, InputShape.Width, output.Width);
                                if (first > last)
                                {
                                    // a kernel column that only ever covers padding
                                    weightGradients[weightIndex] = 0;
                                    continue;
                                }

                                // the weight gradient adds its products in output order, as when every output is visited in turn;
                                // a kernel frame or row that only covers padding keeps 0
                                Quad weight = weights[weightIndex];
                                Quad weightGradient = 0;
                                for (int od = firstFrame; od <= lastFrame; od++)
                                {
                                    int id = (od * Stride.Depth) - Padding.Depth + frameOffset;
                                    for (int oy = firstRow; oy <= lastRow; oy++)
                                    {
                                        int iy = (oy * Stride.Height) - Padding.Height + rowOffset;
                                        int at = output.Index(f, od, oy, first);
                                        int source = InputShape.Index(firstChannel + c, id, iy, (first * Stride.Width) - Padding.Width + columnOffset);
                                        if (Stride.Width == 1)
                                        {
                                            int count = last - first + 1;
                                            for (int i = 0; i < count; i++) weightGradient += gradient[at + i] * lastInput[source + i];
                                            VectorMath.Axpy(weight, gradient.AsSpan(at, count), inputGradient.AsSpan(source, count));
                                            continue;
                                        }

                                        for (int ox = first; ox <= last; ox++, at++, source += Stride.Width)
                                        {
                                            weightGradient += gradient[at] * lastInput[source];
                                            inputGradient[source] += gradient[at] * weight;
                                        }
                                    }
                                }

                                weightGradients[weightIndex] = weightGradient;
                            }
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
