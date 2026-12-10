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
    /// 2-D convolution with zero padding; every filter has one weight per input channel of its group and kernel
    /// position, shared by all output positions, and one bias. The input channels and the filters are split into
    /// <see cref="Groups"/> equal groups, and every filter reads only the channels of its group: one group is an
    /// ordinary convolution, as many groups as channels a depthwise one. Kernel position (ky, kx) reads the input
    /// <see cref="Dilation"/> rows and columns apart
    /// </summary>
    [Serializable]
    internal sealed class ConvolutionLayer : IConvolutionalLayer
    {
        private readonly Activation activation;
        private Quad[] lastInput;

        public ConvolutionLayer(Shape inputShape, int filters, int kernelHeight, int kernelWidth, Pair stride, Pair padding,
                                ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                ICollection<LearningRateOptimizer> optimizers, bool useBias = true, Pair? dilation = null, int groups = 1)
        {
            Pair spacing = dilation ?? 1;
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (kernelHeight < 1 || kernelWidth < 1) throw new ArgumentOutOfRangeException(nameof(kernelHeight), "The kernel must be at least 1 x 1");
            if (stride.Height < 1 || stride.Width < 1) throw new ArgumentOutOfRangeException(nameof(stride), stride, "Must be at least 1");
            if (spacing.Height < 1 || spacing.Width < 1) throw new ArgumentOutOfRangeException(nameof(dilation), spacing, "Must be at least 1");
            if (groups < 1 || inputShape.Channels % groups != 0 || filters % groups != 0)
                throw new ArgumentOutOfRangeException(nameof(groups), groups, $"Must divide both the {inputShape.Channels} input channels and the {filters} filters");

            // the rows and columns a kernel covers, with the gaps of its dilation
            int extentHeight = (spacing.Height * (kernelHeight - 1)) + 1, extentWidth = (spacing.Width * (kernelWidth - 1)) + 1;
            if (padding.Height < 0 || padding.Width < 0 || padding.Height >= extentHeight || padding.Width >= extentWidth)
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Must be at least 0 and smaller than the kernel");
            if (inputShape.Height + (2 * padding.Height) < extentHeight || inputShape.Width + (2 * padding.Width) < extentWidth)
                throw new ArgumentException($"A {kernelHeight}x{kernelWidth} kernel with dilation {spacing} does not fit the {inputShape} input");

            int outputHeight = ((inputShape.Height + (2 * padding.Height) - extentHeight) / stride.Height) + 1;
            int outputWidth = ((inputShape.Width + (2 * padding.Width) - extentWidth) / stride.Width) + 1;

            InputShape = inputShape;
            OutputShape = new Shape(filters, outputHeight, outputWidth);
            KernelHeight = kernelHeight;
            KernelWidth = kernelWidth;
            Stride = stride;
            Padding = padding;
            Dilation = spacing;
            Groups = groups;
            activation = new Activation(activationType);

            int fanIn = ChannelsPerGroup * kernelHeight * kernelWidth;
            int fanOut = filters / groups * kernelHeight * kernelWidth;
            Weights = new Parameters(filters * fanIn, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, fanIn, fanOut),
                                     quantizationChannels: filters, quantizationStride: fanIn);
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
            Dilation = master.Dilation;
            Groups = master.Groups;
            activation = new Activation(master.ActivationType);
            Weights = new Parameters(master.Weights, context);
            Biases = master.Biases == null ? null : new Parameters(master.Biases, context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new ConvolutionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int KernelHeight { get; }

        public int KernelWidth { get; }

        public Pair Stride { get; }

        public Pair Padding { get; }

        public Pair Dilation { get; }

        public int Groups { get; }

        /// <summary>
        /// Input channels every filter reads
        /// </summary>
        public int ChannelsPerGroup => InputShape.Channels / Groups;

        /// <summary>
        /// Whether the layer is what <c>Convolution1DLayerSettings</c> builds: a kernel one row high that only moves
        /// along the columns of a one-row input
        /// </summary>
        public bool IsOneDimensional => !(Stride.IsSquare && Padding.IsSquare && Dilation.IsSquare);

        public ActivationTypes ActivationType => activation.Type;

        /// <summary>
        /// Weights in filter, channel of its group, kernel row, kernel column order (as in ONNX)
        /// </summary>
        public Parameters Weights { get; }

        /// <summary>
        /// One bias per filter, or null for a convolution without bias
        /// </summary>
        public Parameters Biases { get; }

        private int WeightIndex(int filter, int channel, int row, int column)
        {
            return (((((filter * ChannelsPerGroup) + channel) * KernelHeight) + row) * KernelWidth) + column;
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

            int filtersPerGroup = output.Channels / Groups, channels = ChannelsPerGroup;
            for (int f = 0; f < output.Channels; f++)
            {
                if (Biases != null) Array.Fill(sums, Biases.Values[f], f * positions, positions);

                int firstChannel = f / filtersPerGroup * channels;
                for (int c = 0; c < channels; c++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        int rowOffset = ky * Dilation.Height;
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(rowOffset, Stride.Height, Padding.Height, InputShape.Height, output.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            int columnOffset = kx * Dilation.Width;
                            (int first, int last) = VectorMath.ConvolutionRange(columnOffset, Stride.Width, Padding.Width, InputShape.Width, output.Width);
                            if (first > last) continue;

                            Quad weight = weights[WeightIndex(f, c, ky, kx)];
                            for (int oy = firstRow; oy <= lastRow; oy++)
                            {
                                int iy = (oy * Stride.Height) - Padding.Height + rowOffset;
                                int target = output.Index(f, oy, first), source = InputShape.Index(firstChannel + c, iy, (first * Stride.Width) - Padding.Width + columnOffset);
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

            int filtersPerGroup = output.Channels / Groups, channels = ChannelsPerGroup;
            for (int f = 0; f < output.Channels; f++)
            {
                int firstChannel = f / filtersPerGroup * channels;
                for (int c = 0; c < channels; c++)
                {
                    for (int ky = 0; ky < KernelHeight; ky++)
                    {
                        int rowOffset = ky * Dilation.Height;
                        (int firstRow, int lastRow) = VectorMath.ConvolutionRange(rowOffset, Stride.Height, Padding.Height, InputShape.Height, output.Height);
                        for (int kx = 0; kx < KernelWidth; kx++)
                        {
                            int weightIndex = WeightIndex(f, c, ky, kx);
                            int columnOffset = kx * Dilation.Width;
                            (int first, int last) = VectorMath.ConvolutionRange(columnOffset, Stride.Width, Padding.Width, InputShape.Width, output.Width);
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
                                int iy = (oy * Stride.Height) - Padding.Height + rowOffset;
                                int at = output.Index(f, oy, first), source = InputShape.Index(firstChannel + c, iy, (first * Stride.Width) - Padding.Width + columnOffset);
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
