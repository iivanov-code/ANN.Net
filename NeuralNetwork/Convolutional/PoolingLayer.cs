using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Max or average pooling of every channel over windows of size.Height x size.Width. Padding positions never count:
    /// max pooling ignores them and average pooling divides by the number of real positions in the window
    /// </summary>
    [Serializable]
    internal sealed class PoolingLayer : IConvolutionalLayer
    {
        private int[] maxIndexes;

        public PoolingLayer(Shape inputShape, PoolingType type, Pair size, Pair stride, Pair padding = default)
        {
            if (size.Height < 1 || size.Width < 1) throw new ArgumentOutOfRangeException(nameof(size), size, "Must be at least 1");
            if (stride.Height < 1 || stride.Width < 1) throw new ArgumentOutOfRangeException(nameof(stride), stride, "Must be at least 1");
            if (padding.Height < 0 || padding.Width < 0 || padding.Height >= size.Height || padding.Width >= size.Width)
                throw new ArgumentOutOfRangeException(nameof(padding), padding, "Must be at least 0 and smaller than the window");
            if (size.Height > inputShape.Height + (2 * padding.Height) || size.Width > inputShape.Width + (2 * padding.Width))
                throw new ArgumentException($"A {size.Height}x{size.Width} pooling window does not fit the {inputShape} input");

            InputShape = inputShape;
            OutputShape = new Shape(inputShape.Channels,
                                    ((inputShape.Height + (2 * padding.Height) - size.Height) / stride.Height) + 1,
                                    ((inputShape.Width + (2 * padding.Width) - size.Width) / stride.Width) + 1);
            Type = type;
            Size = size;
            Stride = stride;
            Padding = padding;
        }

        public IConvolutionalLayer Replicate(Optimizers.ReplicaContext context) => new PoolingLayer(InputShape, Type, Size, Stride, Padding);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public PoolingType Type { get; }

        public Pair Size { get; }

        public Pair Stride { get; }

        public Pair Padding { get; }

        /// <summary>
        /// Whether the layer is what <c>Pooling1DLayerSettings</c> builds: windows one row high along a one-row input
        /// </summary>
        public bool IsOneDimensional => !(Size.IsSquare && Stride.IsSquare && Padding.IsSquare);

        public Quad[] Propagate(Quad[] input)
        {
            Shape output = OutputShape;
            var values = new Quad[output.Size];
            maxIndexes = new int[output.Size];

            for (int c = 0; c < output.Channels; c++)
            {
                for (int oy = 0; oy < output.Height; oy++)
                {
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        int outputIndex = output.Index(c, oy, ox);
                        Quad max = Quad.NegativeInfinity, sum = 0;
                        int maxIndex = -1, count = 0;

                        for (int ky = 0; ky < Size.Height; ky++)
                        {
                            int iy = (oy * Stride.Height) - Padding.Height + ky;
                            if (iy < 0 || iy >= InputShape.Height) continue;

                            for (int kx = 0; kx < Size.Width; kx++)
                            {
                                int ix = (ox * Stride.Width) - Padding.Width + kx;
                                if (ix < 0 || ix >= InputShape.Width) continue;

                                int inputIndex = InputShape.Index(c, iy, ix);
                                Quad value = input[inputIndex];
                                sum += value;
                                count++;
                                if (maxIndex < 0 || value > max)
                                {
                                    max = value;
                                    maxIndex = inputIndex;
                                }
                            }
                        }

                        maxIndexes[outputIndex] = maxIndex;
                        values[outputIndex] = Type == PoolingType.Max ? max : sum / count;
                    }
                }
            }

            return values;
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (maxIndexes == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Shape output = OutputShape;
            var inputGradient = new Quad[InputShape.Size];

            for (int c = 0; c < output.Channels; c++)
            {
                for (int oy = 0; oy < output.Height; oy++)
                {
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        int outputIndex = output.Index(c, oy, ox);
                        if (Type == PoolingType.Max)
                        {
                            // only the maximum influenced the output
                            inputGradient[maxIndexes[outputIndex]] += outputGradient[outputIndex];
                            continue;
                        }

                        // the window's real positions: rows times columns inside the input
                        int top = (oy * Stride.Height) - Padding.Height, left = (ox * Stride.Width) - Padding.Width;
                        int firstRow = Math.Max(0, -top), lastRow = Math.Min(Size.Height, InputShape.Height - top);
                        int firstColumn = Math.Max(0, -left), lastColumn = Math.Min(Size.Width, InputShape.Width - left);
                        Quad share = outputGradient[outputIndex] / ((lastRow - firstRow) * (lastColumn - firstColumn));
                        for (int ky = firstRow; ky < lastRow; ky++)
                        {
                            for (int kx = firstColumn; kx < lastColumn; kx++)
                            {
                                inputGradient[InputShape.Index(c, top + ky, left + kx)] += share;
                            }
                        }
                    }
                }
            }

            return inputGradient;
        }
    }
}
