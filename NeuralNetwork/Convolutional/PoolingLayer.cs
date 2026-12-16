using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Max or average pooling of every channel over windows of size.Height x size.Width, or size.Depth x size.Height x
    /// size.Width for 3-D pooling. Padding positions never count: max pooling ignores them and average pooling divides by
    /// the number of real positions in the window
    /// </summary>
    [Serializable]
    internal sealed class PoolingLayer : IConvolutionalLayer
    {
        private int[] maxIndexes;

        /// <summary>
        /// 2-D pooling of an image
        /// </summary>
        public PoolingLayer(Shape inputShape, PoolingType type, Pair size, Pair stride, Pair padding = default)
            : this(inputShape, type, Triple.Planar(1, size), Triple.Planar(1, stride), Triple.Planar(0, padding), false)
        {
        }

        /// <param name="threeDimensional">Whether the layer is what <c>Pooling3DLayerSettings</c> builds; 2-D pooling
        /// needs an input one frame deep and windows without depth</param>
        public PoolingLayer(Shape inputShape, PoolingType type, Triple size, Triple stride, Triple padding, bool threeDimensional)
        {
            string window = threeDimensional ? $"{size.Depth}x{size.Height}x{size.Width}" : $"{size.Height}x{size.Width}";
            if (!size.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(size), Describe(size, threeDimensional), "Must be at least 1");
            if (!stride.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(stride), Describe(stride, threeDimensional), "Must be at least 1");
            if (!padding.All(x => x >= 0) || padding.Depth >= size.Depth || padding.Height >= size.Height || padding.Width >= size.Width)
                throw new ArgumentOutOfRangeException(nameof(padding), Describe(padding, threeDimensional), "Must be at least 0 and smaller than the window");
            if (!threeDimensional && (size.Depth != 1 || stride.Depth != 1 || padding.Depth != 0))
                throw new ArgumentException("2-D pooling has no depth; use 3-D pooling", nameof(size));
            if (!threeDimensional && inputShape.Depth != 1)
                throw new ArgumentException($"2-D layers need an input one frame deep, not the {inputShape} volume; use 3-D layers for volumes", nameof(inputShape));
            if (size.Depth > inputShape.Depth + (2 * padding.Depth) || size.Height > inputShape.Height + (2 * padding.Height)
                || size.Width > inputShape.Width + (2 * padding.Width))
                throw new ArgumentException($"A {window} pooling window does not fit the {inputShape} input");

            InputShape = inputShape;
            OutputShape = new Shape(inputShape.Channels,
                                    ((inputShape.Depth + (2 * padding.Depth) - size.Depth) / stride.Depth) + 1,
                                    ((inputShape.Height + (2 * padding.Height) - size.Height) / stride.Height) + 1,
                                    ((inputShape.Width + (2 * padding.Width) - size.Width) / stride.Width) + 1);
            Type = type;
            Size = size;
            Stride = stride;
            Padding = padding;
            IsThreeDimensional = threeDimensional;
        }

        private static string Describe(Triple value, bool threeDimensional) => threeDimensional ? value.ToString() : value.Plane.ToString();

        public IConvolutionalLayer Replicate(Optimizers.ReplicaContext context) => new PoolingLayer(InputShape, Type, Size, Stride, Padding, IsThreeDimensional);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public PoolingType Type { get; }

        public Triple Size { get; }

        public Triple Stride { get; }

        public Triple Padding { get; }

        /// <summary>
        /// Whether the layer is what <c>Pooling3DLayerSettings</c> builds
        /// </summary>
        public bool IsThreeDimensional { get; }

        /// <summary>
        /// Whether the layer is what <c>Pooling1DLayerSettings</c> builds: windows one row high along a one-row input
        /// </summary>
        public bool IsOneDimensional => !IsThreeDimensional && !(Size.IsSquare && Stride.IsSquare && Padding.IsSquare);

        public Quad[] Propagate(Quad[] input)
        {
            Shape output = OutputShape;
            var values = new Quad[output.Size];

            // every index is written below before Backpropagate reads it
            if (maxIndexes?.Length != output.Size) maxIndexes = new int[output.Size];

            for (int c = 0; c < output.Channels; c++)
            {
                for (int od = 0; od < output.Depth; od++)
                {
                    for (int oy = 0; oy < output.Height; oy++)
                    {
                        for (int ox = 0; ox < output.Width; ox++)
                        {
                            int outputIndex = output.Index(c, od, oy, ox);
                            Quad max = Quad.NegativeInfinity, sum = 0;
                            int maxIndex = -1, count = 0;

                            for (int kd = 0; kd < Size.Depth; kd++)
                            {
                                int id = (od * Stride.Depth) - Padding.Depth + kd;
                                if (id < 0 || id >= InputShape.Depth) continue;

                                for (int ky = 0; ky < Size.Height; ky++)
                                {
                                    int iy = (oy * Stride.Height) - Padding.Height + ky;
                                    if (iy < 0 || iy >= InputShape.Height) continue;

                                    for (int kx = 0; kx < Size.Width; kx++)
                                    {
                                        int ix = (ox * Stride.Width) - Padding.Width + kx;
                                        if (ix < 0 || ix >= InputShape.Width) continue;

                                        int inputIndex = InputShape.Index(c, id, iy, ix);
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
                            }

                            maxIndexes[outputIndex] = maxIndex;
                            values[outputIndex] = Type == PoolingType.Max ? max : sum / count;
                        }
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
                for (int od = 0; od < output.Depth; od++)
                {
                    for (int oy = 0; oy < output.Height; oy++)
                    {
                        for (int ox = 0; ox < output.Width; ox++)
                        {
                            int outputIndex = output.Index(c, od, oy, ox);
                            if (Type == PoolingType.Max)
                            {
                                // only the maximum influenced the output
                                inputGradient[maxIndexes[outputIndex]] += outputGradient[outputIndex];
                                continue;
                            }

                            // the window's real positions: frames times rows times columns inside the input
                            int front = (od * Stride.Depth) - Padding.Depth, top = (oy * Stride.Height) - Padding.Height, left = (ox * Stride.Width) - Padding.Width;
                            int firstFrame = Math.Max(0, -front), lastFrame = Math.Min(Size.Depth, InputShape.Depth - front);
                            int firstRow = Math.Max(0, -top), lastRow = Math.Min(Size.Height, InputShape.Height - top);
                            int firstColumn = Math.Max(0, -left), lastColumn = Math.Min(Size.Width, InputShape.Width - left);
                            Quad share = outputGradient[outputIndex] / ((lastFrame - firstFrame) * (lastRow - firstRow) * (lastColumn - firstColumn));
                            for (int kd = firstFrame; kd < lastFrame; kd++)
                            {
                                for (int ky = firstRow; ky < lastRow; ky++)
                                {
                                    for (int kx = firstColumn; kx < lastColumn; kx++)
                                    {
                                        inputGradient[InputShape.Index(c, front + kd, top + ky, left + kx)] += share;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return inputGradient;
        }
    }
}
