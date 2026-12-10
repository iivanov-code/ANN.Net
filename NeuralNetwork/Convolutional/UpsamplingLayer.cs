using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Enlarges every channel by whole factors without weights. Every output reads at most two rows and two columns of
    /// the input with weights that only depend on its position, so the layer keeps them in a table per axis
    /// </summary>
    [Serializable]
    internal sealed class UpsamplingLayer : IConvolutionalLayer
    {
        private readonly Axis rows;
        private readonly Axis columns;

        public UpsamplingLayer(Shape inputShape, Pair scale, UpsamplingMode mode)
        {
            if (scale.Height < 1 || scale.Width < 1) throw new ArgumentOutOfRangeException(nameof(scale), scale, "Must be at least 1");
            if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown upsampling mode");

            InputShape = inputShape;
            OutputShape = new Shape(inputShape.Channels, checked(inputShape.Height * scale.Height), checked(inputShape.Width * scale.Width));
            Scale = scale;
            Mode = mode;
            rows = new Axis(inputShape.Height, scale.Height, mode);
            columns = new Axis(inputShape.Width, scale.Width, mode);
        }

        public IConvolutionalLayer Replicate(Optimizers.ReplicaContext context) => this;

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public Pair Scale { get; }

        public UpsamplingMode Mode { get; }

        public Quad[] Propagate(Quad[] input)
        {
            float[] values = Array.ConvertAll(input, x => (float)x);
            return Array.ConvertAll(Run(values), x => (Quad)x);
        }

        /// <summary>
        /// The computation of <see cref="Propagate"/> on floats, which compact networks share
        /// </summary>
        public float[] Run(ReadOnlySpan<float> input)
        {
            Shape output = OutputShape;
            var result = new float[output.Size];
            int height = InputShape.Height, width = InputShape.Width;
            for (int c = 0; c < output.Channels; c++)
            {
                int channel = c * height * width;
                for (int oy = 0; oy < output.Height; oy++)
                {
                    int top = channel + (rows.First[oy] * width), bottom = channel + (rows.Second[oy] * width);
                    float upper = rows.FirstWeight[oy], lower = rows.SecondWeight[oy];
                    int at = output.Index(c, oy, 0);
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        int left = columns.First[ox], right = columns.Second[ox];
                        if (Mode == UpsamplingMode.Nearest)
                        {
                            result[at + ox] = input[top + left];
                            continue;
                        }

                        float near = columns.FirstWeight[ox], far = columns.SecondWeight[ox];
                        result[at + ox] = (((input[top + left] * near) + (input[top + right] * far)) * upper)
                                        + (((input[bottom + left] * near) + (input[bottom + right] * far)) * lower);
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// Every output gradient goes back to the input values it read, by the same weights
        /// </summary>
        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            Shape output = OutputShape;
            var gradient = new float[InputShape.Size];
            int height = InputShape.Height, width = InputShape.Width;
            for (int c = 0; c < output.Channels; c++)
            {
                int channel = c * height * width;
                for (int oy = 0; oy < output.Height; oy++)
                {
                    int top = channel + (rows.First[oy] * width), bottom = channel + (rows.Second[oy] * width);
                    float upper = rows.FirstWeight[oy], lower = rows.SecondWeight[oy];
                    int at = output.Index(c, oy, 0);
                    for (int ox = 0; ox < output.Width; ox++)
                    {
                        float g = outputGradient[at + ox];
                        int left = columns.First[ox], right = columns.Second[ox];
                        if (Mode == UpsamplingMode.Nearest)
                        {
                            gradient[top + left] += g;
                            continue;
                        }

                        float near = columns.FirstWeight[ox], far = columns.SecondWeight[ox];
                        gradient[top + left] += g * upper * near;
                        gradient[top + right] += g * upper * far;
                        gradient[bottom + left] += g * lower * near;
                        gradient[bottom + right] += g * lower * far;
                    }
                }
            }

            return Array.ConvertAll(gradient, x => (Quad)x);
        }

        /// <summary>
        /// The two input positions every output position of one axis reads, and their weights
        /// </summary>
        [Serializable]
        private sealed class Axis
        {
            public Axis(int length, int scale, UpsamplingMode mode)
            {
                int outputs = length * scale;
                First = new int[outputs];
                Second = new int[outputs];
                FirstWeight = new float[outputs];
                SecondWeight = new float[outputs];
                float ratio = 1f / scale;
                for (int o = 0; o < outputs; o++)
                {
                    if (mode == UpsamplingMode.Nearest)
                    {
                        First[o] = Second[o] = o / scale;
                        FirstWeight[o] = 1;
                        continue;
                    }

                    // the center of output o in input coordinates, not before the first input
                    float source = Math.Max((ratio * (o + 0.5f)) - 0.5f, 0);
                    int first = Math.Min((int)source, length - 1);
                    First[o] = first;
                    Second[o] = Math.Min(first + 1, length - 1);
                    SecondWeight[o] = source - first;
                    FirstWeight[o] = 1 - SecondWeight[o];
                }
            }

            public int[] First { get; }

            public int[] Second { get; }

            public float[] FirstWeight { get; }

            public float[] SecondWeight { get; }
        }
    }
}
