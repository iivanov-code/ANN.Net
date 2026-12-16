using System;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Enlarges every channel by whole factors without weights. Every output reads at most two frames, two rows and two
    /// columns of the input with weights that only depend on its position, so the layer keeps them in a table per axis.
    /// 2-D upsampling (nearest or bilinear) keeps the single frame of an image; 3-D upsampling (nearest or trilinear)
    /// also enlarges the depth
    /// </summary>
    [Serializable]
    internal sealed class UpsamplingLayer : IConvolutionalLayer
    {
        private readonly Axis frames;
        private readonly Axis rows;
        private readonly Axis columns;

        /// <summary>
        /// 2-D upsampling of an image
        /// </summary>
        public UpsamplingLayer(Shape inputShape, Pair scale, UpsamplingMode mode)
            : this(inputShape, Triple.Planar(1, scale), mode, false)
        {
        }

        /// <param name="threeDimensional">Whether the layer is what <c>Upsampling3DLayerSettings</c> builds</param>
        public UpsamplingLayer(Shape inputShape, Triple scale, UpsamplingMode mode, bool threeDimensional)
        {
            if (!scale.All(x => x >= 1)) throw new ArgumentOutOfRangeException(nameof(scale), threeDimensional ? scale.ToString() : scale.Plane.ToString(), "Must be at least 1");
            if (!Enum.IsDefined(mode)) throw new ArgumentOutOfRangeException(nameof(mode), mode, "Unknown upsampling mode");
            if (threeDimensional && mode == UpsamplingMode.Bilinear)
                throw new ArgumentOutOfRangeException(nameof(mode), mode, "3-D upsampling is nearest or trilinear");
            if (!threeDimensional && mode == UpsamplingMode.Trilinear)
                throw new ArgumentOutOfRangeException(nameof(mode), mode, "Trilinear upsampling needs 3-D upsampling; 2-D upsampling is nearest or bilinear");
            if (!threeDimensional && scale.Depth != 1) throw new ArgumentException("2-D upsampling has no depth; use 3-D upsampling", nameof(scale));
            if (!threeDimensional && inputShape.Depth != 1)
                throw new ArgumentException($"2-D layers need an input one frame deep, not the {inputShape} volume; use 3-D layers for volumes", nameof(inputShape));

            InputShape = inputShape;
            OutputShape = new Shape(inputShape.Channels, checked(inputShape.Depth * scale.Depth), checked(inputShape.Height * scale.Height),
                                    checked(inputShape.Width * scale.Width));
            Scale = scale;
            Mode = mode;
            IsThreeDimensional = threeDimensional;
            UpsamplingMode axes = mode == UpsamplingMode.Nearest ? UpsamplingMode.Nearest : UpsamplingMode.Bilinear;
            frames = new Axis(inputShape.Depth, scale.Depth, axes);
            rows = new Axis(inputShape.Height, scale.Height, axes);
            columns = new Axis(inputShape.Width, scale.Width, axes);
        }

        public IConvolutionalLayer Replicate(Optimizers.ReplicaContext context) => this;

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public Triple Scale { get; }

        public UpsamplingMode Mode { get; }

        /// <summary>
        /// Whether the layer is what <c>Upsampling3DLayerSettings</c> builds
        /// </summary>
        public bool IsThreeDimensional { get; }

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
            int plane = InputShape.Height * InputShape.Width;
            bool trilinear = Mode == UpsamplingMode.Trilinear;
            float[] behind = trilinear ? new float[output.Width] : null;
            for (int c = 0; c < output.Channels; c++)
            {
                for (int oz = 0; oz < output.Depth; oz++)
                {
                    int front = ((c * InputShape.Depth) + frames.First[oz]) * plane, back = ((c * InputShape.Depth) + frames.Second[oz]) * plane;
                    float near = frames.FirstWeight[oz], far = frames.SecondWeight[oz];
                    for (int oy = 0; oy < output.Height; oy++)
                    {
                        int at = output.Index(c, oz, oy, 0);
                        Row(input, result.AsSpan(at, output.Width), front, oy);
                        if (!trilinear) continue;

                        // the two frames mixed by depth
                        Span<float> row = result.AsSpan(at, output.Width);
                        Row(input, behind, back, oy);
                        for (int ox = 0; ox < output.Width; ox++) row[ox] = (row[ox] * near) + (behind[ox] * far);
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// Output row <paramref name="oy"/> of the frame of the input that starts at <paramref name="frame"/>
        /// </summary>
        private void Row(ReadOnlySpan<float> input, Span<float> result, int frame, int oy)
        {
            int width = InputShape.Width;
            int top = frame + (rows.First[oy] * width), bottom = frame + (rows.Second[oy] * width);
            float upper = rows.FirstWeight[oy], lower = rows.SecondWeight[oy];
            for (int ox = 0; ox < result.Length; ox++)
            {
                int left = columns.First[ox], right = columns.Second[ox];
                if (Mode == UpsamplingMode.Nearest)
                {
                    result[ox] = input[top + left];
                    continue;
                }

                float near = columns.FirstWeight[ox], far = columns.SecondWeight[ox];
                result[ox] = (((input[top + left] * near) + (input[top + right] * far)) * upper)
                           + (((input[bottom + left] * near) + (input[bottom + right] * far)) * lower);
            }
        }

        /// <summary>
        /// Every output gradient goes back to the input values it read, by the same weights
        /// </summary>
        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            Shape output = OutputShape;
            var gradient = new float[InputShape.Size];
            int plane = InputShape.Height * InputShape.Width;
            bool trilinear = Mode == UpsamplingMode.Trilinear;
            for (int c = 0; c < output.Channels; c++)
            {
                for (int oz = 0; oz < output.Depth; oz++)
                {
                    int front = ((c * InputShape.Depth) + frames.First[oz]) * plane, back = ((c * InputShape.Depth) + frames.Second[oz]) * plane;
                    float near = trilinear ? frames.FirstWeight[oz] : 1, far = frames.SecondWeight[oz];
                    for (int oy = 0; oy < output.Height; oy++)
                    {
                        int at = output.Index(c, oz, oy, 0);
                        BackRow(outputGradient, at, gradient, front, oy, near);
                        if (trilinear) BackRow(outputGradient, at, gradient, back, oy, far);
                    }
                }
            }

            return Array.ConvertAll(gradient, x => (Quad)x);
        }

        /// <summary>
        /// Adds output row <paramref name="oy"/>'s gradient, times <paramref name="share"/>, to the frame of the input
        /// that starts at <paramref name="frame"/>
        /// </summary>
        private void BackRow(Quad[] outputGradient, int at, float[] gradient, int frame, int oy, float share)
        {
            int width = InputShape.Width;
            int top = frame + (rows.First[oy] * width), bottom = frame + (rows.Second[oy] * width);
            float upper = rows.FirstWeight[oy], lower = rows.SecondWeight[oy];
            for (int ox = 0; ox < OutputShape.Width; ox++)
            {
                float g = (float)outputGradient[at + ox] * share;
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

        /// <summary>
        /// The two input positions every output position of one axis reads, and their weights
        /// </summary>
        [Serializable]
        private sealed class Axis
        {
            /// <param name="mode">Nearest, or Bilinear for linear interpolation along this axis</param>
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
