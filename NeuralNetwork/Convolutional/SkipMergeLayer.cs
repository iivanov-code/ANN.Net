using System;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Merges the values an earlier layer saved (see <see cref="SkipPlan"/>) into the values of the layer before:
    /// concatenates their channels or adds them, after fitting the saved values to the current positions and taking some
    /// of their channels. The network passes the saved values with <see cref="Merge"/> and takes the gradient with
    /// respect to them from <see cref="Backpropagate(Quad[], out Quad[])"/>; it has no parameters
    /// </summary>
    [Serializable]
    internal sealed class SkipMergeLayer : IConvolutionalLayer
    {
        private readonly Activation activation;

        /// <summary>
        /// The saved values every aligned value reads; see <see cref="Map"/>
        /// </summary>
        private readonly int[] map;

        public SkipMergeLayer(Shape inputShape, Shape skipShape, int slot, string from, bool concatenate, bool skipFirst, SkipAlignment alignment,
                              int firstChannel, int channels, ActivationTypes activationType)
        {
            if (!Enum.IsDefined(alignment)) throw new ArgumentException($"Invalid alignment {alignment}", nameof(alignment));
            int count = channels == 0 ? skipShape.Channels - firstChannel : channels;
            if (firstChannel < 0 || channels < 0 || count < 1 || firstChannel + count > skipShape.Channels)
                throw new ArgumentException($"The values saved as {from} have {skipShape.Channels} channels, so channels {firstChannel} to {firstChannel + count - 1} cannot be merged",
                                            nameof(channels));

            CheckPositions(inputShape, skipShape, from, alignment);
            if (!concatenate && count != inputShape.Channels)
                throw new ArgumentException($"Adding the {count} channels saved as {from} needs as many channels before the merge, not {inputShape.Channels}", nameof(channels));

            InputShape = inputShape;
            SkipShape = skipShape;
            Slot = slot;
            From = from;
            Concatenate = concatenate;
            SkipFirst = concatenate && skipFirst;
            Alignment = alignment;
            FirstChannel = firstChannel;
            Channels = count;
            ActivationType = activationType;
            activation = activationType == ActivationTypes.Identity ? null : new Activation(activationType);
            Aligned = new Shape(count, inputShape.Depth, inputShape.Height, inputShape.Width);
            OutputShape = concatenate ? new Shape(inputShape.Channels + count, inputShape.Depth, inputShape.Height, inputShape.Width) : inputShape;
            map = Map();
        }

        private static void CheckPositions(Shape input, Shape skip, string from, SkipAlignment alignment)
        {
            (int Saved, int Current)[] axes = { (skip.Depth, input.Depth), (skip.Height, input.Height), (skip.Width, input.Width) };
            string sizes = $"the values saved as {from} ({skip}) and those they merge with ({input})";
            switch (alignment)
            {
                case SkipAlignment.Exact when Array.Exists(axes, x => x.Saved != x.Current):
                    throw new ArgumentException($"The depth, height and width of {sizes} differ; crop the saved values (Alignment CenterCrop) or pool them (AveragePool)",
                                                nameof(skip));
                case SkipAlignment.CenterCrop when Array.Exists(axes, x => x.Saved < x.Current):
                    throw new ArgumentException($"Cropping {sizes} needs saved values at least as large along every axis", nameof(skip));
                case SkipAlignment.AveragePool when Array.Exists(axes, x => x.Saved % x.Current != 0):
                    throw new ArgumentException($"Pooling {sizes} needs saved sizes that are whole multiples of the current ones", nameof(skip));
            }
        }

        /// <summary>
        /// For every aligned value, the indices of the <see cref="PoolSize"/> saved values it averages (one for exact and
        /// cropped values)
        /// </summary>
        private int[] Map()
        {
            Shape input = InputShape, skip = SkipShape;
            Triple pool = Alignment == SkipAlignment.AveragePool ? PoolSize : new Triple(1, 1, 1);
            Triple offset = Alignment == SkipAlignment.CenterCrop ? CropOffset : new Triple(0, 0, 0);
            var indices = new int[Aligned.Size * pool.Volume];
            int k = 0;
            for (int c = 0; c < Channels; c++)
            {
                for (int z = 0; z < input.Depth; z++)
                {
                    for (int y = 0; y < input.Height; y++)
                    {
                        for (int x = 0; x < input.Width; x++)
                        {
                            for (int dz = 0; dz < pool.Depth; dz++)
                            {
                                for (int dy = 0; dy < pool.Height; dy++)
                                {
                                    for (int dx = 0; dx < pool.Width; dx++)
                                    {
                                        indices[k++] = skip.Index(FirstChannel + c, (z * pool.Depth) + dz + offset.Depth, (y * pool.Height) + dy + offset.Height,
                                                                  (x * pool.Width) + dx + offset.Width);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return indices;
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) =>
            new SkipMergeLayer(InputShape, SkipShape, Slot, From, Concatenate, SkipFirst, Alignment, FirstChannel, Channels, ActivationType);

        /// <summary>
        /// The shape of the values before the merge
        /// </summary>
        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        /// <summary>
        /// The shape of all saved values
        /// </summary>
        public Shape SkipShape { get; }

        /// <summary>
        /// The shape of the saved values that are merged: the merged channels at the current positions
        /// </summary>
        public Shape Aligned { get; }

        /// <summary>
        /// Index of the saved values in <see cref="SkipPlan"/>
        /// </summary>
        public int Slot { get; }

        /// <summary>
        /// Name of the saved values
        /// </summary>
        public string From { get; }

        /// <summary>
        /// Concatenation of the channels; addition otherwise
        /// </summary>
        public bool Concatenate { get; }

        public bool SkipFirst { get; }

        public SkipAlignment Alignment { get; }

        public int FirstChannel { get; }

        /// <summary>
        /// Number of merged channels of the saved values
        /// </summary>
        public int Channels { get; }

        public ActivationTypes ActivationType { get; }

        /// <summary>
        /// Starting offset of every axis of the crop of <see cref="SkipAlignment.CenterCrop"/>: depth, height, width
        /// </summary>
        public Triple CropOffset => new Triple((SkipShape.Depth - InputShape.Depth) / 2, (SkipShape.Height - InputShape.Height) / 2, (SkipShape.Width - InputShape.Width) / 2);

        /// <summary>
        /// Block of positions that <see cref="SkipAlignment.AveragePool"/> averages: depth, height, width
        /// </summary>
        public Triple PoolSize => new Triple(SkipShape.Depth / InputShape.Depth, SkipShape.Height / InputShape.Height, SkipShape.Width / InputShape.Width);

        public Quad[] Propagate(Quad[] input) =>
            throw new InvalidOperationException($"A skip merge needs the values saved as {From}, which the network passes to it");

        public Quad[] Backpropagate(Quad[] outputGradient) =>
            throw new InvalidOperationException($"A skip merge also gives the gradient of the values saved as {From}, which the network takes from it");

        /// <param name="input">The values of the layer before</param>
        /// <param name="skip">All saved values</param>
        public Quad[] Merge(Quad[] input, Quad[] skip)
        {
            Quad[] aligned = Align(skip);
            Quad[] output;
            if (Concatenate)
            {
                output = new Quad[OutputShape.Size];
                Array.Copy(input, 0, output, SkipFirst ? aligned.Length : 0, input.Length);
                Array.Copy(aligned, 0, output, SkipFirst ? 0 : input.Length, aligned.Length);
            }
            else
            {
                output = new Quad[input.Length];
                for (int i = 0; i < output.Length; i++) output[i] = input[i] + aligned[i];
            }

            return activation == null ? output : activation.Apply(output);
        }

        /// <summary>
        /// The gradient with respect to the values of the layer before; <paramref name="skipGradient"/> is the gradient
        /// with respect to all saved values, 0 for those the merge does not read
        /// </summary>
        public Quad[] Backpropagate(Quad[] outputGradient, out Quad[] skipGradient)
        {
            Quad[] gradient = activation == null ? outputGradient : activation.Backpropagate(outputGradient);
            if (!Concatenate)
            {
                skipGradient = Spread(gradient, 0);
                return gradient;
            }

            int skipStart = SkipFirst ? 0 : InputShape.Size;
            skipGradient = Spread(gradient, skipStart);
            var inputGradient = new Quad[InputShape.Size];
            Array.Copy(gradient, SkipFirst ? Aligned.Size : 0, inputGradient, 0, inputGradient.Length);
            return inputGradient;
        }

        /// <summary>
        /// The merged channels of the saved values at the current positions
        /// </summary>
        private Quad[] Align(Quad[] skip)
        {
            var aligned = new Quad[Aligned.Size];
            int block = map.Length / aligned.Length;
            if (block == 1)
            {
                for (int i = 0; i < aligned.Length; i++) aligned[i] = skip[map[i]];
                return aligned;
            }

            double scale = 1.0 / block;
            for (int i = 0, k = 0; i < aligned.Length; i++)
            {
                double sum = 0;
                for (int end = k + block; k < end; k++) sum += (float)skip[map[k]];
                aligned[i] = (Quad)(sum * scale);
            }

            return aligned;
        }

        /// <summary>
        /// The gradient with respect to all saved values from that of the aligned ones, which start at
        /// <paramref name="start"/> in <paramref name="gradient"/>
        /// </summary>
        private Quad[] Spread(Quad[] gradient, int start)
        {
            var spread = new Quad[SkipShape.Size];
            int count = Aligned.Size, block = map.Length / count;
            Quad scale = (Quad)(1.0 / block);
            for (int i = 0, k = 0; i < count; i++)
            {
                Quad value = block == 1 ? gradient[start + i] : gradient[start + i] * scale;
                for (int end = k + block; k < end; k++) spread[map[k]] = value;
            }

            return spread;
        }

        /// <summary>
        /// The merge without the activation on single precision values, for compact networks
        /// </summary>
        public float[] Run(float[] input, float[] skip)
        {
            int count = Aligned.Size, block = map.Length / count;
            float[] output = new float[OutputShape.Size];
            int skipStart = Concatenate ? (SkipFirst ? 0 : input.Length) : 0;
            if (Concatenate) Array.Copy(input, 0, output, SkipFirst ? count : 0, input.Length);
            else Array.Copy(input, output, input.Length);

            float scale = 1f / block;
            for (int i = 0, k = 0; i < count; i++)
            {
                float sum = 0;
                for (int end = k + block; k < end; k++) sum += skip[map[k]];
                output[skipStart + i] += block == 1 ? sum : sum * scale;
            }

            return output;
        }
    }
}
