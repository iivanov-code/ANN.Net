using System;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Size of a channels x depth x height x width volume stored as a flat array in channel, depth, row, column order
    /// (NCDHW). Images are one frame deep, so for them it is channels x height x width in channel, row, column order
    /// </summary>
    [Serializable]
    internal readonly record struct Shape
    {
        public Shape(int channels, int height, int width)
            : this(channels, 1, height, width)
        {
        }

        public Shape(int channels, int depth, int height, int width)
        {
            Channels = channels;
            Depth = depth;
            Height = height;
            Width = width;
        }

        public int Channels { get; }

        /// <summary>
        /// Frames or slices of a volume; 1 for an image
        /// </summary>
        public int Depth { get; }

        public int Height { get; }

        public int Width { get; }

        /// <summary>
        /// Positions of one channel: depth x height x width
        /// </summary>
        public int Positions => Depth * Height * Width;

        public int Size => Channels * Positions;

        public int Index(int channel, int row, int column) => Index(channel, 0, row, column);

        public int Index(int channel, int depth, int row, int column) => (((((channel * Depth) + depth) * Height) + row) * Width) + column;

        public override string ToString() => Depth == 1 ? $"{Channels}x{Height}x{Width}" : $"{Channels}x{Depth}x{Height}x{Width}";
    }
}
