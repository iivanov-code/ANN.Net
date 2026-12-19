using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Layout of a flattened sample: channels x depth x height x width values in channel, depth, row, column order
    /// (NCDHW, the input layout of convolutional networks). An image is one frame deep (NCHW), a 1-D signal is one row
    /// high (channels x length)
    /// </summary>
    public readonly record struct SampleShape
    {
        /// <summary>
        /// An image of <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/> values
        /// </summary>
        public SampleShape(int channels, int height, int width)
            : this(channels, 1, height, width)
        {
        }

        /// <summary>
        /// A volume or video of <paramref name="channels"/> x <paramref name="depth"/> x <paramref name="height"/> x
        /// <paramref name="width"/> values
        /// </summary>
        public SampleShape(int channels, int depth, int height, int width)
        {
            if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "At least one channel is needed");
            if (depth < 1) throw new ArgumentOutOfRangeException(nameof(depth), depth, "The depth must be at least 1");
            if (height < 1) throw new ArgumentOutOfRangeException(nameof(height), height, "The height must be at least 1");
            if (width < 1) throw new ArgumentOutOfRangeException(nameof(width), width, "The width must be at least 1");

            Channels = channels;
            Depth = depth;
            Height = height;
            Width = width;
        }

        /// <summary>
        /// A 1-D signal of <paramref name="channels"/> x <paramref name="length"/> values: one row of
        /// <paramref name="length"/> columns per channel
        /// </summary>
        public static SampleShape Signal(int channels, int length) => new SampleShape(channels, 1, 1, length);

        public int Channels { get; }

        /// <summary>
        /// Frames or slices; 1 for an image or a signal
        /// </summary>
        public int Depth { get; }

        /// <summary>
        /// Rows; 1 for a signal
        /// </summary>
        public int Height { get; }

        /// <summary>
        /// Columns, or the length of a signal
        /// </summary>
        public int Width { get; }

        /// <summary>
        /// Positions of one channel: depth x height x width
        /// </summary>
        public int Positions => Depth * Height * Width;

        /// <summary>
        /// Values of a sample: channels x depth x height x width
        /// </summary>
        public int Size => Channels * Positions;

        internal int Index(int channel, int depth, int row, int column) => (((((channel * Depth) + depth) * Height) + row) * Width) + column;

        internal int Extent(int axis) => axis switch
        {
            0 => Depth,
            1 => Height,
            _ => Width
        };

        internal bool SameSpace(SampleShape other) => Depth == other.Depth && Height == other.Height && Width == other.Width;

        public override string ToString() => Depth == 1 ? $"{Channels}x{Height}x{Width}" : $"{Channels}x{Depth}x{Height}x{Width}";
    }
}
