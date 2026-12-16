using System;
using System.Globalization;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// A value for the depth, one for the rows and one for the columns, such as the kernel, stride or padding of a 3-D
    /// convolution; one number gives all three the same value. 2-D layers have depth 1 kernels and strides and no depth
    /// padding
    /// </summary>
    [Serializable]
    internal readonly record struct Triple(int Depth, int Height, int Width)
    {
        public static implicit operator Triple(int all) => new Triple(all, all, all);

        /// <summary>
        /// A 2-D value with <paramref name="depth"/> for the depth axis
        /// </summary>
        public static Triple Planar(int depth, Pair plane) => new Triple(depth, plane.Height, plane.Width);

        /// <summary>
        /// The rows and columns
        /// </summary>
        public Pair Plane => new Pair(Height, Width);

        /// <summary>
        /// Whether rows and columns have the same value
        /// </summary>
        public bool IsSquare => Height == Width;

        public int Volume => Depth * Height * Width;

        public bool All(Func<int, bool> condition) => condition(Depth) && condition(Height) && condition(Width);

        public override string ToString() =>
            Depth == Height && Height == Width ? Depth.ToString(CultureInfo.InvariantCulture) : $"{Depth}x{Height}x{Width}";
    }
}
