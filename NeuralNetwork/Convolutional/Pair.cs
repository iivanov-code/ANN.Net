using System;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// A value for the rows and one for the columns, such as the stride or the padding of a convolution; one number gives
    /// both the same value
    /// </summary>
    [Serializable]
    internal readonly record struct Pair(int Height, int Width)
    {
        public static implicit operator Pair(int both) => new Pair(both, both);

        public bool IsSquare => Height == Width;

        public override string ToString() => IsSquare ? Height.ToString(System.Globalization.CultureInfo.InvariantCulture) : $"{Height}x{Width}";
    }
}
