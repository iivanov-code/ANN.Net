using System.Collections.Generic;

namespace ANN.Net
{
    /// <summary>
    /// An input or output of an <see cref="OnnxModel"/>: its name, its dimensions (-1 where the model does not fix
    /// one, such as the batch size; null when the model gives no shape) and whether it holds floats
    /// </summary>
    public sealed class OnnxValueInfo
    {
        internal OnnxValueInfo(string name, IReadOnlyList<int> dimensions, bool isFloat)
        {
            this.Name = name;
            this.Dimensions = dimensions;
            this.IsFloat = isFloat;
        }

        public string Name { get; }

        public IReadOnlyList<int> Dimensions { get; }

        public bool IsFloat { get; }

        public override string ToString() => $"{this.Name}[{(this.Dimensions == null ? "?" : string.Join(", ", this.Dimensions))}]";
    }
}
