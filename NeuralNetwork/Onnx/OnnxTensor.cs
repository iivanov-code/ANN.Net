using System;
using System.Linq;

namespace ANN.Net
{
    /// <summary>
    /// A tensor read or computed by an <see cref="OnnxModel"/>: float values, or integers (int64, with booleans as 0 and 1),
    /// in row-major order
    /// </summary>
    public sealed class OnnxTensor
    {
        public OnnxTensor(float[] data, params int[] shape)
            : this(shape)
        {
            this.Data = data ?? throw new ArgumentNullException(nameof(data));
            this.CheckLength(data.Length);
        }

        public OnnxTensor(long[] data, params int[] shape)
            : this(shape)
        {
            this.Int64Data = data ?? throw new ArgumentNullException(nameof(data));
            this.CheckLength(data.Length);
        }

        private OnnxTensor(int[] shape)
        {
            ArgumentNullException.ThrowIfNull(shape);
            if (shape.Any(x => x < 0)) throw new ArgumentException("Dimensions must not be negative", nameof(shape));

            this.Shape = (int[])shape.Clone();
            this.Length = checked(shape.Aggregate(1, (a, b) => a * b));
        }

        public int[] Shape { get; }

        /// <summary>
        /// The values of a float tensor; null for an integer tensor
        /// </summary>
        public float[] Data { get; }

        /// <summary>
        /// The values of an integer or boolean tensor; null for a float tensor
        /// </summary>
        public long[] Int64Data { get; }

        public bool IsFloat => this.Data != null;

        internal bool IsBool { get; private init; }

        /// <summary>
        /// The ONNX data type of an integer tensor (int64 by default), so that casts and quantization keep its range
        /// </summary>
        internal int IntegerType { get; init; } = 7;

        public int Length { get; }

        public int Rank => this.Shape.Length;

        internal static OnnxTensor Floats(params int[] shape) => new OnnxTensor(new float[Size(shape)], shape);

        internal static OnnxTensor Integers(params int[] shape) => new OnnxTensor(new long[Size(shape)], shape);

        internal static OnnxTensor Integers(int integerType, int[] shape) => new OnnxTensor(new long[Size(shape)], shape) { IntegerType = integerType };

        internal static OnnxTensor Booleans(params int[] shape) => new OnnxTensor(new long[Size(shape)], shape) { IsBool = true };

        /// <summary>
        /// A new tensor of this one's kind
        /// </summary>
        internal OnnxTensor Like(int[] shape) => this.IsFloat ? Floats(shape) : this.IsBool ? Booleans(shape) : Integers(this.IntegerType, shape);

        internal OnnxTensor AsBool() => new OnnxTensor(this.Int64Data, this.Shape) { IsBool = true };

        internal OnnxTensor Reshaped(int[] shape) =>
            this.IsFloat ? new OnnxTensor(this.Data, shape) : new OnnxTensor(this.Int64Data, shape) { IsBool = this.IsBool, IntegerType = this.IntegerType };

        internal double this[int index]
        {
            get => this.IsFloat ? this.Data[index] : this.Int64Data[index];
            set
            {
                if (this.IsFloat) this.Data[index] = (float)value;
                else if (this.IsBool) this.Int64Data[index] = value != 0 ? 1 : 0;
                else this.Int64Data[index] = (long)value;
            }
        }

        internal long[] ToLongs() => this.IsFloat ? this.Data.Select(x => (long)x).ToArray() : this.Int64Data;

        internal float[] ToFloats() => this.IsFloat ? this.Data : this.Int64Data.Select(x => (float)x).ToArray();

        internal static int Size(int[] shape) => checked(shape.Aggregate(1, (a, b) => a * b));

        public override string ToString() => $"{(this.IsFloat ? "float" : this.IsBool ? "bool" : "int64")}[{string.Join(", ", this.Shape)}]";

        private void CheckLength(int length)
        {
            if (length != this.Length) throw new ArgumentException($"A tensor of shape [{string.Join(", ", this.Shape)}] has {this.Length} values, not {length}");
        }
    }
}
