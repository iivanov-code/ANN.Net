using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// The ONNX operators an <see cref="OnnxModel"/> runs (default domain). Elementwise operators broadcast as numpy
    /// does; integer tensors are computed with their values as doubles
    /// </summary>
    internal static partial class OnnxOperators
    {
        private const int FloatType = 1, Uint8Type = 2, Int8Type = 3, Uint16Type = 4, Int16Type = 5, Int32Type = 6, Int64Type = 7, BoolType = 9,
                          Float16Type = 10, DoubleType = 11, Uint32Type = 12, Uint64Type = 13, BFloat16Type = 16;

        private static readonly Dictionary<string, Func<double, double>> Unary = new Dictionary<string, Func<double, double>>(StringComparer.Ordinal)
        {
            ["Abs"] = Math.Abs,
            ["Neg"] = x => -x,
            ["Exp"] = Math.Exp,
            ["Log"] = Math.Log,
            ["Sqrt"] = Math.Sqrt,
            ["Reciprocal"] = x => 1 / x,
            ["Floor"] = Math.Floor,
            ["Ceil"] = Math.Ceiling,
            ["Round"] = x => Math.Round(x, MidpointRounding.ToEven),
            ["Sign"] = x => double.IsNaN(x) ? x : Math.Sign(x),
            ["Sin"] = Math.Sin,
            ["Cos"] = Math.Cos,
            ["Tan"] = Math.Tan,
            ["Asin"] = Math.Asin,
            ["Acos"] = Math.Acos,
            ["Atan"] = Math.Atan,
            ["Sinh"] = Math.Sinh,
            ["Cosh"] = Math.Cosh,
            ["Asinh"] = Math.Asinh,
            ["Acosh"] = Math.Acosh,
            ["Atanh"] = Math.Atanh,
            ["Erf"] = Erf,
            ["Relu"] = x => x > 0 ? x : 0,
            ["Sigmoid"] = x => 1 / (1 + Math.Exp(-x)),
            ["Tanh"] = Math.Tanh,
            ["Softplus"] = x => x > 0 ? x + Math.Log(1 + Math.Exp(-x)) : Math.Log(1 + Math.Exp(x)),
            ["Softsign"] = x => x / (1 + Math.Abs(x)),
            ["HardSwish"] = x => x * Math.Max(0, Math.Min(1, (x / 6) + 0.5)),
            ["Mish"] = x => x * Math.Tanh(x > 0 ? x + Math.Log(1 + Math.Exp(-x)) : Math.Log(1 + Math.Exp(x))),
        };

        private static readonly Dictionary<string, Func<double, double, double>> Binary = new Dictionary<string, Func<double, double, double>>(StringComparer.Ordinal)
        {
            ["Add"] = (a, b) => a + b,
            ["Sub"] = (a, b) => a - b,
            ["Mul"] = (a, b) => a * b,
            ["Pow"] = Math.Pow,
            ["PRelu"] = (x, slope) => x < 0 ? slope * x : x,
        };

        private static readonly Dictionary<string, Func<double, double, bool>> Comparisons = new Dictionary<string, Func<double, double, bool>>(StringComparer.Ordinal)
        {
            ["Equal"] = (a, b) => a == b,
            ["Less"] = (a, b) => a < b,
            ["LessOrEqual"] = (a, b) => a <= b,
            ["Greater"] = (a, b) => a > b,
            ["GreaterOrEqual"] = (a, b) => a >= b,
            ["And"] = (a, b) => a != 0 && b != 0,
            ["Or"] = (a, b) => a != 0 || b != 0,
            ["Xor"] = (a, b) => (a != 0) != (b != 0),
        };

        private static readonly HashSet<string> Others = new HashSet<string>(StringComparer.Ordinal)
        {
            "Div", "Mod", "Max", "Min", "Sum", "Mean", "Where", "Not", "IsNaN", "IsInf", "Clip", "LeakyRelu", "Elu", "Selu", "Celu", "HardSigmoid",
            "ThresholdedRelu", "Shrink", "Gelu", "Cast", "CastLike", "Identity", "Dropout", "Constant", "ConstantOfShape", "Shape", "Size", "Reshape",
            "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Concat", "Split", "Slice", "Gather", "Expand", "Tile", "Pad", "Range",
            "MatMul", "Gemm", "Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "BatchNormalization",
            "InstanceNormalization", "LayerNormalization", "GroupNormalization", "Softmax", "LogSoftmax", "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
            "ReduceProd", "ReduceSumSquare", "ReduceL1", "ReduceL2", "ReduceLogSumExp", "ArgMax", "ArgMin", "DequantizeLinear", "QuantizeLinear",
            "Resize", "Upsample", "LSTM", "GRU", "RNN", "If", "Loop", "Scan", "CumSum", "TopK", "GatherElements", "ScatterElements",
        };

        public static bool IsSupported(string opType) =>
            Unary.ContainsKey(opType) || Binary.ContainsKey(opType) || Comparisons.ContainsKey(opType) || Others.Contains(opType);

        public static IEnumerable<string> Supported => Unary.Keys.Concat(Binary.Keys).Concat(Comparisons.Keys).Concat(Others).OrderBy(x => x, StringComparer.Ordinal);

        /// <summary>
        /// The outputs of <paramref name="node"/>; a missing optional input is null
        /// </summary>
        public static OnnxTensor[] Run(OnnxNode node, OnnxTensor[] inputs, long opset)
        {
            string op = node.OpType;
            if (Unary.TryGetValue(op, out Func<double, double> unary)) return One(Map(inputs[0], unary));
            if (Binary.TryGetValue(op, out Func<double, double, double> binary)) return One(Broadcast(inputs[0], inputs[1], binary));
            if (Comparisons.TryGetValue(op, out Func<double, double, bool> comparison)) return One(Compare(inputs[0], inputs[1], comparison));

            switch (op)
            {
                case "Div":
                    return One(Broadcast(inputs[0], inputs[1], inputs[0].IsFloat ? (a, b) => a / b : (a, b) => Math.Truncate(a / b)));
                case "Mod":
                    // fmod keeps the sign of the dividend, the integer modulus that of the divisor
                    return One(Broadcast(inputs[0], inputs[1], Int(node, "fmod", 0) != 0 || inputs[0].IsFloat
                        ? (a, b) => a % b
                        : (a, b) => ((a % b) + b) % b));
                case "Max":
                    return One(inputs.Aggregate((a, b) => Broadcast(a, b, (x, y) => double.IsNaN(x) || double.IsNaN(y) ? double.NaN : Math.Max(x, y))));
                case "Min":
                    return One(inputs.Aggregate((a, b) => Broadcast(a, b, (x, y) => double.IsNaN(x) || double.IsNaN(y) ? double.NaN : Math.Min(x, y))));
                case "Sum":
                    return One(inputs.Aggregate((a, b) => Broadcast(a, b, (x, y) => x + y)));
                case "Mean":
                    OnnxTensor sum = inputs.Aggregate((a, b) => Broadcast(a, b, (x, y) => x + y));
                    return One(Map(sum, x => x / inputs.Length));
                case "Where":
                    return One(Where(inputs[0], inputs[1], inputs[2]));
                case "Not":
                    return One(Map(inputs[0], x => x == 0 ? 1 : 0));
                case "IsNaN":
                    return One(MapToBool(inputs[0], double.IsNaN));
                case "IsInf":
                    long positive = Int(node, "detect_positive", 1), negative = Int(node, "detect_negative", 1);
                    return One(MapToBool(inputs[0], x => (positive != 0 && double.IsPositiveInfinity(x)) || (negative != 0 && double.IsNegativeInfinity(x))));
                case "Clip":
                    double low = Optional(inputs, 1)?[0] ?? (node.Attributes.ContainsKey("min") ? Float(node, "min", 0) : double.NegativeInfinity);
                    double high = Optional(inputs, 2)?[0] ?? (node.Attributes.ContainsKey("max") ? Float(node, "max", 0) : double.PositiveInfinity);
                    return One(Map(inputs[0], x => x < low ? low : x > high ? high : x));
                case "LeakyRelu":
                    double slope = Float(node, "alpha", 0.01f);
                    return One(Map(inputs[0], x => x < 0 ? slope * x : x));
                case "Elu":
                    double elu = Float(node, "alpha", 1);
                    return One(Map(inputs[0], x => x < 0 ? elu * (Math.Exp(x) - 1) : x));
                case "Celu":
                    double celu = Float(node, "alpha", 1);
                    return One(Map(inputs[0], x => Math.Max(0, x) + Math.Min(0, celu * (Math.Exp(x / celu) - 1))));
                case "Selu":
                    double alpha = Float(node, "alpha", 1.67326319217681884765625f), gamma = Float(node, "gamma", 1.05070102214813232421875f);
                    return One(Map(inputs[0], x => x <= 0 ? gamma * alpha * (Math.Exp(x) - 1) : gamma * x));
                case "HardSigmoid":
                    double hardAlpha = Float(node, "alpha", 0.2f), hardBeta = Float(node, "beta", 0.5f);
                    return One(Map(inputs[0], x => Math.Max(0, Math.Min(1, (hardAlpha * x) + hardBeta))));
                case "ThresholdedRelu":
                    double threshold = Float(node, "alpha", 1);
                    return One(Map(inputs[0], x => x > threshold ? x : 0));
                case "Shrink":
                    double bias = Float(node, "bias", 0), lambda = Float(node, "lambd", 0.5f);
                    return One(Map(inputs[0], x => x < -lambda ? x + bias : x > lambda ? x - bias : 0));
                case "Gelu":
                    return One(String(node, "approximate", "none") == "tanh"
                        ? Map(inputs[0], x => 0.5 * x * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (x + (0.044715 * x * x * x)))))
                        : Map(inputs[0], x => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)))));
                case "Cast":
                    return One(Cast(inputs[0], (int)Int(node, "to", FloatType)));
                case "CastLike":
                    return One(Cast(inputs[0], inputs[1].IsFloat ? FloatType : inputs[1].IsBool ? BoolType : inputs[1].IntegerType));
                case "Identity":
                    return One(inputs[0]);
                case "Dropout":
                    return new[] { inputs[0], Fill(OnnxTensor.Booleans(inputs[0].Shape), 1) };
                case "Constant":
                    return One(Constant(node));
                case "ConstantOfShape":
                    OnnxTensor value = node.Attributes.TryGetValue("value", out OnnxAttribute valueAttribute) ? valueAttribute.Tensor : OnnxTensor.Floats(1);
                    return One(Fill(value.Like(Dimensions(inputs[0])), value[0]));
                case "Shape":
                    return One(ShapeOf(node, inputs[0]));
                case "Size":
                    return One(new OnnxTensor(new long[] { inputs[0].Length }));
                case "Reshape":
                    return One(Reshape(inputs[0], inputs[1].ToLongs(), Int(node, "allowzero", 0) != 0));
                case "Flatten":
                    int flattenAxis = Axis(Int(node, "axis", 1), inputs[0].Rank + 1);
                    int outer = OnnxTensor.Size(inputs[0].Shape.Take(flattenAxis).ToArray());
                    return One(inputs[0].Reshaped(new[] { outer, inputs[0].Length / Math.Max(outer, 1) }));
                case "Transpose":
                    return One(Transpose(inputs[0], Ints(node, "perm")?.Select(x => (int)x).ToArray()));
                case "Squeeze":
                    return One(Squeeze(inputs[0], Optional(inputs, 1)?.ToLongs() ?? Ints(node, "axes")));
                case "Unsqueeze":
                    return One(Unsqueeze(inputs[0], Optional(inputs, 1)?.ToLongs() ?? Ints(node, "axes")));
                case "Concat":
                    return One(Concat(inputs.Where(x => x != null).ToArray(), Int(node, "axis", 0)));
                case "Split":
                    return Split(node, inputs);
                case "Slice":
                    return One(Slice(node, inputs, opset));
                case "Gather":
                    return One(Gather(inputs[0], inputs[1], Int(node, "axis", 0)));
                case "Expand":
                    int[] target = Dimensions(inputs[1]);
                    int[] expanded = BroadcastShape(inputs[0].Shape, target);
                    return One(Copy(inputs[0], expanded));
                case "Tile":
                    return One(Tile(inputs[0], inputs[1].ToLongs()));
                case "Pad":
                    return One(Pad(node, inputs));
                case "Range":
                    return One(Range(inputs[0], inputs[1], inputs[2]));
                case "DequantizeLinear":
                    return One(Dequantize(inputs[0], inputs[1], Optional(inputs, 2), Int(node, "axis", 1)));
                case "QuantizeLinear":
                    return One(Quantize(inputs[0], inputs[1], Optional(inputs, 2), Int(node, "axis", 1)));
                default:
                    return RunNeural(node, inputs, opset);
            }
        }

        private static OnnxTensor[] One(OnnxTensor tensor) => new[] { tensor };

        private static OnnxTensor Optional(OnnxTensor[] inputs, int index) => index < inputs.Length ? inputs[index] : null;

        private static long Int(OnnxNode node, string name, long fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Int : fallback;

        private static float Float(OnnxNode node, string name, float fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Float : fallback;

        private static string String(OnnxNode node, string name, string fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.String : fallback;

        private static long[] Ints(OnnxNode node, string name) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Ints.ToArray() : null;

        /// <summary>
        /// A non-negative axis of a tensor of <paramref name="rank"/> dimensions
        /// </summary>
        private static int Axis(long axis, int rank)
        {
            long result = axis < 0 ? axis + rank : axis;
            if (result < 0 || result >= Math.Max(rank, 1)) throw new InvalidOperationException($"Axis {axis} is outside a tensor of rank {rank}");
            return (int)result;
        }

        private static int[] Dimensions(OnnxTensor shape) => shape.ToLongs().Select(x => checked((int)x)).ToArray();

        internal static int[] Strides(int[] shape)
        {
            var strides = new int[shape.Length];
            int stride = 1;
            for (int i = shape.Length - 1; i >= 0; i--)
            {
                strides[i] = stride;
                stride *= shape[i];
            }

            return strides;
        }

        private static double Erf(double x)
        {
            // Abramowitz and Stegun 7.1.26 is too coarse; this series and continued fraction are accurate to double rounding
            double ax = Math.Abs(x);
            double result;
            if (ax < 2.5)
            {
                double term = ax, sum = ax, square = ax * ax;
                for (int n = 1; n < 100; n++)
                {
                    term *= -square / n;
                    double add = term / ((2 * n) + 1);
                    sum += add;
                    if (Math.Abs(add) < 1e-17 * Math.Abs(sum)) break;
                }

                result = 2 / Math.Sqrt(Math.PI) * sum;
            }
            else
            {
                double fraction = 0;
                for (int n = 60; n >= 1; n--) fraction = n / 2.0 / (ax + fraction);
                result = 1 - (Math.Exp(-ax * ax) / Math.Sqrt(Math.PI) / (ax + fraction));
            }

            return x < 0 ? -result : result;
        }

        private static OnnxTensor Fill(OnnxTensor tensor, double value)
        {
            for (int i = 0; i < tensor.Length; i++) tensor[i] = value;
            return tensor;
        }

        private static OnnxTensor Map(OnnxTensor input, Func<double, double> function)
        {
            OnnxTensor output = input.Like(input.Shape);
            if (input.IsFloat)
            {
                for (int i = 0; i < input.Length; i++) output.Data[i] = (float)function(input.Data[i]);
            }
            else
            {
                for (int i = 0; i < input.Length; i++) output[i] = function(input.Int64Data[i]);
            }

            return output;
        }

        private static OnnxTensor MapToBool(OnnxTensor input, Func<double, bool> function)
        {
            OnnxTensor output = OnnxTensor.Booleans(input.Shape);
            for (int i = 0; i < input.Length; i++) output.Int64Data[i] = function(input[i]) ? 1 : 0;
            return output;
        }

        internal static int[] BroadcastShape(params int[][] shapes)
        {
            int rank = shapes.Max(x => x.Length);
            var result = new int[rank];
            for (int i = 0; i < rank; i++)
            {
                int size = 1;
                foreach (int[] shape in shapes)
                {
                    int k = i - (rank - shape.Length);
                    if (k < 0 || shape[k] == 1) continue;
                    if (size != 1 && size != shape[k])
                        throw new InvalidOperationException($"Shapes [{string.Join(", ", shapes.Select(x => string.Join(" ", x)))}] do not broadcast");
                    size = shape[k];
                }

                result[i] = size;
            }

            return result;
        }

        /// <summary>
        /// For every position of a tensor of <paramref name="outputShape"/>, the position of the value of a tensor of
        /// <paramref name="inputShape"/> that broadcasts to it; null when the shapes are equal
        /// </summary>
        internal static int[] BroadcastMap(int[] outputShape, int[] inputShape)
        {
            if (outputShape.SequenceEqual(inputShape)) return null;

            int rank = outputShape.Length;
            var inputStrides = new int[rank];
            int[] strides = Strides(inputShape);
            for (int i = 0; i < inputShape.Length; i++)
            {
                inputStrides[rank - inputShape.Length + i] = inputShape[i] == 1 ? 0 : strides[i];
            }

            var map = new int[OnnxTensor.Size(outputShape)];
            var index = new int[rank];
            int offset = 0;
            for (int n = 0; n < map.Length; n++)
            {
                map[n] = offset;
                for (int d = rank - 1; d >= 0; d--)
                {
                    index[d]++;
                    offset += inputStrides[d];
                    if (index[d] < outputShape[d]) break;
                    offset -= inputStrides[d] * index[d];
                    index[d] = 0;
                }
            }

            return map;
        }

        private static OnnxTensor Broadcast(OnnxTensor a, OnnxTensor b, Func<double, double, double> function)
        {
            int[] shape = BroadcastShape(a.Shape, b.Shape);
            int[] mapA = BroadcastMap(shape, a.Shape), mapB = BroadcastMap(shape, b.Shape);
            OnnxTensor output = a.IsFloat || b.IsFloat ? OnnxTensor.Floats(shape) : a.Like(shape);
            if (a.IsFloat && b.IsFloat)
            {
                float[] x = a.Data, y = b.Data, result = output.Data;
                for (int i = 0; i < result.Length; i++) result[i] = (float)function(x[mapA?[i] ?? i], y[mapB?[i] ?? i]);
                return output;
            }

            for (int i = 0; i < output.Length; i++) output[i] = function(a[mapA?[i] ?? i], b[mapB?[i] ?? i]);
            return output;
        }

        private static OnnxTensor Compare(OnnxTensor a, OnnxTensor b, Func<double, double, bool> function)
        {
            int[] shape = BroadcastShape(a.Shape, b.Shape);
            int[] mapA = BroadcastMap(shape, a.Shape), mapB = BroadcastMap(shape, b.Shape);
            OnnxTensor output = OnnxTensor.Booleans(shape);
            for (int i = 0; i < output.Length; i++) output.Int64Data[i] = function(a[mapA?[i] ?? i], b[mapB?[i] ?? i]) ? 1 : 0;
            return output;
        }

        private static OnnxTensor Where(OnnxTensor condition, OnnxTensor x, OnnxTensor y)
        {
            int[] shape = BroadcastShape(condition.Shape, x.Shape, y.Shape);
            int[] mapC = BroadcastMap(shape, condition.Shape), mapX = BroadcastMap(shape, x.Shape), mapY = BroadcastMap(shape, y.Shape);
            OnnxTensor output = x.Like(shape);
            for (int i = 0; i < output.Length; i++)
            {
                if (output.IsFloat) output.Data[i] = condition[mapC?[i] ?? i] != 0 ? x.Data[mapX?[i] ?? i] : y.Data[mapY?[i] ?? i];
                else output.Int64Data[i] = condition[mapC?[i] ?? i] != 0 ? x.Int64Data[mapX?[i] ?? i] : y.Int64Data[mapY?[i] ?? i];
            }

            return output;
        }

        /// <summary>
        /// <paramref name="input"/> broadcast to <paramref name="shape"/>
        /// </summary>
        private static OnnxTensor Copy(OnnxTensor input, int[] shape)
        {
            int[] map = BroadcastMap(shape, input.Shape);
            OnnxTensor output = input.Like(shape);
            for (int i = 0; i < output.Length; i++)
            {
                if (output.IsFloat) output.Data[i] = input.Data[map?[i] ?? i];
                else output.Int64Data[i] = input.Int64Data[map?[i] ?? i];
            }

            return output;
        }

        private static OnnxTensor Cast(OnnxTensor input, int type)
        {
            switch (type)
            {
                case FloatType:
                case DoubleType:
                    return new OnnxTensor(input.ToFloats().ToArray(), input.Shape);
                case Float16Type:
                    return new OnnxTensor(input.ToFloats().Select(x => (float)(Half)x).ToArray(), input.Shape);
                case BFloat16Type:
                    return new OnnxTensor(input.ToFloats().Select(x => BitConverter.Int32BitsToSingle(
                        (int)((BitConverter.SingleToInt32Bits(x) + 0x7FFF + ((BitConverter.SingleToInt32Bits(x) >> 16) & 1)) & 0xFFFF0000))).ToArray(), input.Shape);
                case BoolType:
                    return MapToBool(input, x => x != 0);
                default:
                    OnnxTensor output = OnnxTensor.Integers(type, input.Shape);
                    for (int i = 0; i < input.Length; i++)
                    {
                        long value = input.IsFloat ? (long)Math.Truncate((double)input.Data[i]) : input.Int64Data[i];
                        output.Int64Data[i] = type switch
                        {
                            Uint8Type => (byte)value,
                            Int8Type => (sbyte)value,
                            Uint16Type => (ushort)value,
                            Int16Type => (short)value,
                            Int32Type => (int)value,
                            Uint32Type => (uint)value,
                            _ => value
                        };
                    }

                    return output;
            }
        }

        private static OnnxTensor Constant(OnnxNode node)
        {
            if (node.Attributes.TryGetValue("value", out OnnxAttribute tensor)) return tensor.Tensor;
            if (node.Attributes.TryGetValue("value_float", out OnnxAttribute single)) return new OnnxTensor(new[] { single.Float });
            if (node.Attributes.TryGetValue("value_floats", out OnnxAttribute floats)) return new OnnxTensor(floats.Floats.ToArray(), floats.Floats.Count);
            if (node.Attributes.TryGetValue("value_int", out OnnxAttribute integer)) return new OnnxTensor(new[] { integer.Int });
            if (node.Attributes.TryGetValue("value_ints", out OnnxAttribute ints)) return new OnnxTensor(ints.Ints.ToArray(), ints.Ints.Count);
            throw new NotSupportedException("Constant nodes need a tensor, float or int value");
        }

        private static OnnxTensor ShapeOf(OnnxNode node, OnnxTensor input)
        {
            int rank = input.Rank;
            long start = Int(node, "start", 0), end = Int(node, "end", rank);
            start = Math.Clamp(start < 0 ? start + rank : start, 0, rank);
            end = Math.Clamp(end < 0 ? end + rank : end, 0, rank);
            long[] dims = input.Shape.Skip((int)start).Take((int)Math.Max(0, end - start)).Select(x => (long)x).ToArray();
            return new OnnxTensor(dims, dims.Length);
        }

        private static OnnxTensor Reshape(OnnxTensor input, long[] requested, bool allowZero)
        {
            var shape = new int[requested.Length];
            int unknown = -1;
            for (int i = 0; i < requested.Length; i++)
            {
                if (requested[i] == -1)
                {
                    if (unknown >= 0) throw new InvalidOperationException("Reshape allows one -1");
                    unknown = i;
                    shape[i] = 1;
                }
                else
                {
                    shape[i] = requested[i] == 0 && !allowZero ? input.Shape[i] : checked((int)requested[i]);
                }
            }

            if (unknown >= 0)
            {
                int known = OnnxTensor.Size(shape);
                shape[unknown] = known == 0 ? 0 : input.Length / known;
            }

            if (OnnxTensor.Size(shape) != input.Length)
                throw new InvalidOperationException($"Cannot reshape [{string.Join(", ", input.Shape)}] to [{string.Join(", ", requested)}]");
            return input.Reshaped(shape);
        }

        internal static OnnxTensor Transpose(OnnxTensor input, int[] permutation)
        {
            int rank = input.Rank;
            permutation ??= Enumerable.Range(0, rank).Reverse().ToArray();
            int[] shape = permutation.Select(p => input.Shape[p]).ToArray();
            int[] inputStrides = Strides(input.Shape);
            int[] strides = permutation.Select(p => inputStrides[p]).ToArray();

            OnnxTensor output = input.Like(shape);
            var index = new int[rank];
            int offset = 0;
            for (int n = 0; n < output.Length; n++)
            {
                if (output.IsFloat) output.Data[n] = input.Data[offset];
                else output.Int64Data[n] = input.Int64Data[offset];

                for (int d = rank - 1; d >= 0; d--)
                {
                    index[d]++;
                    offset += strides[d];
                    if (index[d] < shape[d]) break;
                    offset -= strides[d] * index[d];
                    index[d] = 0;
                }
            }

            return output;
        }

        private static OnnxTensor Squeeze(OnnxTensor input, long[] axes)
        {
            HashSet<int> removed = axes == null
                ? Enumerable.Range(0, input.Rank).Where(i => input.Shape[i] == 1).ToHashSet()
                : axes.Select(a => Axis(a, input.Rank)).ToHashSet();
            return input.Reshaped(input.Shape.Where((_, i) => !removed.Contains(i)).ToArray());
        }

        private static OnnxTensor Unsqueeze(OnnxTensor input, long[] axes)
        {
            int rank = input.Rank + axes.Length;
            HashSet<int> added = axes.Select(a => Axis(a, rank)).ToHashSet();
            var shape = new int[rank];
            int source = 0;
            for (int i = 0; i < rank; i++) shape[i] = added.Contains(i) ? 1 : input.Shape[source++];
            return input.Reshaped(shape);
        }

        private static OnnxTensor Concat(OnnxTensor[] inputs, long axisAttribute)
        {
            int axis = Axis(axisAttribute, inputs[0].Rank);
            int[] shape = (int[])inputs[0].Shape.Clone();
            shape[axis] = inputs.Sum(x => x.Shape[axis]);
            OnnxTensor output = inputs.Any(x => x.IsFloat) ? OnnxTensor.Floats(shape) : inputs[0].Like(shape);

            int outer = OnnxTensor.Size(shape.Take(axis).ToArray());
            int inner = OnnxTensor.Size(shape.Skip(axis + 1).ToArray());
            int position = 0;
            for (int o = 0; o < outer; o++)
            {
                foreach (OnnxTensor input in inputs)
                {
                    int block = input.Shape[axis] * inner;
                    for (int k = 0; k < block; k++)
                    {
                        int from = (o * block) + k;
                        if (output.IsFloat) output.Data[position++] = input.IsFloat ? input.Data[from] : input.Int64Data[from];
                        else output.Int64Data[position++] = input.Int64Data[from];
                    }
                }
            }

            return output;
        }

        /// <summary>
        /// The values of <paramref name="input"/> whose index along <paramref name="axis"/> is in <paramref name="indices"/>
        /// </summary>
        private static OnnxTensor TakeAlong(OnnxTensor input, int axis, IReadOnlyList<int> indices)
        {
            int[] shape = (int[])input.Shape.Clone();
            shape[axis] = indices.Count;
            OnnxTensor output = input.Like(shape);
            int outer = OnnxTensor.Size(input.Shape.Take(axis).ToArray());
            int inner = OnnxTensor.Size(input.Shape.Skip(axis + 1).ToArray());
            int position = 0;
            for (int o = 0; o < outer; o++)
            {
                foreach (int index in indices)
                {
                    int from = ((o * input.Shape[axis]) + index) * inner;
                    if (output.IsFloat) Array.Copy(input.Data, from, output.Data, position, inner);
                    else Array.Copy(input.Int64Data, from, output.Int64Data, position, inner);
                    position += inner;
                }
            }

            return output;
        }

        private static OnnxTensor[] Split(OnnxNode node, OnnxTensor[] inputs)
        {
            OnnxTensor input = inputs[0];
            int axis = Axis(Int(node, "axis", 0), input.Rank);
            long[] sizes = Optional(inputs, 1)?.ToLongs() ?? Ints(node, "split");
            int parts = node.Outputs.Count;
            if (sizes == null)
            {
                int size = input.Shape[axis];
                int each = (size + parts - 1) / parts;
                sizes = Enumerable.Range(0, parts).Select(i => (long)Math.Max(0, Math.Min(each, size - (i * each)))).ToArray();
            }

            var outputs = new OnnxTensor[sizes.Length];
            int start = 0;
            for (int i = 0; i < sizes.Length; i++)
            {
                outputs[i] = TakeAlong(input, axis, Enumerable.Range(start, (int)sizes[i]).ToArray());
                start += (int)sizes[i];
            }

            return outputs;
        }

        private static OnnxTensor Slice(OnnxNode node, OnnxTensor[] inputs, long opset)
        {
            OnnxTensor input = inputs[0];
            long[] starts, ends, axes, steps;
            if (opset < 10 && inputs.Length == 1)
            {
                starts = Ints(node, "starts");
                ends = Ints(node, "ends");
                axes = Ints(node, "axes");
                steps = null;
            }
            else
            {
                starts = inputs[1].ToLongs();
                ends = inputs[2].ToLongs();
                axes = Optional(inputs, 3)?.ToLongs();
                steps = Optional(inputs, 4)?.ToLongs();
            }

            axes ??= Enumerable.Range(0, starts.Length).Select(x => (long)x).ToArray();
            OnnxTensor output = input;
            for (int k = 0; k < axes.Length; k++)
            {
                int axis = Axis(axes[k], input.Rank);
                long size = input.Shape[axis];
                long step = steps?[k] ?? 1;
                if (step == 0) throw new InvalidOperationException("Slice steps must not be 0");

                long start = starts[k] < 0 ? starts[k] + size : starts[k];
                long end = ends[k] < 0 ? ends[k] + size : ends[k];
                var indices = new List<int>();
                if (step > 0)
                {
                    start = Math.Clamp(start, 0, size);
                    end = Math.Clamp(end, 0, size);
                    for (long i = start; i < end; i += step) indices.Add((int)i);
                }
                else
                {
                    start = Math.Clamp(start, -1, size - 1);
                    end = Math.Clamp(end, -1, size - 1);
                    for (long i = start; i > end; i += step) indices.Add((int)i);
                }

                output = TakeAlong(output, axis, indices);
            }

            return output;
        }

        private static OnnxTensor Gather(OnnxTensor input, OnnxTensor indices, long axisAttribute)
        {
            int axis = Axis(axisAttribute, input.Rank);
            int size = input.Shape[axis];
            int[] positions = indices.ToLongs().Select(i =>
            {
                long index = i < 0 ? i + size : i;
                if (index < 0 || index >= size) throw new InvalidOperationException($"Gather index {i} is outside a dimension of {size}");
                return (int)index;
            }).ToArray();

            OnnxTensor taken = TakeAlong(input, axis, positions);
            int[] shape = input.Shape.Take(axis).Concat(indices.Shape).Concat(input.Shape.Skip(axis + 1)).ToArray();
            return taken.Reshaped(shape);
        }

        private static OnnxTensor Tile(OnnxTensor input, long[] repeats)
        {
            OnnxTensor output = input;
            for (int axis = 0; axis < input.Rank; axis++)
            {
                if (repeats[axis] == 1) continue;
                int size = output.Shape[axis];
                output = TakeAlong(output, axis, Enumerable.Range(0, size * (int)repeats[axis]).Select(i => i % size).ToArray());
            }

            return output;
        }

        private static OnnxTensor Pad(OnnxNode node, OnnxTensor[] inputs)
        {
            OnnxTensor input = inputs[0];
            int rank = input.Rank;
            long[] pads = inputs.Length > 1 && inputs[1] != null ? inputs[1].ToLongs() : Ints(node, "pads");
            double constant = Optional(inputs, 2) is { Length: > 0 } c ? c[0] : Float(node, "value", 0);
            long[] axes = Optional(inputs, 3)?.ToLongs()?.Select(a => (long)Axis(a, rank)).ToArray() ?? Enumerable.Range(0, rank).Select(x => (long)x).ToArray();
            string mode = String(node, "mode", "constant");

            var begin = new int[rank];
            var end = new int[rank];
            for (int k = 0; k < axes.Length; k++)
            {
                begin[axes[k]] = (int)pads[k];
                end[axes[k]] = (int)pads[k + axes.Length];
            }

            int[] shape = input.Shape.Select((s, i) => s + begin[i] + end[i]).ToArray();
            OnnxTensor output = input.Like(shape);
            int[] inputStrides = Strides(input.Shape);
            var index = new int[rank];
            for (int n = 0; n < output.Length; n++)
            {
                int offset = 0;
                bool inside = true;
                for (int d = 0; d < rank && inside; d++)
                {
                    int i = index[d] - begin[d], size = input.Shape[d];
                    if (i < 0 || i >= size)
                    {
                        switch (mode)
                        {
                            case "edge":
                                i = Math.Clamp(i, 0, size - 1);
                                break;
                            case "reflect":
                                int period = Math.Max(1, 2 * (size - 1));
                                i = ((i % period) + period) % period;
                                if (i >= size) i = period - i;
                                break;
                            case "wrap":
                                i = ((i % size) + size) % size;
                                break;
                            default:
                                inside = false;
                                break;
                        }
                    }

                    offset += i * inputStrides[d];
                }

                output[n] = inside ? input[offset] : constant;
                for (int d = rank - 1; d >= 0; d--)
                {
                    if (++index[d] < shape[d]) break;
                    index[d] = 0;
                }
            }

            return output;
        }

        private static OnnxTensor Range(OnnxTensor start, OnnxTensor limit, OnnxTensor delta)
        {
            double first = start[0], last = limit[0], step = delta[0];
            int count = Math.Max((int)Math.Ceiling((last - first) / step), 0);
            OnnxTensor output = start.Like(new[] { count });
            for (int i = 0; i < count; i++) output[i] = first + (i * step);
            return output;
        }

        /// <summary>
        /// The scale and zero point of every value: per tensor, or per index of <paramref name="axisAttribute"/>
        /// </summary>
        private static (double Scale, double Zero) QuantizationOf(OnnxTensor input, OnnxTensor scale, OnnxTensor zero, long axisAttribute, int i)
        {
            if (scale.Length == 1) return (scale[0], zero?[0] ?? 0);

            int axis = Axis(axisAttribute, input.Rank);
            int inner = OnnxTensor.Size(input.Shape.Skip(axis + 1).ToArray());
            int channel = i / inner % input.Shape[axis];
            return (scale[channel], zero?[channel] ?? 0);
        }

        private static OnnxTensor Dequantize(OnnxTensor input, OnnxTensor scale, OnnxTensor zero, long axis)
        {
            OnnxTensor output = OnnxTensor.Floats(input.Shape);
            for (int i = 0; i < input.Length; i++)
            {
                var (s, z) = QuantizationOf(input, scale, zero, axis, i);
                output.Data[i] = (float)((input[i] - z) * (float)s);
            }

            return output;
        }

        private static OnnxTensor Quantize(OnnxTensor input, OnnxTensor scale, OnnxTensor zero, long axis)
        {
            int type = zero?.IntegerType ?? Uint8Type;
            (long low, long high) = type == Int8Type ? (-128L, 127L) : (0L, 255L);
            OnnxTensor output = OnnxTensor.Integers(type, input.Shape);
            for (int i = 0; i < input.Length; i++)
            {
                var (s, z) = QuantizationOf(input, scale, zero, axis, i);
                double value = Math.Round(input[i] / (float)s, MidpointRounding.ToEven) + z;
                output.Int64Data[i] = (long)Math.Clamp(value, low, high);
            }

            return output;
        }
    }
}
