using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// A dimension while a graph is converted: a known size, or a size that is only known at run time, such as the batch
    /// or the sequence length, named by a symbol. Two dimensions with the same symbol are the same size
    /// </summary>
    internal readonly record struct Dim(long Value, int Symbol)
    {
        public static Dim Of(long value) => new Dim(value, 0);

        public bool IsKnown => Symbol == 0;

        public override string ToString() => IsKnown ? Value.ToString(System.Globalization.CultureInfo.InvariantCulture) : $"?{Symbol}";
    }

    /// <summary>
    /// Attribute access and the shape arithmetic (Shape, Gather, Concat, Unsqueeze, Slice, ...) that exporters put in
    /// front of Reshape and ConstantOfShape, for the converters that turn imported graphs into networks
    /// </summary>
    internal sealed class OnnxConversion
    {
        private readonly Dictionary<string, Dim[]> shapes = new Dictionary<string, Dim[]>(StringComparer.Ordinal);
        private readonly Func<OnnxNode, string, NotSupportedException> unsupported;
        private int nextSymbol = 1000;

        public OnnxConversion(OnnxModel model, Func<OnnxNode, string, NotSupportedException> unsupported)
        {
            Constants = model.Constants;
            Opset = model.OpsetVersion;
            this.unsupported = unsupported;
        }

        public IReadOnlyDictionary<string, OnnxTensor> Constants { get; }

        public long Opset { get; }

        /// <summary>
        /// A size that is not known while converting and equals no other
        /// </summary>
        public Dim Unknown() => new Dim(-1, nextSymbol++);

        public NotSupportedException Unsupported(OnnxNode node, string reason) => unsupported(node, reason);

        public bool IsConstant(string name) => name.Length > 0 && Constants.ContainsKey(name);

        public bool IsShape(string name) => shapes.ContainsKey(name);

        /// <summary>
        /// Records the result of a Shape node: the dimensions of its input, from start to end (opset 15)
        /// </summary>
        public void SetShape(OnnxNode node, IReadOnlyList<Dim> dimensions)
        {
            int rank = dimensions.Count;
            int start = Axis((int)Int(node, "start", 0), rank, clamp: true);
            int end = node.Attributes.ContainsKey("end") ? Axis((int)Int(node, "end", rank), rank, clamp: true) : rank;
            shapes[node.Outputs[0]] = dimensions.Skip(start).Take(Math.Max(0, end - start)).ToArray();
        }

        /// <summary>
        /// The values of a constant integer tensor of rank 0 or 1, or of a shape computed from Shape nodes; null for
        /// anything else
        /// </summary>
        public Dim[] Values(string name)
        {
            if (shapes.TryGetValue(name, out Dim[] dims)) return dims;
            if (Constants.TryGetValue(name, out OnnxTensor tensor) && tensor.Rank <= 1) return tensor.ToLongs().Select(Dim.Of).ToArray();
            return null;
        }

        /// <summary>
        /// Runs a node of shape arithmetic: one whose inputs are all shapes or constants, at least one of them a shape.
        /// Returns false for any other node
        /// </summary>
        public bool TryRunShapeNode(OnnxNode node)
        {
            string[] inputs = node.Inputs.Where(x => x.Length > 0).ToArray();
            if (!inputs.Any(IsShape) || !inputs.All(x => IsShape(x) || IsConstant(x))) return false;

            Dim[] first = Values(node.Inputs[0]) ?? throw Unsupported(node, "it computes with a shape in a way that does not convert");
            Dim[] result;
            switch (node.OpType)
            {
                case "Identity":
                case "Cast":
                case "Squeeze":
                case "Unsqueeze":
                case "Reshape":
                    result = first;
                    break;
                case "Gather":
                    if (Int(node, "axis", 0) != 0) throw Unsupported(node, "only Gather along the only axis of a shape is supported");
                    Dim[] indices = Values(node.Inputs[1]) ?? throw Unsupported(node, "the indices must be constant");
                    result = indices.Select(i => first[Axis((int)i.Value, first.Length, clamp: false)]).ToArray();
                    break;
                case "Concat":
                    result = node.Inputs.Where(x => x.Length > 0).SelectMany(x => Values(x) ?? throw Unsupported(node, "it joins a value that is not a shape")).ToArray();
                    break;
                case "Slice":
                    result = Slice(node, first);
                    break;
                case "Add":
                case "Sub":
                case "Mul":
                case "Div":
                    result = Arithmetic(node, first, Values(node.Inputs[1]) ?? throw Unsupported(node, "both operands must be shapes or constants"));
                    break;
                default:
                    throw Unsupported(node, "it computes with a shape in a way that does not convert");
            }

            shapes[node.Outputs[0]] = result;
            return true;
        }

        /// <summary>
        /// The target shape of a Reshape node, where 0 copies the dimension of the input at the same index and -1 is
        /// what is left; throws when it is not known while converting
        /// </summary>
        public Dim[] ReshapeTarget(OnnxNode node, IReadOnlyList<Dim> input)
        {
            Dim[] target = Values(node.Inputs[1]) ?? throw Unsupported(node, "the target shape must be constant or computed from shapes");
            bool allowZero = Int(node, "allowzero", 0) != 0;
            var result = new Dim[target.Length];
            for (int i = 0; i < target.Length; i++)
            {
                Dim dim = target[i];
                if (dim.IsKnown && dim.Value == 0 && !allowZero)
                {
                    if (i >= input.Count) throw Unsupported(node, "0 copies a dimension the input does not have");
                    dim = input[i];
                }
                else if (dim.IsKnown && (dim.Value < -1 || dim.Value == 0))
                {
                    throw Unsupported(node, $"the target dimension {dim.Value} is not supported");
                }

                result[i] = dim;
            }

            if (result.Count(x => x.IsKnown && x.Value == -1) > 1) throw Unsupported(node, "the target shape has more than one -1");
            return result;
        }

        /// <summary>
        /// The axes of a Squeeze or Unsqueeze node: an attribute before opset 13, a constant input from then on
        /// </summary>
        public int[] AxesOf(OnnxNode node, int rank)
        {
            long[] axes = AxesValues(node);
            return axes?.Select(a => Axis((int)a, rank, clamp: false)).OrderBy(a => a).ToArray();
        }

        /// <summary>
        /// The raw axes of a node that takes them as attribute or, in later opsets, as its second input; null for none
        /// </summary>
        public long[] AxesValues(OnnxNode node)
        {
            if (node.Attributes.TryGetValue("axes", out OnnxAttribute attribute)) return attribute.Ints.ToArray();
            if (node.Inputs.Count < 2 || node.Inputs[1].Length == 0) return null;
            Dim[] axes = Values(node.Inputs[1]);
            if (axes == null || axes.Any(x => !x.IsKnown)) throw Unsupported(node, "the axes must be constant");
            return axes.Select(x => x.Value).ToArray();
        }

        private Dim[] Slice(OnnxNode node, Dim[] data)
        {
            long[] starts, ends, axes, steps = null;
            if (Opset < 10)
            {
                starts = node.Attributes.TryGetValue("starts", out OnnxAttribute s) ? s.Ints.ToArray() : null;
                ends = node.Attributes.TryGetValue("ends", out OnnxAttribute e) ? e.Ints.ToArray() : null;
                axes = node.Attributes.TryGetValue("axes", out OnnxAttribute a) ? a.Ints.ToArray() : null;
            }
            else
            {
                starts = Known(node, 1);
                ends = Known(node, 2);
                axes = node.Inputs.Count > 3 && node.Inputs[3].Length > 0 ? Known(node, 3) : null;
                steps = node.Inputs.Count > 4 && node.Inputs[4].Length > 0 ? Known(node, 4) : null;
            }

            if (starts == null || ends == null || starts.Length != 1 || ends.Length != 1 || (axes != null && (axes.Length != 1 || (axes[0] != 0 && axes[0] != -1))))
                throw Unsupported(node, "only a constant slice of the one axis of a shape is supported");
            long step = steps?[0] ?? 1;
            if (step != 1) throw Unsupported(node, "only slices with step 1 are supported");

            long length = data.Length;
            long start = Math.Clamp(starts[0] < 0 ? starts[0] + length : starts[0], 0, length);
            long end = Math.Clamp(ends[0] < 0 ? ends[0] + length : ends[0], 0, length);
            return data.Skip((int)start).Take((int)Math.Max(0, end - start)).ToArray();
        }

        private long[] Known(OnnxNode node, int input)
        {
            Dim[] values = Values(node.Inputs[input]);
            if (values == null || values.Any(x => !x.IsKnown)) throw Unsupported(node, "its parameters must be constant");
            return values.Select(x => x.Value).ToArray();
        }

        private Dim[] Arithmetic(OnnxNode node, Dim[] left, Dim[] right)
        {
            int length = Math.Max(left.Length, right.Length);
            if ((left.Length != 1 && left.Length != length) || (right.Length != 1 && right.Length != length))
                throw Unsupported(node, "the operands do not broadcast");

            var result = new Dim[length];
            for (int i = 0; i < length; i++)
            {
                Dim a = left[left.Length == 1 ? 0 : i], b = right[right.Length == 1 ? 0 : i];
                if (!a.IsKnown || !b.IsKnown)
                {
                    // the product of a size with 1 stays that size; anything else is unknown while converting
                    result[i] = node.OpType is "Mul" or "Div" && b.IsKnown && b.Value == 1 ? a
                              : node.OpType == "Mul" && a.IsKnown && a.Value == 1 ? b
                              : Unknown();
                    continue;
                }

                result[i] = Dim.Of(node.OpType switch
                {
                    "Add" => a.Value + b.Value,
                    "Sub" => a.Value - b.Value,
                    "Mul" => a.Value * b.Value,
                    _ => b.Value == 0 ? throw Unsupported(node, "it divides by 0") : a.Value / b.Value
                });
            }

            return result;
        }

        /// <summary>
        /// An axis in [0, rank), counted from the end when negative
        /// </summary>
        public static int Axis(int axis, int rank, bool clamp)
        {
            int value = axis < 0 ? axis + rank : axis;
            if (clamp) return Math.Clamp(value, 0, rank);
            if (value < 0 || value >= rank) throw new NotSupportedException($"The axis {axis} does not exist in a tensor of rank {rank}");
            return value;
        }

        public static long Int(OnnxNode node, string name, long fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Int : fallback;

        public static float Float(OnnxNode node, string name, float fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Float : fallback;

        public static string String(OnnxNode node, string name, string fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.String : fallback;

        /// <summary>
        /// The integers of an attribute, or <paramref name="fallback"/> when the node does not have it
        /// </summary>
        public static long[] Ints(OnnxNode node, string name, long[] fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Ints.ToArray() : fallback;

        /// <summary>
        /// Whether the output at <paramref name="index"/> is named, so that later nodes may read it
        /// </summary>
        public static bool HasOutput(OnnxNode node, int index) => node.Outputs.Count > index && node.Outputs[index].Length > 0;

        /// <summary>
        /// The constant float tensor of an input, or null when the input is empty
        /// </summary>
        public OnnxTensor FloatInput(OnnxNode node, int index, string what)
        {
            if (node.Inputs.Count <= index || node.Inputs[index].Length == 0) return null;
            if (!Constants.TryGetValue(node.Inputs[index], out OnnxTensor tensor) || !tensor.IsFloat) throw Unsupported(node, $"the {what} must be a constant float tensor");
            return tensor;
        }
    }
}
