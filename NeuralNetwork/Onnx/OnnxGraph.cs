using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Compact;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Collects the nodes and initializers of an ONNX graph and encodes them as a ModelProto
    /// (field numbers from onnx.proto)
    /// </summary>
    internal sealed class OnnxGraph
    {
        public const int OpsetVersion = 13;
        private const long IrVersion = 7;

        private const int FloatType = 1;
        private const int Int64Type = 7;
        private const int Int8Type = 3;
        private const int Float16Type = 10;

        public const int DoubleType = 11;

        private const int AttributeFloat = 1;
        private const int AttributeInt = 2;
        private const int AttributeString = 3;
        private const int AttributeTensor = 4;
        private const int AttributeGraph = 5;
        private const int AttributeFloats = 6;
        private const int AttributeInts = 7;
        private const int AttributeStrings = 8;

        private readonly List<Action<ProtoWriter>> nodes = new List<Action<ProtoWriter>>();
        private readonly List<Action<ProtoWriter>> initializers = new List<Action<ProtoWriter>>();
        private readonly string scope;
        private int counter;

        public OnnxGraph()
            : this(null)
        {
        }

        /// <param name="scope">Prefix of the value names, so that a subgraph's names differ from those around it</param>
        public OnnxGraph(string scope)
        {
            this.scope = scope;
        }

        /// <summary>
        /// Unique value name
        /// </summary>
        public string Name(string prefix)
        {
            return scope == null
                ? string.Create(CultureInfo.InvariantCulture, $"{prefix}_{counter++}")
                : string.Create(CultureInfo.InvariantCulture, $"{scope}_{prefix}_{counter++}");
        }

        public string FloatTensor(string prefix, float[] values, params long[] dims)
        {
            string name = Name(prefix);
            initializers.Add(w => WriteTensor(w, name, FloatType, MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), dims));
            return name;
        }

        /// <summary>
        /// Float weights stored in <paramref name="precision"/>: float16 initializers are cast to float, int8
        /// initializers are dequantized with one scale per index of <paramref name="channelAxis"/>, quantized exactly as
        /// compact networks quantize them
        /// </summary>
        public string WeightTensor(string prefix, float[] values, WeightPrecision precision, int channelAxis, params long[] dims)
        {
            switch (precision)
            {
                case WeightPrecision.Half:
                {
                    string name = Name(prefix + "_f16");
                    Half[] half = WeightMatrix.ToHalf(values);
                    initializers.Add(w => WriteTensor(w, name, Float16Type, MemoryMarshal.AsBytes(half.AsSpan()).ToArray(), dims));
                    return Node("Cast", new[] { name }, IntAttribute("to", FloatType));
                }

                case WeightPrecision.Int8:
                {
                    int channels = (int)dims[channelAxis];
                    int stride = (int)dims.Skip(channelAxis + 1).Aggregate(1L, (a, b) => a * b);
                    float[] scales = WeightMatrix.Int8Scales(values, channels, stride);
                    sbyte[] quantized = WeightMatrix.ToInt8(values, scales, channels, stride);

                    string name = Name(prefix + "_int8");
                    initializers.Add(w => WriteTensor(w, name, Int8Type, MemoryMarshal.AsBytes(quantized.AsSpan()).ToArray(), dims));
                    string zero = Name(prefix + "_zero_point");
                    initializers.Add(w => WriteTensor(w, zero, Int8Type, new byte[channels], channels));
                    return Node("DequantizeLinear", new[] { name, FloatTensor(prefix + "_scale", scales, channels), zero }, IntAttribute("axis", channelAxis));
                }

                default:
                    return FloatTensor(prefix, values, dims);
            }
        }

        /// <summary>
        /// An initializer of any data type from its little-endian bytes
        /// </summary>
        public string RawTensor(string prefix, int dataType, byte[] raw, params long[] dims)
        {
            string name = Name(prefix);
            initializers.Add(w => WriteTensor(w, name, dataType, raw, dims));
            return name;
        }

        public string DoubleTensor(string prefix, double[] values, params long[] dims)
        {
            return RawTensor(prefix, DoubleType, MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), dims);
        }

        /// <summary>
        /// An initializer whose data_location is EXTERNAL, with the given external_data entries (location, offset,
        /// length) and no data of its own
        /// </summary>
        public string ExternalTensor(string prefix, int dataType, IEnumerable<KeyValuePair<string, string>> entries, params long[] dims)
        {
            string name = Name(prefix);
            KeyValuePair<string, string>[] list = entries.ToArray();
            initializers.Add(w =>
            {
                foreach (long dim in dims) w.Int64(1, dim);
                w.Int64(2, dataType);
                w.String(8, name);
                foreach (var (key, value) in list) w.Message(13, e => e.String(1, key).String(2, value));
                w.Int64(14, 1);
            });
            return name;
        }

        public string Int64Tensor(string prefix, long[] values, params long[] dims)
        {
            string name = Name(prefix);
            initializers.Add(w => WriteTensor(w, name, Int64Type, MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), dims));
            return name;
        }

        public string Node(string opType, string[] inputs, Action<ProtoWriter> attributes = null, string output = null)
        {
            output ??= Name(opType);
            string name = Name(opType + "_node");

            nodes.Add(w =>
            {
                foreach (string input in inputs) w.String(1, input);
                w.String(2, output);
                w.String(3, name);
                w.String(4, opType);
                attributes?.Invoke(w);
            });

            return output;
        }

        /// <summary>
        /// A node with several outputs; returns their names
        /// </summary>
        public string[] Node(string opType, string[] inputs, int outputs, Action<ProtoWriter> attributes = null)
        {
            string[] names = Enumerable.Range(0, outputs).Select(_ => Name(opType)).ToArray();
            string name = Name(opType + "_node");

            nodes.Add(w =>
            {
                foreach (string input in inputs) w.String(1, input);
                foreach (string output in names) w.String(2, output);
                w.String(3, name);
                w.String(4, opType);
                attributes?.Invoke(w);
            });

            return names;
        }

        /// <summary>
        /// A node with the given outputs, any of which may be empty to leave an optional output out
        /// </summary>
        public void Node(string opType, string[] inputs, string[] outputs, Action<ProtoWriter> attributes)
        {
            string name = Name(opType + "_node");
            nodes.Add(w =>
            {
                foreach (string input in inputs) w.String(1, input);
                foreach (string output in outputs) w.String(2, output);
                w.String(3, name);
                w.String(4, opType);
                attributes?.Invoke(w);
            });
        }

        public static Action<ProtoWriter> IntAttribute(string name, long value)
        {
            return w => w.Message(5, a => a.String(1, name).Int64(3, value).Int64(20, AttributeInt));
        }

        public static Action<ProtoWriter> IntsAttribute(string name, params long[] values)
        {
            return w => w.Message(5, a =>
            {
                a.String(1, name);
                foreach (long value in values) a.Int64(8, value);
                a.Int64(20, AttributeInts);
            });
        }

        public static Action<ProtoWriter> StringAttribute(string name, string value)
        {
            return w => w.Message(5, a => a.String(1, name).String(4, value).Int64(20, AttributeString));
        }

        public static Action<ProtoWriter> StringsAttribute(string name, params string[] values)
        {
            return w => w.Message(5, a =>
            {
                a.String(1, name);
                foreach (string value in values) a.String(9, value);
                a.Int64(20, AttributeStrings);
            });
        }

        public static Action<ProtoWriter> FloatsAttribute(string name, params float[] values)
        {
            return w => w.Message(5, a =>
            {
                a.String(1, name);
                foreach (float value in values) a.Float(7, value);
                a.Int64(20, AttributeFloats);
            });
        }

        public static Action<ProtoWriter> FloatAttribute(string name, float value)
        {
            return w => w.Message(5, a => a.String(1, name).Float(2, value).Int64(20, AttributeFloat));
        }

        /// <summary>
        /// A GRAPH attribute, such as a branch of If or the body of Loop and Scan, from <see cref="ToGraph"/>
        /// </summary>
        public static Action<ProtoWriter> GraphAttribute(string name, Action<ProtoWriter> graph)
        {
            return w => w.Message(5, a => a.String(1, name).Message(6, graph).Int64(20, AttributeGraph));
        }

        /// <summary>
        /// Several attributes of one node
        /// </summary>
        public static Action<ProtoWriter> Attributes(params Action<ProtoWriter>[] attributes)
        {
            return w =>
            {
                foreach (Action<ProtoWriter> attribute in attributes) attribute(w);
            };
        }

        public static Action<ProtoWriter> FloatTensorAttribute(string name, float value)
        {
            byte[] data = BitConverter.GetBytes(value);
            return w => w.Message(5, a => a.String(1, name).Message(5, t => WriteTensor(t, null, FloatType, data, 1)).Int64(20, AttributeTensor));
        }

        /// <summary>
        /// Encodes the model: one float input and one float output of shape [batch, width]
        /// </summary>
        public byte[] ToModel(string graphName, string inputName, int inputWidth, string outputName, int outputWidth, string docString)
        {
            var model = new ProtoWriter();
            model.Int64(1, IrVersion)
                 .String(2, "ANN.Net")
                 .String(3, typeof(OnnxGraph).Assembly.GetName().Version?.ToString() ?? "1.0")
                 .Message(7, graph =>
                 {
                     foreach (var node in nodes) graph.Message(1, node);
                     graph.String(2, graphName);
                     foreach (var initializer in initializers) graph.Message(5, initializer);
                     if (!string.IsNullOrEmpty(docString)) graph.String(10, docString);
                     graph.Message(11, v => WriteValueInfo(v, inputName, inputWidth));
                     graph.Message(12, v => WriteValueInfo(v, outputName, outputWidth));
                 })
                 .Message(8, opset => opset.String(1, string.Empty).Int64(2, OpsetVersion));

            return model.ToArray();
        }

        /// <summary>
        /// Encodes the model with any inputs (dimensions below 0 are left open) and outputs of the given data types, for
        /// operator set <paramref name="opset"/>
        /// </summary>
        public byte[] ToModel(IEnumerable<(string Name, int DataType, long[] Dims)> inputs, IEnumerable<(string Name, int DataType)> outputs, long opset)
        {
            var model = new ProtoWriter();
            model.Int64(1, opset >= 19 ? 9 : opset >= 15 ? 8 : IrVersion)
                 .String(2, "ANN.Net")
                 .Message(7, ToGraph("graph", inputs, outputs))
                 .Message(8, set => set.String(1, string.Empty).Int64(2, opset));

            return model.ToArray();
        }

        /// <summary>
        /// Encodes the model with float inputs and outputs whose dimensions are fixed sizes or named open sizes, for
        /// operator set <paramref name="opset"/>
        /// </summary>
        public byte[] ToModel(string graphName, IEnumerable<(string Name, OnnxDimension[] Dims)> inputs, IEnumerable<(string Name, OnnxDimension[] Dims)> outputs,
                              long opset, string docString)
            => ToModel(graphName, docString, opset, inputs.Select(FloatInfo), outputs.Select(FloatInfo));

        private static ValueInfo FloatInfo((string Name, OnnxDimension[] Dims) value)
            => new ValueInfo(value.Name, FloatType, value.Dims.Select(d => new Dimension(d.Size, d.Symbol)).ToArray());

        /// <summary>
        /// A dimension of a graph input or output: a fixed <paramref name="Size"/>, or a named open one when
        /// <paramref name="Symbol"/> is set; inputs that share a symbol must have the same size
        /// </summary>
        internal readonly record struct Dimension(long Size, string Symbol)
        {
            public static Dimension Open(string symbol) => new Dimension(-1, symbol);

            public static Dimension Fixed(long size) => new Dimension(size, null);
        }

        /// <summary>
        /// A graph input or output: its name, element type and dimensions
        /// </summary>
        internal sealed record ValueInfo(string Name, int DataType, IReadOnlyList<Dimension> Dimensions);

        /// <summary>
        /// Encodes the model with the given inputs and outputs, whose open dimensions have names, for operator set
        /// <paramref name="opset"/>
        /// </summary>
        public byte[] ToModel(string graphName, string docString, long opset, IEnumerable<ValueInfo> inputs, IEnumerable<ValueInfo> outputs)
        {
            var model = new ProtoWriter();
            model.Int64(1, opset >= 19 ? 9 : opset >= 15 ? 8 : IrVersion)
                 .String(2, "ANN.Net")
                 .String(3, typeof(OnnxGraph).Assembly.GetName().Version?.ToString() ?? "1.0")
                 .Message(7, graph =>
                 {
                     foreach (var node in nodes) graph.Message(1, node);
                     graph.String(2, graphName);
                     foreach (var initializer in initializers) graph.Message(5, initializer);
                     if (!string.IsNullOrEmpty(docString)) graph.String(10, docString);
                     foreach (ValueInfo input in inputs) graph.Message(11, v => WriteValueInfo(v, input));
                     foreach (ValueInfo output in outputs) graph.Message(12, v => WriteValueInfo(v, output));
                 })
                 .Message(8, set => set.String(1, string.Empty).Int64(2, opset));

            return model.ToArray();
        }

        /// <summary>
        /// A float scalar constant
        /// </summary>
        public string Scalar(float value) => FloatTensor("constant", new[] { value });

        /// <summary>
        /// A one-dimensional int64 constant, such as the axes of Squeeze, Unsqueeze and ReduceSum or a shape
        /// </summary>
        public string Int64s(string prefix, params long[] values) => Int64Tensor(prefix, values, values.Length);

        private static void WriteValueInfo(ProtoWriter w, ValueInfo info)
        {
            w.String(1, info.Name);
            w.Message(2, type => type.Message(1, tensor =>
            {
                tensor.Int64(1, info.DataType);
                tensor.Message(2, shape =>
                {
                    foreach (Dimension dimension in info.Dimensions)
                    {
                        shape.Message(1, d => _ = dimension.Symbol != null ? d.String(2, dimension.Symbol) : d.Int64(1, dimension.Size));
                    }
                });
            }));
        }

        /// <summary>
        /// Encodes the graph as a GraphProto with any inputs (dimensions below 0 are left open, null dimensions give no
        /// shape) and outputs of the given data types; for the subgraphs of <see cref="GraphAttribute"/> and for models
        /// </summary>
        public Action<ProtoWriter> ToGraph(string graphName, IEnumerable<(string Name, int DataType, long[] Dims)> inputs, IEnumerable<(string Name, int DataType)> outputs)
        {
            var inputList = inputs.ToList();
            var outputList = outputs.ToList();
            return graph =>
            {
                foreach (var node in nodes) graph.Message(1, node);
                graph.String(2, graphName);
                foreach (var initializer in initializers) graph.Message(5, initializer);
                foreach (var (name, dataType, dims) in inputList)
                {
                    graph.Message(11, v => v.String(1, name).Message(2, type => type.Message(1, tensor =>
                    {
                        tensor.Int64(1, dataType);
                        if (dims == null) return;
                        tensor.Message(2, shape =>
                        {
                            foreach (long dim in dims) shape.Message(1, d => _ = dim < 0 ? d.String(2, "n") : d.Int64(1, dim));
                        });
                    })));
                }

                foreach (var (name, dataType) in outputList)
                {
                    graph.Message(12, v => v.String(1, name).Message(2, type => type.Message(1, tensor => tensor.Int64(1, dataType))));
                }
            };
        }

        private static void WriteTensor(ProtoWriter w, string name, int dataType, byte[] rawData, params long[] dims)
        {
            foreach (long dim in dims) w.Int64(1, dim);
            w.Int64(2, dataType);
            if (name != null) w.String(8, name);
            w.Bytes(9, rawData);
        }

        private static void WriteValueInfo(ProtoWriter w, string name, int width)
        {
            w.String(1, name);
            w.Message(2, type => type.Message(1, tensor =>
            {
                tensor.Int64(1, FloatType);
                tensor.Message(2, shape =>
                {
                    shape.Message(1, dim => dim.String(2, "batch"));
                    shape.Message(1, dim => dim.Int64(1, width));
                });
            }));
        }
    }

    /// <summary>
    /// A dimension of a model input or output: a fixed size, or an open size with a name (such as "batch"), so that
    /// dimensions with the same name are known to be equal
    /// </summary>
    internal readonly record struct OnnxDimension(long Size, string Symbol)
    {
        public static OnnxDimension Fixed(long size) => new OnnxDimension(size, null);

        public static OnnxDimension Open(string name) => new OnnxDimension(-1, name);
    }
}
