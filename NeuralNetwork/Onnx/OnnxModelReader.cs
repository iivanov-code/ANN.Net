using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace ANN.Net.Onnx
{
    internal sealed class OnnxAttribute
    {
        public long Int { get; set; }

        public float Float { get; set; }

        public string String { get; set; }

        public OnnxTensor Tensor { get; set; }

        public List<long> Ints { get; } = new List<long>();

        public List<float> Floats { get; } = new List<float>();

        public List<string> Strings { get; } = new List<string>();

        /// <summary>
        /// The graph of a GRAPH attribute, such as a branch of If or the body of Loop and Scan
        /// </summary>
        public OnnxGraphDefinition Graph { get; set; }

        /// <summary>
        /// The graphs of a GRAPHS attribute
        /// </summary>
        public List<OnnxGraphDefinition> Graphs { get; } = new List<OnnxGraphDefinition>();
    }

    internal sealed class OnnxNode
    {
        public string OpType { get; set; }

        public string Domain { get; set; } = string.Empty;

        public string Name { get; set; }

        public List<string> Inputs { get; } = new List<string>();

        public List<string> Outputs { get; } = new List<string>();

        public Dictionary<string, OnnxAttribute> Attributes { get; } = new Dictionary<string, OnnxAttribute>(StringComparer.Ordinal);
    }

    internal sealed class OnnxGraphDefinition
    {
        public List<OnnxNode> Nodes { get; } = new List<OnnxNode>();

        public Dictionary<string, OnnxTensor> Initializers { get; } = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal);

        public List<OnnxValueInfo> Inputs { get; } = new List<OnnxValueInfo>();

        public List<OnnxValueInfo> Outputs { get; } = new List<OnnxValueInfo>();

        public long OpsetVersion { get; set; }

        public string ProducerName { get; set; }

        public string Name { get; set; }
    }

    /// <summary>
    /// Reads the ModelProto of onnx.proto into nodes, initializers, inputs and outputs, with the subgraphs of If, Loop and
    /// Scan and the tensors kept in external files
    /// </summary>
    internal static class OnnxModelReader
    {
        private const int FloatType = 1, Uint8Type = 2, Int8Type = 3, Uint16Type = 4, Int16Type = 5, Int32Type = 6, Int64Type = 7,
                          BoolType = 9, Float16Type = 10, DoubleType = 11, Uint32Type = 12, Uint64Type = 13, BFloat16Type = 16;

        /// <summary>
        /// Reads a model; tensors whose data_location is EXTERNAL are read from files of
        /// <paramref name="externalDataDirectory"/> (null when the model comes without its directory)
        /// </summary>
        public static OnnxGraphDefinition Read(ReadOnlySpan<byte> model, string externalDataDirectory = null)
        {
            var definition = new OnnxGraphDefinition { OpsetVersion = -1 };
            var external = new OnnxExternalData(externalDataDirectory);
            bool hasGraph = false;
            var reader = new ProtoReader(model);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 2:
                        definition.ProducerName = reader.String();
                        break;
                    case 7:
                        ReadGraph(reader.Bytes(), definition, external);
                        hasGraph = true;
                        break;
                    case 8:
                        ReadOpset(reader.Bytes(), definition);
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (!hasGraph) throw new InvalidDataException("The file holds no ONNX graph");
            if (definition.OpsetVersion < 0) definition.OpsetVersion = 1;
            ShareOpset(definition, definition.OpsetVersion);
            return definition;
        }

        /// <summary>
        /// Subgraphs run with the operator set of the model
        /// </summary>
        private static void ShareOpset(OnnxGraphDefinition graph, long opset)
        {
            graph.OpsetVersion = opset;
            foreach (OnnxAttribute attribute in graph.Nodes.SelectMany(x => x.Attributes.Values))
            {
                if (attribute.Graph != null) ShareOpset(attribute.Graph, opset);
                foreach (OnnxGraphDefinition subgraph in attribute.Graphs) ShareOpset(subgraph, opset);
            }
        }

        private static void ReadOpset(ReadOnlySpan<byte> data, OnnxGraphDefinition definition)
        {
            string domain = string.Empty;
            long version = 0;
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                if (reader.Field == 1) domain = reader.String();
                else if (reader.Field == 2) version = reader.Int64();
                else reader.Skip();
            }

            if (domain.Length == 0 || domain == "ai.onnx") definition.OpsetVersion = version;
        }

        private static void ReadGraph(ReadOnlySpan<byte> data, OnnxGraphDefinition definition, OnnxExternalData external)
        {
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        definition.Nodes.Add(ReadNode(reader.Bytes(), external));
                        break;
                    case 2:
                        definition.Name = reader.String();
                        break;
                    case 5:
                        var (name, tensor) = ReadTensor(reader.Bytes(), external);
                        definition.Initializers[name ?? string.Empty] = tensor;
                        break;
                    case 11:
                        definition.Inputs.Add(ReadValueInfo(reader.Bytes()));
                        break;
                    case 12:
                        definition.Outputs.Add(ReadValueInfo(reader.Bytes()));
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            // older models list their initializers among the inputs too
            definition.Inputs.RemoveAll(x => definition.Initializers.ContainsKey(x.Name));
        }

        private static OnnxNode ReadNode(ReadOnlySpan<byte> data, OnnxExternalData external)
        {
            var node = new OnnxNode();
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        node.Inputs.Add(reader.String());
                        break;
                    case 2:
                        node.Outputs.Add(reader.String());
                        break;
                    case 3:
                        node.Name = reader.String();
                        break;
                    case 4:
                        node.OpType = reader.String();
                        break;
                    case 5:
                        var (name, attribute) = ReadAttribute(reader.Bytes(), external);
                        node.Attributes[name] = attribute;
                        break;
                    case 7:
                        node.Domain = reader.String();
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (string.IsNullOrEmpty(node.OpType)) throw new InvalidDataException("An ONNX node has no operator");
            return node;
        }

        private static (string Name, OnnxAttribute Attribute) ReadAttribute(ReadOnlySpan<byte> data, OnnxExternalData external)
        {
            string name = null;
            var attribute = new OnnxAttribute();
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        name = reader.String();
                        break;
                    case 2:
                        attribute.Float = reader.Float();
                        break;
                    case 3:
                        attribute.Int = reader.Int64();
                        break;
                    case 4:
                        attribute.String = System.Text.Encoding.UTF8.GetString(reader.Bytes());
                        break;
                    case 5:
                        attribute.Tensor = ReadTensor(reader.Bytes(), external).Tensor;
                        break;
                    case 6:
                        attribute.Graph = ReadSubgraph(reader.Bytes(), external);
                        break;
                    case 11:
                        attribute.Graphs.Add(ReadSubgraph(reader.Bytes(), external));
                        break;
                    case 7:
                        reader.Floats(attribute.Floats);
                        break;
                    case 8:
                        reader.Int64s(attribute.Ints);
                        break;
                    case 9:
                        attribute.Strings.Add(reader.String());
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            return (name ?? throw new InvalidDataException("An ONNX attribute has no name"), attribute);
        }

        private static OnnxGraphDefinition ReadSubgraph(ReadOnlySpan<byte> data, OnnxExternalData external)
        {
            var graph = new OnnxGraphDefinition();
            ReadGraph(data, graph, external);
            return graph;
        }

        private static OnnxValueInfo ReadValueInfo(ReadOnlySpan<byte> data)
        {
            string name = null;
            int elementType = 0;
            List<int> dimensions = null;
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                if (reader.Field == 1)
                {
                    name = reader.String();
                    continue;
                }

                if (reader.Field != 2)
                {
                    reader.Skip();
                    continue;
                }

                // TypeProto.tensor_type
                var type = new ProtoReader(reader.Bytes());
                while (type.Next())
                {
                    if (type.Field != 1)
                    {
                        type.Skip();
                        continue;
                    }

                    var tensor = new ProtoReader(type.Bytes());
                    while (tensor.Next())
                    {
                        if (tensor.Field == 1)
                        {
                            elementType = (int)tensor.Int64();
                        }
                        else if (tensor.Field == 2)
                        {
                            dimensions = new List<int>();
                            var shape = new ProtoReader(tensor.Bytes());
                            while (shape.Next())
                            {
                                if (shape.Field != 1)
                                {
                                    shape.Skip();
                                    continue;
                                }

                                int value = -1;
                                var dimension = new ProtoReader(shape.Bytes());
                                while (dimension.Next())
                                {
                                    if (dimension.Field == 1) value = checked((int)dimension.Int64());
                                    else dimension.Skip();
                                }

                                dimensions.Add(value);
                            }
                        }
                        else
                        {
                            tensor.Skip();
                        }
                    }
                }
            }

            return new OnnxValueInfo(name ?? throw new InvalidDataException("An ONNX input or output has no name"), dimensions,
                                     elementType is FloatType or Float16Type or DoubleType or BFloat16Type || elementType == 0);
        }

        private static (string Name, OnnxTensor Tensor) ReadTensor(ReadOnlySpan<byte> data, OnnxExternalData externalData)
        {
            string name = null;
            int dataType = 0;
            var dimensions = new List<long>();
            ReadOnlySpan<byte> raw = default;
            bool hasRaw = false, external = false;
            var location = new Dictionary<string, string>(StringComparer.Ordinal);
            var floats = new List<float>();
            var longs = new List<long>();
            var doubles = new List<double>();

            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        reader.Int64s(dimensions);
                        break;
                    case 2:
                        dataType = (int)reader.Int64();
                        break;
                    case 4:
                        reader.Floats(floats);
                        break;
                    case 5:
                    case 7:
                    case 11:
                        reader.Int64s(longs);
                        break;
                    case 8:
                        name = reader.String();
                        break;
                    case 9:
                        raw = reader.Bytes();
                        hasRaw = true;
                        break;
                    case 10:
                        reader.Doubles(doubles);
                        break;
                    case 13:
                        ReadEntry(reader.Bytes(), location);
                        break;
                    case 14:
                        external = reader.Int64() == 1;
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (external)
            {
                raw = externalData.Read(name, location);
                hasRaw = true;
            }

            int[] shape = dimensions.Select(x => checked((int)x)).ToArray();
            int length = OnnxTensor.Size(shape);
            OnnxTensor tensor = dataType switch
            {
                FloatType or Float16Type or BFloat16Type or DoubleType => OnnxTensor.Floats(shape),
                BoolType => OnnxTensor.Booleans(shape),
                Uint8Type or Int8Type or Uint16Type or Int16Type or Int32Type or Int64Type or Uint32Type or Uint64Type => OnnxTensor.Integers(dataType, shape),
                _ => throw new NotSupportedException($"Tensor {name} has the unsupported data type {dataType}")
            };

            if (hasRaw)
            {
                int size = ElementSize(dataType);
                if (raw.Length != length * size) throw new InvalidDataException($"Tensor {name} has {raw.Length} bytes for {length} values");
                for (int i = 0; i < length; i++)
                {
                    ReadOnlySpan<byte> bytes = raw.Slice(i * size, size);
                    if (tensor.IsFloat) tensor.Data[i] = (float)RawValue(bytes, dataType);
                    else tensor.Int64Data[i] = RawInteger(bytes, dataType);
                }
            }
            else
            {
                // float16 and bfloat16 values sit in int32_data as their bits
                int count = dataType switch
                {
                    FloatType => floats.Count,
                    DoubleType => doubles.Count,
                    _ => longs.Count
                };
                if (count != length) throw new InvalidDataException($"Tensor {name} has {count} values for the shape [{string.Join(", ", shape)}]");
                for (int i = 0; i < length; i++)
                {
                    if (!tensor.IsFloat)
                    {
                        tensor.Int64Data[i] = dataType == BoolType ? (longs[i] != 0 ? 1 : 0) : longs[i];
                        continue;
                    }

                    tensor.Data[i] = dataType switch
                    {
                        FloatType => floats[i],
                        DoubleType => (float)doubles[i],
                        Float16Type => (float)BitConverter.UInt16BitsToHalf((ushort)longs[i]),
                        _ => BitConverter.Int32BitsToSingle((int)(longs[i] << 16))
                    };
                }
            }

            return (name, tensor);
        }

        /// <summary>
        /// A StringStringEntryProto: the key and value of an external data entry
        /// </summary>
        private static void ReadEntry(ReadOnlySpan<byte> data, Dictionary<string, string> entries)
        {
            string key = null, value = string.Empty;
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                if (reader.Field == 1) key = reader.String();
                else if (reader.Field == 2) value = reader.String();
                else reader.Skip();
            }

            if (key != null) entries[key] = value;
        }

        private static int ElementSize(int dataType) => dataType switch
        {
            Uint8Type or Int8Type or BoolType => 1,
            Uint16Type or Int16Type or Float16Type or BFloat16Type => 2,
            FloatType or Int32Type or Uint32Type => 4,
            _ => 8
        };

        private static double RawValue(ReadOnlySpan<byte> bytes, int dataType) => dataType switch
        {
            FloatType => BinaryPrimitives.ReadSingleLittleEndian(bytes),
            DoubleType => BinaryPrimitives.ReadDoubleLittleEndian(bytes),
            Float16Type => (float)BinaryPrimitives.ReadHalfLittleEndian(bytes),
            _ => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes) << 16)
        };

        private static long RawInteger(ReadOnlySpan<byte> bytes, int dataType) => dataType switch
        {
            BoolType => bytes[0] != 0 ? 1 : 0,
            Uint8Type => bytes[0],
            Int8Type => (sbyte)bytes[0],
            Uint16Type => BinaryPrimitives.ReadUInt16LittleEndian(bytes),
            Int16Type => BinaryPrimitives.ReadInt16LittleEndian(bytes),
            Int32Type => BinaryPrimitives.ReadInt32LittleEndian(bytes),
            Uint32Type => BinaryPrimitives.ReadUInt32LittleEndian(bytes),
            Uint64Type => unchecked((long)BinaryPrimitives.ReadUInt64LittleEndian(bytes)),
            _ => BinaryPrimitives.ReadInt64LittleEndian(bytes)
        };
    }
}
