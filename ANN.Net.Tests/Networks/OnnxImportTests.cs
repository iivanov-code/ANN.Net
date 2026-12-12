using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Onnx;
using Microsoft.ML.OnnxRuntime;
using Xunit;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Every operator of <see cref="OnnxImporter"/> computes what ONNX Runtime computes for the same small model
    /// </summary>
    public class OnnxImportTests
    {
        private const int FLOAT = 1, INT64 = 7, BOOL = 9;

        private static OnnxTensor F(params int[] shape) => Random(1, -2, 2, shape);

        private static OnnxTensor Random(int seed, double low, double high, params int[] shape)
        {
            var random = new Random(seed);
            return new OnnxTensor(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)(low + (random.NextDouble() * (high - low)))).ToArray(), shape);
        }

        private static OnnxTensor L(long[] values, params int[] shape) => new OnnxTensor(values, shape);

        private static void Check(string label, long opset, Func<G, string[], string> build, params OnnxTensor[] inputs) =>
            Check(label, opset, FLOAT, build, inputs);

        private static void Check(string label, long opset, int outputType, Func<G, string[], string> build, params OnnxTensor[] inputs)
        {
            var graph = new G();
            string[] names = inputs.Select((_, i) => $"x{i}").ToArray();
            string output = build(graph, names);
            byte[] model = graph.ToModel(inputs.Select((t, i) => (names[i], t.IsFloat ? FLOAT : INT64, t.Shape.Select(d => (long)d).ToArray())),
                                         new[] { (output, outputType) }, opset);

            using var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL };
            using var session = new InferenceSession(model, options);
            var values = inputs.Select(t => t.IsFloat
                ? OrtValue.CreateTensorValueFromMemory(t.Data, t.Shape.Select(d => (long)d).ToArray())
                : OrtValue.CreateTensorValueFromMemory(t.Int64Data, t.Shape.Select(d => (long)d).ToArray())).ToList();
            try
            {
                using var runOptions = new RunOptions();
                using var results = session.Run(runOptions, names, values, new[] { output });
                long[] shape = results[0].GetTensorTypeAndShape().Shape;
                double[] expected = outputType switch
                {
                    FLOAT => results[0].GetTensorDataAsSpan<float>().ToArray().Select(x => (double)x).ToArray(),
                    BOOL => results[0].GetTensorDataAsSpan<bool>().ToArray().Select(x => x ? 1.0 : 0).ToArray(),
                    _ => results[0].GetTensorDataAsSpan<long>().ToArray().Select(x => (double)x).ToArray()
                };

                OnnxTensor actual = OnnxImporter.Load(model).Run(names.Select((n, i) => (n, inputs[i])).ToDictionary(x => x.n, x => x.Item2))[output];
                Assert.True(shape.SequenceEqual(actual.Shape.Select(d => (long)d)),
                            $"{label}: ONNX Runtime gave the shape [{string.Join(", ", shape)}], the importer [{string.Join(", ", actual.Shape)}]");
                Assert.Equal(outputType == FLOAT, actual.IsFloat);
                double scale = Math.Max(1, expected.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max());
                for (int i = 0; i < expected.Length; i++)
                {
                    double value = actual.IsFloat ? actual.Data[i] : actual.Int64Data[i];
                    bool same = double.IsNaN(expected[i]) ? double.IsNaN(value) : Math.Abs(expected[i] - value) <= 2e-5 * scale || expected[i] == value;
                    Assert.True(same, $"{label}: value {i} is {expected[i]} in ONNX Runtime and {value} in the importer");
                }
            }
            finally
            {
                foreach (OrtValue value in values) value.Dispose();
            }
        }

        private static Action<ProtoWriter> A(params Action<ProtoWriter>[] attributes) => G.Attributes(attributes);

        private static Action<ProtoWriter> I(string name, long value) => G.IntAttribute(name, value);

        private static Action<ProtoWriter> Is(string name, params long[] values) => G.IntsAttribute(name, values);

        private static Action<ProtoWriter> Fl(string name, float value) => G.FloatAttribute(name, value);

        private static Action<ProtoWriter> S(string name, string value) => G.StringAttribute(name, value);

        [Theory]
        [InlineData("Abs")]
        [InlineData("Neg")]
        [InlineData("Exp")]
        [InlineData("Floor")]
        [InlineData("Ceil")]
        [InlineData("Round")]
        [InlineData("Sign")]
        [InlineData("Sin")]
        [InlineData("Cos")]
        [InlineData("Tan")]
        [InlineData("Atan")]
        [InlineData("Sinh")]
        [InlineData("Cosh")]
        [InlineData("Asinh")]
        [InlineData("Erf")]
        [InlineData("Relu")]
        [InlineData("Sigmoid")]
        [InlineData("Tanh")]
        [InlineData("Softplus")]
        [InlineData("Softsign")]
        [InlineData("HardSwish")]
        [InlineData("Mish")]
        [InlineData("Identity")]
        public void UnaryOperators_MatchOnnxRuntime(string op)
        {
            var x = new OnnxTensor(new[] { -2.5f, -1.5f, -0.5f, 0, 0.3f, 0.5f, 1.5f, 2.5f, 3.7f, -3.7f, 1e-3f, 8 }, 3, 4);
            Check(op, 18, (g, n) => g.Node(op, n), x);
        }

        [Theory]
        [InlineData("Log")]
        [InlineData("Sqrt")]
        [InlineData("Reciprocal")]
        [InlineData("Acosh")]
        public void UnaryOperatorsOfPositiveValues_MatchOnnxRuntime(string op)
        {
            Check(op, 13, (g, n) => g.Node(op, n), Random(2, 1, 5, 2, 5));
        }

        [Theory]
        [InlineData("Asin")]
        [InlineData("Acos")]
        [InlineData("Atanh")]
        public void UnaryOperatorsOfValuesBelowOne_MatchOnnxRuntime(string op)
        {
            Check(op, 13, (g, n) => g.Node(op, n), Random(3, -0.9, 0.9, 2, 5));
        }

        [Fact]
        public void ActivationsWithAttributes_MatchOnnxRuntime()
        {
            OnnxTensor x = F(2, 3, 4);
            Check("LeakyRelu", 13, (g, n) => g.Node("LeakyRelu", n, Fl("alpha", 0.3f)), x);
            Check("Elu", 13, (g, n) => g.Node("Elu", n, Fl("alpha", 0.7f)), x);
            Check("Selu", 13, (g, n) => g.Node("Selu", n), x);
            Check("Celu", 13, (g, n) => g.Node("Celu", n, Fl("alpha", 1.5f)), x);
            Check("HardSigmoid", 13, (g, n) => g.Node("HardSigmoid", n, A(Fl("alpha", 0.3f), Fl("beta", 0.4f))), x);
            Check("ThresholdedRelu", 13, (g, n) => g.Node("ThresholdedRelu", n, Fl("alpha", 0.5f)), x);
            Check("Shrink", 13, (g, n) => g.Node("Shrink", n, A(Fl("bias", 0.2f), Fl("lambd", 0.7f))), x);
            Check("Gelu", 20, (g, n) => g.Node("Gelu", n), x);
            Check("Gelu tanh", 20, (g, n) => g.Node("Gelu", n, S("approximate", "tanh")), x);
            Check("Clip", 13, (g, n) => g.Node("Clip", new[] { n[0], g.FloatTensor("min", new[] { -0.5f }), g.FloatTensor("max", new[] { 1.2f }) }), x);
            Check("Clip without max", 13, (g, n) => g.Node("Clip", new[] { n[0], g.FloatTensor("min", new[] { -0.5f }) }), x);
            Check("Clip opset 6", 6, (g, n) => g.Node("Clip", n, A(Fl("min", -1), Fl("max", 0.5f))), x);
            Check("PRelu", 13, (g, n) => g.Node("PRelu", new[] { n[0], g.FloatTensor("slope", new[] { 0.1f, 0.2f, 0.3f, 0.4f }, 4) }), x);
        }

        [Fact]
        public void BroadcastingArithmetic_MatchesOnnxRuntime()
        {
            foreach (string op in new[] { "Add", "Sub", "Mul", "Div", "Max", "Min", "Sum", "Mean" })
            {
                Check(op, 13, (g, n) => g.Node(op, n), F(2, 3, 4), Random(5, 0.5, 2, 4));
                Check(op + " both ways", 13, (g, n) => g.Node(op, n), F(2, 1, 4), Random(6, 0.5, 2, 3, 1));
            }

            Check("Pow", 13, (g, n) => g.Node("Pow", n), Random(7, 0.5, 2, 2, 3), Random(8, -2, 2, 3));
            Check("Max and Min with NaN", 13, (g, n) => g.Node("Min", new[] { g.Node("Max", n), n[1] }),
                  new OnnxTensor(new[] { float.NaN, 1, -2, 3 }, 4), new OnnxTensor(new[] { 0f, float.NaN, -1, 2 }, 4));
            Check("Max of three", 13, (g, n) => g.Node("Max", n), F(2, 3), Random(9, -1, 1, 3), Random(10, -1, 1, 2, 1));
            Check("Mod fmod", 13, (g, n) => g.Node("Mod", n, I("fmod", 1)), F(2, 3), Random(11, 0.5, 1.5, 3));
            Check("Integer Mod", 13, INT64, (g, n) => g.Node("Mod", n), L(new long[] { -7, 7, -3, 9 }, 4), L(new long[] { 3, -3, 2, 4 }, 4));
            Check("Integer Div", 13, INT64, (g, n) => g.Node("Div", n), L(new long[] { -7, 7, -3, 9 }, 4), L(new long[] { 2, -2, 2, 4 }, 4));
        }

        [Fact]
        public void ComparisonsAndWhere_MatchOnnxRuntime()
        {
            var a = new OnnxTensor(new[] { 1f, 2, 3, 4, 5, 6 }, 2, 3);
            var b = new OnnxTensor(new[] { 2f, 2, 5 }, 3);
            foreach (string op in new[] { "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual" })
            {
                Check(op, 16, BOOL, (g, n) => g.Node(op, n), a, b);
            }

            Check("Where", 16, (g, n) => g.Node("Where", new[] { g.Node("Greater", n), n[0], n[1] }), a, b);
            Check("And", 16, BOOL, (g, n) => g.Node("And", new[] { g.Node("Greater", n), g.Node("Less", new[] { n[0], g.FloatTensor("five", new[] { 5f }) }) }), a, b);
            Check("Or", 16, BOOL, (g, n) => g.Node("Or", new[] { g.Node("Equal", n), g.Node("Greater", n) }), a, b);
            Check("Xor", 16, BOOL, (g, n) => g.Node("Xor", new[] { g.Node("Equal", n), g.Node("Less", n) }), a, b);
            Check("Not", 16, BOOL, (g, n) => g.Node("Not", new[] { g.Node("Equal", n) }), a, b);
        }

        [Fact]
        public void MatrixProducts_MatchOnnxRuntime()
        {
            Check("MatMul 3-D", 13, (g, n) => g.Node("MatMul", n), F(2, 3, 4), Random(2, -1, 1, 4, 5));
            Check("MatMul vector", 13, (g, n) => g.Node("MatMul", n), F(4), Random(2, -1, 1, 4, 5));
            Check("MatMul by vector", 13, (g, n) => g.Node("MatMul", n), F(3, 4), Random(2, -1, 1, 4));
            Check("MatMul broadcast", 13, (g, n) => g.Node("MatMul", n), F(2, 1, 3, 4), Random(2, -1, 1, 3, 4, 2));
            Check("Gemm", 13, (g, n) => g.Node("Gemm", new[] { n[0], n[1], g.FloatTensor("c", new[] { 1f, 2, 3, 4, 5 }, 5) },
                                                A(I("transA", 1), I("transB", 1), Fl("alpha", 0.5f), Fl("beta", 2))), F(4, 3), Random(2, -1, 1, 5, 4));
            Check("Gemm without C", 13, (g, n) => g.Node("Gemm", n), F(3, 4), Random(2, -1, 1, 4, 5));
        }

        public static IEnumerable<object[]> Convolutions() => new[]
        {
            new object[] { "plain", new[] { 1, 3, 7, 6 }, new[] { 4, 3, 3, 3 }, A() },
            new object[] { "padded and strided", new[] { 2, 3, 7, 6 }, new[] { 4, 3, 3, 2 }, A(Is("pads", 1, 0, 2, 1), Is("strides", 2, 3)) },
            new object[] { "dilated", new[] { 1, 2, 9, 9 }, new[] { 3, 2, 3, 3 }, A(Is("dilations", 2, 3), Is("pads", 2, 2, 2, 2)) },
            new object[] { "grouped", new[] { 1, 4, 6, 6 }, new[] { 6, 2, 3, 3 }, A(I("group", 2), Is("pads", 1, 1, 1, 1)) },
            new object[] { "depthwise", new[] { 1, 3, 6, 6 }, new[] { 3, 1, 3, 3 }, A(I("group", 3)) },
            new object[] { "same upper", new[] { 1, 2, 7, 6 }, new[] { 3, 2, 4, 3 }, A(S("auto_pad", "SAME_UPPER"), Is("strides", 2, 2)) },
            new object[] { "same lower", new[] { 1, 2, 7, 6 }, new[] { 3, 2, 4, 3 }, A(S("auto_pad", "SAME_LOWER"), Is("strides", 2, 2)) },
            new object[] { "valid", new[] { 1, 2, 7, 6 }, new[] { 3, 2, 2, 2 }, A(S("auto_pad", "VALID"), Is("strides", 2, 2)) },
            new object[] { "1-D", new[] { 2, 3, 11 }, new[] { 4, 3, 3 }, A(Is("pads", 1, 2), Is("strides", 2), Is("dilations", 2)) },
        };

        [Theory]
        [MemberData(nameof(Convolutions))]
        public void Conv_MatchesOnnxRuntime(string label, int[] input, int[] weights, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            Check(label, 13, (g, n) => g.Node("Conv", new[] { n[0], n[1], g.FloatTensor("b", Random(4, -1, 1, weights[0]).Data, weights[0]) }, attributes),
                  F(input), Random(3, -1, 1, weights));
            Check(label + " without bias", 13, (g, n) => g.Node("Conv", n, attributes), F(input), Random(3, -1, 1, weights));
        }

        public static IEnumerable<object[]> TransposedConvolutions() => new[]
        {
            new object[] { "plain", new[] { 1, 3, 4, 5 }, new[] { 3, 2, 3, 3 }, A() },
            new object[] { "strided", new[] { 2, 3, 4, 5 }, new[] { 3, 2, 3, 2 }, A(Is("strides", 2, 3), Is("pads", 1, 0, 0, 1), Is("output_padding", 1, 2)) },
            new object[] { "grouped and dilated", new[] { 1, 4, 4, 4 }, new[] { 4, 3, 2, 2 }, A(I("group", 2), Is("dilations", 2, 1), Is("strides", 2, 2)) },
            new object[] { "output shape", new[] { 1, 2, 3, 3 }, new[] { 2, 2, 3, 3 }, A(Is("strides", 2, 2), Is("output_shape", 6, 6)) },
            new object[] { "same upper", new[] { 1, 2, 3, 4 }, new[] { 2, 3, 3, 3 }, A(Is("strides", 2, 2), S("auto_pad", "SAME_UPPER")) },
            new object[] { "1-D", new[] { 1, 2, 5 }, new[] { 2, 3, 3 }, A(Is("strides", 2), Is("pads", 1, 0)) },
        };

        [Theory]
        [MemberData(nameof(TransposedConvolutions))]
        public void ConvTranspose_MatchesOnnxRuntime(string label, int[] input, int[] weights, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            int filters = weights[1] * (label.StartsWith("grouped", StringComparison.Ordinal) ? 2 : 1);
            Check(label, 13, (g, n) => g.Node("ConvTranspose", new[] { n[0], n[1], g.FloatTensor("b", Random(4, -1, 1, filters).Data, filters) }, attributes),
                  F(input), Random(3, -1, 1, weights));
        }

        public static IEnumerable<object[]> Pools() => new[]
        {
            new object[] { "plain", new[] { 1, 2, 6, 7 }, A(Is("kernel_shape", 2, 2)) },
            new object[] { "strided and padded", new[] { 2, 2, 7, 7 }, A(Is("kernel_shape", 3, 2), Is("strides", 2, 2), Is("pads", 1, 0, 1, 1)) },
            new object[] { "ceil mode", new[] { 1, 2, 7, 6 }, A(Is("kernel_shape", 3, 3), Is("strides", 2, 2), I("ceil_mode", 1)) },
            new object[] { "ceil mode padded", new[] { 1, 1, 6, 6 }, A(Is("kernel_shape", 3, 3), Is("strides", 2, 2), Is("pads", 1, 1, 1, 1), I("ceil_mode", 1)) },
            new object[] { "ceil mode without a window in the trailing padding", new[] { 1, 1, 6, 6 }, A(Is("kernel_shape", 2, 2), Is("strides", 2, 2), Is("pads", 0, 0, 1, 1), I("ceil_mode", 1)) },
            new object[] { "same upper", new[] { 1, 2, 7, 6 }, A(Is("kernel_shape", 3, 2), Is("strides", 2, 2), S("auto_pad", "SAME_UPPER")) },
            new object[] { "1-D", new[] { 2, 3, 9 }, A(Is("kernel_shape", 3), Is("strides", 2), Is("pads", 1, 1)) },
        };

        [Theory]
        [MemberData(nameof(Pools))]
        public void Pools_MatchOnnxRuntime(string label, int[] input, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            Check("MaxPool " + label, 13, (g, n) => g.Node("MaxPool", n, attributes), F(input));
            Check("AveragePool " + label, 13, (g, n) => g.Node("AveragePool", n, attributes), F(input));
            Check("AveragePool counting padding " + label, 13, (g, n) => g.Node("AveragePool", n, A(attributes, I("count_include_pad", 1))), F(input));
        }

        [Fact]
        public void PoolsAndNormalizations_MatchOnnxRuntime()
        {
            Check("MaxPool dilated", 13, (g, n) => g.Node("MaxPool", n, A(Is("kernel_shape", 2, 2), Is("dilations", 2, 2))), F(1, 2, 7, 7));
            Check("GlobalAveragePool", 13, (g, n) => g.Node("GlobalAveragePool", n), F(2, 3, 4, 5));
            Check("GlobalMaxPool", 13, (g, n) => g.Node("GlobalMaxPool", n), F(2, 3, 4, 5));
            Check("GlobalAveragePool 1-D", 13, (g, n) => g.Node("GlobalAveragePool", n), F(2, 3, 5));

            float[] Channels(int seed, double low) => Random(seed, low, 2, 3).Data;
            Check("BatchNormalization", 13, (g, n) => g.Node("BatchNormalization", new[] { n[0], g.FloatTensor("s", Channels(1, -1), 3), g.FloatTensor("b", Channels(2, -1), 3),
                                                                                          g.FloatTensor("m", Channels(3, -1), 3), g.FloatTensor("v", Channels(4, 0.1), 3) },
                                                                Fl("epsilon", 1e-3f)), F(2, 3, 4, 2));
            Check("InstanceNormalization", 13, (g, n) => g.Node("InstanceNormalization", new[] { n[0], g.FloatTensor("s", Channels(1, -1), 3), g.FloatTensor("b", Channels(2, -1), 3) }),
                  F(2, 3, 4, 2));
            Check("LayerNormalization", 17, (g, n) => g.Node("LayerNormalization", new[] { n[0], g.FloatTensor("s", Random(5, -1, 1, 4).Data, 4), g.FloatTensor("b", Random(6, -1, 1, 4).Data, 4) }),
                  F(2, 3, 4));
            Check("LayerNormalization over two axes", 17, (g, n) => g.Node("LayerNormalization", new[] { n[0], g.FloatTensor("s", Random(5, -1, 1, 12).Data, 3, 4) }, I("axis", 1)),
                  F(2, 3, 4));
        }

        [Fact]
        public void SoftMaxes_MatchOnnxRuntime()
        {
            OnnxTensor x = F(2, 3, 4);
            Check("Softmax", 13, (g, n) => g.Node("Softmax", n), x);
            Check("Softmax axis 1", 13, (g, n) => g.Node("Softmax", n, I("axis", 1)), x);
            Check("LogSoftmax axis 0", 13, (g, n) => g.Node("LogSoftmax", n, I("axis", 0)), x);
            Check("Softmax opset 11 flattens", 11, (g, n) => g.Node("Softmax", n, I("axis", 1)), x);
            Check("LogSoftmax opset 11", 11, (g, n) => g.Node("LogSoftmax", n), x);
        }

        [Fact]
        public void Reductions_MatchOnnxRuntime()
        {
            OnnxTensor x = Random(1, 0.2, 2, 2, 3, 4);
            foreach (string op in new[] { "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2", "ReduceSumSquare", "ReduceLogSumExp" })
            {
                Check(op, 13, (g, n) => g.Node(op, n, Is("axes", 1, -1)), x);
                Check(op + " keeping nothing", 13, (g, n) => g.Node(op, n, A(Is("axes", 0), I("keepdims", 0))), x);
                Check(op + " everything", 13, (g, n) => g.Node(op, n), x);
                Check(op + " opset 18", 18, (g, n) => g.Node(op, new[] { n[0], g.Int64Tensor("axes", new long[] { 2 }, 1) }), x);
            }

            Check("ReduceSum", 13, (g, n) => g.Node("ReduceSum", new[] { n[0], g.Int64Tensor("axes", new long[] { 0, 2 }, 2) }, I("keepdims", 0)), x);
            Check("ReduceSum of nothing", 13, (g, n) => g.Node("ReduceSum", n), x);
            Check("ArgMax", 13, INT64, (g, n) => g.Node("ArgMax", n, A(I("axis", 1), I("keepdims", 0))), x);
            Check("ArgMin last", 13, INT64, (g, n) => g.Node("ArgMin", n, A(I("axis", -1), I("select_last_index", 1))),
                  new OnnxTensor(new[] { 1f, 0, 0, 2, 3, 3, 1, 3 }, 2, 4));
            Check("ArgMax last", 13, INT64, (g, n) => g.Node("ArgMax", n, A(I("axis", -1), I("select_last_index", 1))),
                  new OnnxTensor(new[] { 1f, 2, 2, 0, 3, 3, 1, 3 }, 2, 4));
        }

        [Fact]
        public void ShapeOperators_MatchOnnxRuntime()
        {
            OnnxTensor x = F(2, 3, 4);
            Check("Reshape", 13, (g, n) => g.Node("Reshape", new[] { n[0], g.Int64Tensor("s", new long[] { 0, -1, 2 }, 3) }), x);
            Check("Flatten", 13, (g, n) => g.Node("Flatten", n, I("axis", 2)), x);
            Check("Flatten 0", 13, (g, n) => g.Node("Flatten", n, I("axis", 0)), x);
            Check("Transpose", 13, (g, n) => g.Node("Transpose", n, Is("perm", 2, 0, 1)), x);
            Check("Transpose reversed", 13, (g, n) => g.Node("Transpose", n), x);
            Check("Unsqueeze", 13, (g, n) => g.Node("Unsqueeze", new[] { n[0], g.Int64Tensor("a", new long[] { 0, -1 }, 2) }), x);
            Check("Unsqueeze opset 11", 11, (g, n) => g.Node("Unsqueeze", n, Is("axes", 1)), x);
            Check("Squeeze", 13, (g, n) => g.Node("Squeeze", new[] { n[0], g.Int64Tensor("a", new long[] { 1 }, 1) }), F(2, 1, 3, 1));
            Check("Squeeze all", 13, (g, n) => g.Node("Squeeze", n), F(2, 1, 3, 1));
            Check("Concat", 13, (g, n) => g.Node("Concat", new[] { n[0], n[1], n[0] }, I("axis", -1)), x, Random(2, -1, 1, 2, 3, 2));
            Check("Slice", 13, (g, n) => g.Node("Slice", new[] { n[0], g.Int64Tensor("s", new long[] { 1, -1 }, 2), g.Int64Tensor("e", new long[] { long.MaxValue, 0 }, 2),
                                                                 g.Int64Tensor("a", new long[] { 1, 2 }, 2), g.Int64Tensor("t", new long[] { 1, -2 }, 2) }), x);
            Check("Slice opset 9", 9, (g, n) => g.Node("Slice", n, A(Is("starts", 0, 1), Is("ends", 1, 3), Is("axes", 0, 2))), x);
            Check("Gather", 13, (g, n) => g.Node("Gather", new[] { n[0], g.Int64Tensor("i", new long[] { 2, -1, 0, 1 }, 2, 2) }, I("axis", 1)), x);
            Check("Gather scalar", 13, (g, n) => g.Node("Gather", new[] { n[0], g.Int64Tensor("i", new long[] { 1 }) }), x);
            Check("Expand", 13, (g, n) => g.Node("Expand", new[] { n[0], g.Int64Tensor("s", new long[] { 2, 1, 3, 4 }, 4) }), F(3, 1));
            Check("Tile", 13, (g, n) => g.Node("Tile", new[] { n[0], g.Int64Tensor("r", new long[] { 2, 1, 3 }, 3) }), x);
            Check("Pad", 13, (g, n) => g.Node("Pad", new[] { n[0], g.Int64Tensor("p", new long[] { 0, 1, 2, 1, 0, 1 }, 6), g.FloatTensor("v", new[] { 0.5f }) }), x);
            Check("Pad reflect", 13, (g, n) => g.Node("Pad", new[] { n[0], g.Int64Tensor("p", new long[] { 0, 2, 1, 0, 1, 3 }, 6) }, S("mode", "reflect")), x);
            Check("Pad edge", 13, (g, n) => g.Node("Pad", new[] { n[0], g.Int64Tensor("p", new long[] { 1, 0, 2, 0, 2, 1 }, 6) }, S("mode", "edge")), x);
            Check("Pad opset 2", 2, (g, n) => g.Node("Pad", n, A(Is("pads", 0, 1, 1, 0, 0, 2), Fl("value", -1))), x);
            Check("Shape", 15, INT64, (g, n) => g.Node("Shape", n, I("start", 1)), x);
            Check("Size", 13, INT64, (g, n) => g.Node("Size", n), x);
            Check("ConstantOfShape", 13, (g, n) => g.Node("ConstantOfShape", new[] { g.Node("Shape", n) }, G.FloatTensorAttribute("value", 2.5f)), x);
            Check("Range", 13, INT64, (g, n) => g.Node("Range", new[] { g.Int64Tensor("a", new long[] { 3 }), g.Int64Tensor("b", new long[] { 17 }), g.Int64Tensor("c", new long[] { 4 }) }),
                  x);
            Check("Constant", 13, (g, n) => g.Node("Add", new[] { n[0], g.Node("Constant", Array.Empty<string>(), G.FloatTensorAttribute("value", 1.5f)) }), x);
            Check("Split", 13, (g, n) =>
            {
                string[] parts = g.Node("Split", new[] { n[0], g.Int64Tensor("s", new long[] { 1, 3 }, 2) }, 2, I("axis", 2));
                return g.Node("Concat", new[] { g.Node("Mul", new[] { parts[1], g.FloatTensor("k", new[] { 2f }) }), parts[0] }, I("axis", 2));
            }, x);
            Check("Split evenly", 18, (g, n) =>
            {
                string[] parts = g.Node("Split", n, 3, A(I("axis", 1), I("num_outputs", 3)));
                return g.Node("Sub", new[] { parts[2], parts[0] });
            }, x);
            Check("Shape arithmetic", 13, (g, n) =>
            {
                // the reshape target is computed from the input's shape, as exported PyTorch models do
                string shape = g.Node("Shape", n);
                string batch = g.Node("Gather", new[] { shape, g.Int64Tensor("zero", new long[] { 0 }, 1) });
                string target = g.Node("Concat", new[] { batch, g.Int64Tensor("rest", new long[] { -1 }, 1) }, I("axis", 0));
                return g.Node("Reshape", new[] { n[0], target });
            }, x);
            Check("Cast", 13, (g, n) => g.Node("Cast", new[] { g.Node("Cast", n, I("to", 6)) }, I("to", 1)), Random(4, -5, 5, 3, 4));
            Check("Cast half", 13, (g, n) => g.Node("Cast", new[] { g.Node("Cast", n, I("to", 10)) }, I("to", 1)), Random(4, -5, 5, 3, 4));
            Check("Integer arithmetic", 13, INT64, (g, n) => g.Node("Mul", new[] { g.Node("Add", n), g.Int64Tensor("k", new long[] { -3 }) }),
                  L(new long[] { 1, 2, 3, 4, 5, 6 }, 2, 3), L(new long[] { 10, 20, 30 }, 3));
        }

        [Fact]
        public void Resizes_MatchOnnxRuntime()
        {
            OnnxTensor x = F(1, 2, 3, 4);
            string Scales(G g, params float[] values) => g.FloatTensor("scales", values, values.Length);
            string Sizes(G g, params long[] values) => g.Int64Tensor("sizes", values, values.Length);
            string Empty(G g) => g.FloatTensor("roi", Array.Empty<float>(), 0);

            Check("nearest asymmetric floor", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 2, 3) },
                                                                       A(S("mode", "nearest"), S("coordinate_transformation_mode", "asymmetric"), S("nearest_mode", "floor"))), x);
            Check("nearest half pixel", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 1.5f, 2.5f) }, S("mode", "nearest")), x);
            Check("nearest round prefer ceil", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 0.5f, 3) },
                                                                         A(S("mode", "nearest"), S("nearest_mode", "round_prefer_ceil"))), x);
            Check("linear half pixel sizes", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Empty(g), Sizes(g, 1, 2, 7, 5) }, S("mode", "linear")), x);
            Check("linear align corners", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 2, 2) },
                                                                    A(S("mode", "linear"), S("coordinate_transformation_mode", "align_corners"))), x);
            Check("linear pytorch half pixel", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 3, 0.5f) },
                                                                         A(S("mode", "linear"), S("coordinate_transformation_mode", "pytorch_half_pixel"))), x);
            Check("linear downscale", 13, (g, n) => g.Node("Resize", new[] { n[0], Empty(g), Scales(g, 1, 1, 0.6f, 0.5f) }, S("mode", "linear")), x);
            Check("Upsample opset 9", 9, (g, n) => g.Node("Upsample", new[] { n[0], Scales(g, 1, 1, 2, 2) }), x);
            Check("Resize opset 10", 10, (g, n) => g.Node("Resize", new[] { n[0], Scales(g, 1, 1, 2, 1.5f) }, S("mode", "linear")), x);
        }

        [Fact]
        public void Quantization_MatchesOnnxRuntime()
        {
            OnnxTensor x = F(2, 3, 4);
            Check("QuantizeLinear uint8", 13, INT64, (g, n) => g.Node("Cast", new[] { g.Node("QuantizeLinear", new[] { n[0], g.FloatTensor("s", new[] { 0.02f }) }) }, I("to", 7)), x);
            Check("QuantizeLinear int8 per axis", 13, (g, n) => g.Node("DequantizeLinear", new[]
            {
                g.Node("QuantizeLinear", new[] { n[0], g.FloatTensor("s", new[] { 0.01f, 0.02f, 0.05f }, 3), g.RawTensor("z", 3, new byte[] { 0, 5, 251 }, 3) }, I("axis", 1)),
                g.FloatTensor("s2", new[] { 0.01f, 0.02f, 0.05f }, 3), g.RawTensor("z2", 3, new byte[] { 0, 5, 251 }, 3)
            }, I("axis", 1)), x);
            Check("DequantizeLinear uint8", 13, (g, n) => g.Node("Mul", new[]
            {
                n[0], g.Node("DequantizeLinear", new[] { g.RawTensor("q", 2, new byte[] { 0, 7, 128, 255 }, 4), g.FloatTensor("s", new[] { 0.1f }), g.RawTensor("z", 2, new byte[] { 128 }) })
            }), F(3, 4));
        }

        [Fact]
        public void Model_DescribesItselfAndRunsAsACompactNetwork()
        {
            var graph = new G();
            string hidden = graph.Node("Relu", new[] { graph.Node("Gemm", new[] { "features", graph.FloatTensor("w", Random(1, -1, 1, 3, 4).Data, 3, 4), graph.FloatTensor("b", new[] { 0.1f, 0.2f, 0.3f, 0.4f }, 4) }) });
            string output = graph.Node("Softmax", new[] { hidden });
            byte[] bytes = graph.ToModel(new[] { ("features", FLOAT, new long[] { -1, 3 }) }, new[] { (output, FLOAT) }, 13);

            string path = Path.Combine(Path.GetTempPath(), $"import-{Guid.NewGuid():N}.onnx");
            File.WriteAllBytes(path, bytes);
            try
            {
                OnnxModel model = OnnxImporter.Load(path);
                Assert.Equal("features", model.Inputs.Single().Name);
                Assert.Equal(new[] { -1, 3 }, model.Inputs.Single().Dimensions);
                Assert.Equal(new[] { "Gemm", "Relu", "Softmax" }, model.Operators);
                Assert.Equal(13, model.OpsetVersion);

                ICompactNetwork network = model;
                Assert.Equal(3, network.InputCount);
                Assert.Equal(4, network.OutputCount);
                Assert.Equal(16, network.ParameterCount);
                Quad[] single = network.Propagate(0.5f, -1, 2);
                Assert.Equal(1f, single.Sum(x => (float)x), 5);
                float[][] batch = network.PropagateBatch(new[] { new[] { 0.5f, -1, 2 }, new[] { 0f, 0, 0 } });
                Assert.Equal(single.Select(x => (float)x), batch[0]);

                Assert.Throws<ArgumentException>(() => model.Run(new OnnxTensor(new float[4], 1, 4)));
                Assert.Throws<ArgumentException>(() => model.Run(new Dictionary<string, OnnxTensor>()));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void Load_RejectsWhatItCannotRun()
        {
            var graph = new G();
            string output = graph.Node("NonMaxSuppression", new[] { "x" });
            byte[] model = graph.ToModel(new[] { ("x", FLOAT, new long[] { 1, 2, 3 }) }, new[] { (output, FLOAT) }, 13);
            NotSupportedException exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.Load(model));
            Assert.Contains("NonMaxSuppression", exception.Message, StringComparison.Ordinal);

            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(new byte[] { 0x0A, 0xFF }));
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(Array.Empty<byte>()));
            Assert.Contains("Conv", OnnxImporter.SupportedOperators);
        }
    }
}
