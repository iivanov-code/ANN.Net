using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Onnx;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xunit;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Runs a model in ONNX Runtime and in <see cref="OnnxImporter"/> and asserts that every output agrees
    /// </summary>
    internal static class OnnxRuntimeReference
    {
        public const int FLOAT = 1, INT32 = 6, INT64 = 7, BOOL = 9;

        public static OnnxTensor Random(int seed, double low, double high, params int[] shape)
        {
            var random = new Random(seed);
            return new OnnxTensor(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)(low + (random.NextDouble() * (high - low)))).ToArray(), shape);
        }

        public static OnnxTensor Bool(bool value)
        {
            OnnxTensor tensor = OnnxTensor.Booleans();
            tensor.Int64Data[0] = value ? 1 : 0;
            return tensor;
        }

        public static OnnxTensor Int64(long value) => new OnnxTensor(new[] { value });

        public static int TypeOf(OnnxTensor tensor) => tensor.IsFloat ? FLOAT : tensor.IsBool ? BOOL : tensor.IntegerType;

        /// <summary>
        /// A model of one graph whose inputs are x0, x1, ... with the types and shapes of <paramref name="inputs"/>
        /// </summary>
        public static byte[] Model(long opset, Func<G, string[], string[]> build, IReadOnlyList<OnnxTensor> inputs, out string[] inputNames, out string[] outputNames)
        {
            var graph = new G();
            string[] names = inputs.Select((_, i) => $"x{i}").ToArray();
            string[] outputs = build(graph, names);
            inputNames = names;
            outputNames = outputs;
            return graph.ToModel(inputs.Select((t, i) => (names[i], TypeOf(t), t.Shape.Select(d => (long)d).ToArray())), outputs.Select(x => (x, FLOAT)), opset);
        }

        /// <summary>
        /// Builds the model, runs it in both and compares all its outputs
        /// </summary>
        public static void Check(string label, long opset, Func<G, string[], string[]> build, params OnnxTensor[] inputs)
        {
            byte[] model = Model(opset, build, inputs, out string[] names, out string[] outputs);
            Compare(label, model, model, names, inputs, outputs);
        }

        public static void Check(string label, long opset, Func<G, string[], string> build, params OnnxTensor[] inputs) =>
            Check(label, opset, (g, n) => new[] { build(g, n) }, inputs);

        /// <summary>
        /// Runs <paramref name="reference"/> in ONNX Runtime and <paramref name="subject"/> in the importer on the same
        /// inputs and asserts that the named outputs agree to 1e-5 of the largest value
        /// </summary>
        public static void Compare(string label, byte[] reference, byte[] subject, IReadOnlyList<string> names, IReadOnlyList<OnnxTensor> inputs, IReadOnlyList<string> outputs)
        {
            using var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL };
            using var session = new InferenceSession(reference, options);
            var expected = RunSession(session, names, inputs, outputs);
            OnnxModel model = OnnxImporter.Load(subject);
            AssertSame(label, expected, model.Run(names.Select((n, i) => (n, inputs[i])).ToDictionary(x => x.n, x => x.Item2)), outputs);
        }

        public static List<(long[] Shape, double[] Values)> RunSession(InferenceSession session, IReadOnlyList<string> names, IReadOnlyList<OnnxTensor> inputs, IReadOnlyList<string> outputs)
        {
            var values = inputs.Select(ToOrt).ToList();
            try
            {
                using var runOptions = new RunOptions();
                using var results = session.Run(runOptions, names.ToArray(), values, outputs.ToArray());
                return results.Select(result =>
                {
                    OrtTensorTypeAndShapeInfo info = result.GetTensorTypeAndShape();
                    double[] data = info.ElementDataType switch
                    {
                        TensorElementType.Float => result.GetTensorDataAsSpan<float>().ToArray().Select(x => (double)x).ToArray(),
                        TensorElementType.Bool => result.GetTensorDataAsSpan<bool>().ToArray().Select(x => x ? 1.0 : 0).ToArray(),
                        TensorElementType.Int32 => result.GetTensorDataAsSpan<int>().ToArray().Select(x => (double)x).ToArray(),
                        _ => result.GetTensorDataAsSpan<long>().ToArray().Select(x => (double)x).ToArray()
                    };
                    return (info.Shape, data);
                }).ToList();
            }
            finally
            {
                foreach (OrtValue value in values) value.Dispose();
            }
        }

        public static void AssertSame(string label, List<(long[] Shape, double[] Values)> expected, IReadOnlyDictionary<string, OnnxTensor> actual, IReadOnlyList<string> outputs)
        {
            for (int k = 0; k < outputs.Count; k++)
            {
                OnnxTensor tensor = actual[outputs[k]];
                var (shape, values) = expected[k];
                Assert.True(shape.SequenceEqual(tensor.Shape.Select(d => (long)d)),
                            $"{label}, output {k}: ONNX Runtime gave the shape [{string.Join(", ", shape)}], the importer [{string.Join(", ", tensor.Shape)}]");
                double scale = Math.Max(1, values.Where(double.IsFinite).Select(Math.Abs).DefaultIfEmpty(0).Max());
                for (int i = 0; i < values.Length; i++)
                {
                    double value = tensor[i];
                    bool same = double.IsNaN(values[i]) ? double.IsNaN(value) : Math.Abs(values[i] - value) <= 1e-5 * scale || values[i] == value;
                    Assert.True(same, $"{label}, output {k}: value {i} is {values[i]} in ONNX Runtime and {value} in the importer");
                }
            }
        }

        private static OrtValue ToOrt(OnnxTensor tensor)
        {
            long[] shape = tensor.Shape.Select(d => (long)d).ToArray();
            if (tensor.IsFloat) return OrtValue.CreateTensorValueFromMemory(tensor.Data, shape);
            if (tensor.IsBool) return OrtValue.CreateTensorValueFromMemory(tensor.Int64Data.Select(x => x != 0).ToArray(), shape);
            if (tensor.IntegerType == INT32) return OrtValue.CreateTensorValueFromMemory(tensor.Int64Data.Select(x => (int)x).ToArray(), shape);
            return OrtValue.CreateTensorValueFromMemory(tensor.Int64Data, shape);
        }
    }
}
