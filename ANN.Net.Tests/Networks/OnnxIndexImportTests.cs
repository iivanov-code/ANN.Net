using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Onnx;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeReference;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The importer's CumSum, TopK, GatherElements and ScatterElements compute what ONNX Runtime computes
    /// </summary>
    public class OnnxIndexImportTests
    {
        private static void CheckTyped(string label, long opset, Func<G, string[]> build, (string Name, OnnxTensor Value) input, params int[] outputTypes)
        {
            var graph = new G();
            string[] outputs = build(graph);
            byte[] model = graph.ToModel(new[] { (input.Name, TypeOf(input.Value), input.Value.Shape.Select(d => (long)d).ToArray()) },
                                         outputs.Select((x, i) => (x, outputTypes[i])), opset);
            Compare(label, model, model, new[] { input.Name }, new[] { input.Value }, outputs);
        }

        /// <summary>
        /// Values from a few levels so that ties are common
        /// </summary>
        private static OnnxTensor Levels(int seed, params int[] shape)
        {
            var random = new Random(seed);
            return new OnnxTensor(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)random.Next(-2, 3)).ToArray(), shape);
        }

        public static IEnumerable<object[]> Sums() =>
            from axis in new long[] { 0, 1, 2, -1, -3 }
            from exclusive in new[] { 0, 1 }
            from reverse in new[] { 0, 1 }
            select new object[] { axis, exclusive, reverse };

        [Theory]
        [MemberData(nameof(Sums))]
        public void CumSum_MatchesOnnxRuntime(long axis, int exclusive, int reverse)
        {
            OnnxTensor x = Random((int)axis + 7, -2, 2, 2, 3, 4);
            CheckTyped($"axis {axis}, exclusive {exclusive}, reverse {reverse}", 14,
                       g => new[] { g.Node("CumSum", new[] { "x", g.Int64Tensor("axis", new[] { axis }) }, G.Attributes(G.IntAttribute("exclusive", exclusive), G.IntAttribute("reverse", reverse))) },
                       ("x", x), FLOAT);
        }

        [Fact]
        public void CumSum_OfIntegers_MatchesOnnxRuntime()
        {
            var x = new OnnxTensor(new long[] { 3, -1, 4, 1, -5, 9, 2, 6 }, 2, 4);
            CheckTyped("int64", 14, g => new[] { g.Node("CumSum", new[] { "x", g.Int64Tensor("axis", new long[] { 1 }) }, G.IntAttribute("reverse", 1)) }, ("x", x), INT64);
        }

        public static IEnumerable<object[]> Tops() =>
            from axis in new long[] { -1, 0, 1 }
            from largest in new[] { 1, 0 }
            from k in new long[] { 0, 1, 3 }
            select new object[] { axis, largest, k };

        [Theory]
        [MemberData(nameof(Tops))]
        public void TopK_WithTies_MatchesOnnxRuntime(long axis, int largest, long k)
        {
            OnnxTensor x = Levels((int)(axis + 3 + (k * 5)), 4, 5);
            CheckTyped($"axis {axis}, largest {largest}, k {k}", 11,
                       g => g.Node("TopK", new[] { "x", g.Int64Tensor("k", new[] { k }, 1) }, 2, G.Attributes(G.IntAttribute("axis", axis), G.IntAttribute("largest", largest))),
                       ("x", x), FLOAT, INT64);
        }

        [Fact]
        public void TopK_OfTheWholeAxis_SortsIt()
        {
            OnnxTensor x = Levels(5, 2, 3, 6);
            CheckTyped("k 6", 11, g => g.Node("TopK", new[] { "x", g.Int64Tensor("k", new long[] { 6 }, 1) }, 2, G.IntAttribute("axis", 2)), ("x", x), FLOAT, INT64);

            var model = new G();
            string[] outputs = model.Node("TopK", new[] { "x", model.Int64Tensor("k", new long[] { 7 }, 1) }, 2);
            byte[] bytes = model.ToModel(new[] { ("x", FLOAT, new long[] { 2, 6 }) }, outputs.Select(o => (o, FLOAT)), 11);
            Assert.Throws<InvalidOperationException>(() => OnnxImporter.Load(bytes).Run(new Dictionary<string, OnnxTensor> { ["x"] = Levels(1, 2, 6) }));
        }

        [Theory]
        [InlineData(0L)]
        [InlineData(1L)]
        [InlineData(-1L)]
        public void GatherElements_MatchesOnnxRuntime(long axis)
        {
            OnnxTensor data = Random(3, -1, 1, 3, 4);
            long[] indices = axis == 0 ? new long[] { 2, 0, -1, 1, -3, 1, 0, 2 } : new long[] { 3, 0, -1, 1, -4, 2, 2, 0 };
            CheckTyped($"axis {axis}", 13, g => new[] { g.Node("GatherElements", new[] { "x", g.Int64Tensor("i", indices, 2, 4) }, G.IntAttribute("axis", axis)) },
                       ("x", data), FLOAT);
        }

        public static IEnumerable<object[]> Scatters() => new[]
        {
            new object[] { "none", 0L, new long[] { 2, 0, 1, 0, 1, 2 } },
            new object[] { "none", 1L, new long[] { 3, 0, -1, -4, 1, 2 } },
            new object[] { "add", 0L, new long[] { 1, 1, 1, 1, 1, -2 } },
            new object[] { "mul", 1L, new long[] { 0, 0, 0, 2, 2, 2 } },
            new object[] { "max", 0L, new long[] { 0, 0, 2, 0, 0, 2 } },
            new object[] { "min", -1L, new long[] { 3, 3, 3, 1, 1, 1 } },
        };

        [Theory]
        [MemberData(nameof(Scatters))]
        public void ScatterElements_MatchesOnnxRuntime(string reduction, long axis, long[] indices)
        {
            OnnxTensor data = Random(9, -2, 2, 3, 4);
            CheckTyped($"{reduction} on axis {axis}", 18,
                       g => new[]
                       {
                           g.Node("ScatterElements", new[] { "x", g.Int64Tensor("i", indices, 2, 3), g.FloatTensor("u", Random(10, -3, 3, 2, 3).Data, 2, 3) },
                                  G.Attributes(G.IntAttribute("axis", axis), G.StringAttribute("reduction", reduction)))
                       },
                       ("x", data), FLOAT);
        }

        [Fact]
        public void IndicesOutsideTheAxis_AreRejected()
        {
            var graph = new G();
            string output = graph.Node("GatherElements", new[] { "x", graph.Int64Tensor("i", new long[] { 0, 4 }, 1, 2) }, G.IntAttribute("axis", 1));
            byte[] model = graph.ToModel(new[] { ("x", FLOAT, new long[] { 1, 4 }) }, new[] { (output, FLOAT) }, 13);

            Assert.Throws<InvalidOperationException>(() => OnnxImporter.Load(model).Run(new Dictionary<string, OnnxTensor> { ["x"] = Random(1, 0, 1, 1, 4) }));
        }
    }
}
