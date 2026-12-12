using System;
using System.IO;
using ANN.Net.Onnx;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeReference;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The importer's If, Loop and Scan compute what ONNX Runtime computes, with subgraphs that read the values of the
    /// graphs around them
    /// </summary>
    public class OnnxControlFlowImportTests
    {
        private const long Opset = 16;

        private static Action<ProtoWriter> A(params Action<ProtoWriter>[] attributes) => G.Attributes(attributes);

        private static Action<ProtoWriter> Graph(string name, G body, (string Name, int DataType, long[] Dims)[] inputs, params (string Name, int DataType)[] outputs) =>
            G.GraphAttribute(name, body.ToGraph(name, inputs, outputs));

        /// <summary>
        /// If whose then branch adds a value of the main graph and an initializer of its own, and whose else branch
        /// multiplies by an initializer of the main graph
        /// </summary>
        private static string Conditional(G g, string x, string condition)
        {
            string scale = g.FloatTensor("scale", new[] { 1.5f, -2, 0.5f }, 3);

            var then = new G("then");
            string thenOutput = then.Node("Add", new[] { then.Node("Mul", new[] { x, x }), then.FloatTensor("offset", new[] { 0.25f }) });
            var otherwise = new G("else");
            string elseOutput = otherwise.Node("Mul", new[] { x, scale });

            return g.Node("If", new[] { condition }, A(Graph("then_branch", then, Array.Empty<(string, int, long[])>(), (thenOutput, FLOAT)),
                                                      Graph("else_branch", otherwise, Array.Empty<(string, int, long[])>(), (elseOutput, FLOAT))));
        }

        [Fact]
        public void If_RunsEitherBranch()
        {
            OnnxTensor x = Random(1, -1, 1, 2, 3);
            Check("If true", Opset, (g, n) => Conditional(g, n[0], n[1]), x, Bool(true));
            Check("If false", Opset, (g, n) => Conditional(g, n[0], n[1]), x, Bool(false));
            Check("If on a computed condition", Opset, (g, n) => Conditional(g, n[0], g.Node("Greater", new[] { g.Node("ReduceSum", new[] { n[0] }, G.IntAttribute("keepdims", 0)), g.FloatTensor("zero", new[] { 0f }) })), x);
            Check("If on a computed condition, other way", Opset, (g, n) => Conditional(g, n[0], g.Node("Less", new[] { g.Node("ReduceSum", new[] { n[0] }, G.IntAttribute("keepdims", 0)), g.FloatTensor("zero", new[] { 0f }) })), x);
            Check("If of constants", Opset, (g, n) => g.Node("Add", new[] { n[0], Conditional(g, g.FloatTensor("c", new[] { 1f, 2, 3 }, 3), g.RawTensor("t", BOOL, new byte[] { 1 })) }), x);
        }

        [Fact]
        public void If_MayReturnAnOuterValue()
        {
            // ONNX Runtime wants an Identity in between, but such models load in the importer
            var graph = new G();
            var then = new G("then");
            var otherwise = new G("else");
            string elseOutput = otherwise.Node("Neg", new[] { "x" });
            string output = graph.Node("If", new[] { "c" }, A(Graph("then_branch", then, Array.Empty<(string, int, long[])>(), ("x", FLOAT)),
                                                              Graph("else_branch", otherwise, Array.Empty<(string, int, long[])>(), (elseOutput, FLOAT))));
            byte[] model = graph.ToModel(new[] { ("x", FLOAT, new long[] { 2 }), ("c", BOOL, Array.Empty<long>()) }, new[] { (output, FLOAT) }, Opset);
            OnnxModel imported = OnnxImporter.Load(model);
            var x = new OnnxTensor(new[] { 1.5f, -2 }, 2);
            Assert.Equal(new[] { 1.5f, -2 }, imported.Run(new System.Collections.Generic.Dictionary<string, OnnxTensor> { ["x"] = x, ["c"] = Bool(true) })[output].Data);
            Assert.Equal(new[] { -1.5f, 2 }, imported.Run(new System.Collections.Generic.Dictionary<string, OnnxTensor> { ["x"] = x, ["c"] = Bool(false) })[output].Data);
        }

        /// <summary>
        /// Loop whose body adds x · iteration to the loop-carried value, continues while the sum of the carried value stays
        /// below <paramref name="limit"/> (or passes its condition on) and scans the carried value times two
        /// </summary>
        private static string[] Accumulate(G g, string x, string tripCount, string condition, float? limit, bool scan, bool negateCondition = false)
        {
            var body = new G("body");
            string iteration = "body_iteration", conditionIn = "body_condition", carried = "body_carried";
            string step = body.Node("Mul", new[] { x, body.Node("Cast", new[] { iteration }, G.IntAttribute("to", FLOAT)) });
            string next = body.Node("Add", new[] { carried, body.Node("Add", new[] { step, body.FloatTensor("one", new[] { 0.5f }) }) });
            string conditionOut = limit.HasValue
                ? body.Node("Less", new[] { body.Node("ReduceSum", new[] { next }, G.IntAttribute("keepdims", 0)), g.FloatTensor("limit", new[] { limit.Value }) })
                : negateCondition ? body.Node("Not", new[] { conditionIn }) : body.Node("Identity", new[] { conditionIn });

            var outputs = new System.Collections.Generic.List<(string, int)> { (conditionOut, BOOL), (next, FLOAT) };
            if (scan) outputs.Add((body.Node("Mul", new[] { next, body.FloatTensor("two", new[] { 2f }) }), FLOAT));
            Action<ProtoWriter> attribute = Graph("body", body, new[] { (iteration, INT64, Array.Empty<long>()), (conditionIn, BOOL, Array.Empty<long>()), (carried, FLOAT, (long[])null) },
                                                  outputs.ToArray());
            return g.Node("Loop", new[] { tripCount, condition, x }, scan ? 2 : 1, attribute);
        }

        [Fact]
        public void Loop_RunsItsBody()
        {
            OnnxTensor x = Random(2, 0.1, 1, 2, 3);
            Check("Loop with a trip count", Opset, (g, n) => Accumulate(g, n[0], n[1], string.Empty, null, scan: true), x, Int64(4));
            Check("Loop with a trip count of 0", Opset, (g, n) => Accumulate(g, n[0], n[1], string.Empty, null, scan: false), x, Int64(0));
            Check("Loop with a condition", Opset, (g, n) => Accumulate(g, n[0], string.Empty, n[1], 25, scan: true), x, Bool(true));
            Check("Loop with a false condition", Opset, (g, n) => Accumulate(g, n[0], string.Empty, n[1], 25, scan: false), x, Bool(false));
            Check("Loop with both, stopped by the condition", Opset, (g, n) => Accumulate(g, n[0], n[1], n[2], 12, scan: true), x, Int64(100), Bool(true));
            Check("Loop with both, stopped by the trip count", Opset, (g, n) => Accumulate(g, n[0], n[1], n[2], 1000, scan: true), x, Int64(3), Bool(true));
            Check("Loop with a constant trip count", Opset, (g, n) => Accumulate(g, n[0], g.Int64Tensor("m", new long[] { 5 }), string.Empty, null, scan: true), x);
            Check("Loop of constants", Opset, (g, n) => g.Node("Add", new[] { n[0], Accumulate(g, g.FloatTensor("c", new[] { 1f, 2, 3 }, 3), g.Int64Tensor("m", new long[] { 3 }), string.Empty, null, scan: true)[0] }), x);
        }

        [Fact]
        public void Loop_StopsOnTheConditionOfItsBodyWithoutAConditionInput()
        {
            // the body's condition output turns false after the first iteration; ONNX Runtime and the ONNX reference
            // implementation stop there although the trip count is 3
            OnnxTensor x = Random(2, 0.1, 1, 2, 3);
            Check("Loop stopped by the condition of its body", Opset, (g, n) => Accumulate(g, n[0], n[1], string.Empty, null, scan: true, negateCondition: true), x, Int64(3));
        }

        [Fact]
        public void Loop_NestsIfAndReadsValuesTwoGraphsOut()
        {
            OnnxTensor x = Random(3, -1, 1, 2, 3);
            Check("If in Loop", Opset, (g, n) =>
            {
                var body = new G("body");
                string even = body.Node("Equal", new[] { body.Node("Mod", new[] { "body_iteration", body.Int64Tensor("two", new long[] { 2 }) }), body.Int64Tensor("zero", new long[] { 0 }) });
                string chosen = Conditional(body, n[0], even);
                string next = body.Node("Add", new[] { "body_carried", chosen });
                string condition = body.Node("Identity", new[] { "body_condition" });
                return g.Node("Loop", new[] { n[1], string.Empty, n[0] }, 2,
                              Graph("body", body, new[] { ("body_iteration", INT64, Array.Empty<long>()), ("body_condition", BOOL, Array.Empty<long>()), ("body_carried", FLOAT, (long[])null) },
                                    (condition, BOOL), (next, FLOAT), (chosen, FLOAT)));
            }, x, Int64(5));
        }

        /// <summary>
        /// Scan of a state and two scan inputs: the state adds a ⊙ b, the scan outputs are the state and a - w ⊙ b with
        /// w from the main graph
        /// </summary>
        private static string[] Scanned(G g, string state, string a, string b, Action<ProtoWriter> attributes)
        {
            string w = g.FloatTensor("w", new[] { 0.5f, -1, 2 }, 3);
            var body = new G("body");
            string next = body.Node("Add", new[] { "body_state", body.Node("Mul", new[] { "body_a", "body_b" }) });
            string difference = body.Node("Sub", new[] { "body_a", body.Node("Mul", new[] { "body_b", w }) });
            string copy = body.Node("Identity", new[] { next });
            return g.Node("Scan", new[] { state, a, b }, 3, A(G.IntAttribute("num_scan_inputs", 2), attributes,
                Graph("body", body, new[] { ("body_state", FLOAT, (long[])null), ("body_a", FLOAT, (long[])null), ("body_b", FLOAT, (long[])null) },
                      (next, FLOAT), (copy, FLOAT), (difference, FLOAT))));
        }

        [Fact]
        public void Scan_FollowsItsAxesAndDirections()
        {
            OnnxTensor state = Random(4, -1, 1, 3), rows = Random(5, -1, 1, 4, 3), columns = Random(6, -1, 1, 3, 4), other = Random(7, -1, 1, 4, 3);
            Check("Scan", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], A()), state, rows, other);
            Check("Scan reversed inputs", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], G.IntsAttribute("scan_input_directions", 1, 0)), state, rows, other);
            Check("Scan along axis 1", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], A(G.IntsAttribute("scan_input_axes", 0, 1), G.IntsAttribute("scan_input_directions", 0, 1))),
                  state, rows, columns);
            Check("Scan of negative axes", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], A(G.IntsAttribute("scan_input_axes", 0, -1), G.IntsAttribute("scan_output_axes", -1, 0))),
                  state, rows, columns);
            Check("Scan outputs along axis 1, reversed", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], A(G.IntsAttribute("scan_output_axes", 1, 1), G.IntsAttribute("scan_output_directions", 1, 0))),
                  state, rows, other);
            Check("Scan everything reversed", Opset, (g, n) => Scanned(g, n[0], n[1], n[2], A(G.IntsAttribute("scan_input_axes", 1, 0), G.IntsAttribute("scan_input_directions", 1, 1),
                                                                                              G.IntsAttribute("scan_output_axes", 0, 1), G.IntsAttribute("scan_output_directions", 0, 1))),
                  state, columns, other);
        }

        [Fact]
        public void Scan_OfMatricesStacksAlongAnyAxis()
        {
            OnnxTensor state = Random(8, -1, 1, 2, 3), sequence = Random(9, -1, 1, 2, 5, 3);
            Check("Scan of matrices", Opset, (g, n) =>
            {
                var body = new G("body");
                string next = body.Node("Add", new[] { "body_state", body.Node("Tanh", new[] { "body_x" }) });
                string scanned = body.Node("Mul", new[] { next, "body_x" });
                return g.Node("Scan", new[] { n[0], n[1] }, 2, A(G.IntAttribute("num_scan_inputs", 1), G.IntsAttribute("scan_input_axes", 1), G.IntsAttribute("scan_input_directions", 1),
                    G.IntsAttribute("scan_output_axes", 2), G.IntsAttribute("scan_output_directions", 1),
                    Graph("body", body, new[] { ("body_state", FLOAT, (long[])null), ("body_x", FLOAT, (long[])null) }, (next, FLOAT), (scanned, FLOAT))));
            }, state, sequence);
        }

        [Fact]
        public void Subgraphs_WithUnsupportedOperatorsAreRejected()
        {
            var graph = new G();
            var then = new G("then");
            string thenOutput = then.Node("NonMaxSuppression", new[] { "x" });
            var otherwise = new G("else");
            string elseOutput = otherwise.Node("Identity", new[] { "x" });
            string output = graph.Node("If", new[] { "c" }, A(Graph("then_branch", then, Array.Empty<(string, int, long[])>(), (thenOutput, FLOAT)),
                                                              Graph("else_branch", otherwise, Array.Empty<(string, int, long[])>(), (elseOutput, FLOAT))));
            byte[] model = graph.ToModel(new[] { ("x", FLOAT, new long[] { 2 }), ("c", BOOL, Array.Empty<long>()) }, new[] { (output, FLOAT) }, Opset);
            NotSupportedException exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.Load(model));
            Assert.Contains("NonMaxSuppression", exception.Message, StringComparison.Ordinal);
            Assert.Contains("If", OnnxImporter.SupportedOperators);

            var old = new G();
            string[] scanned = Scanned(old, "s", "a", "b", A());
            byte[] opset8 = old.ToModel(new[] { ("s", FLOAT, new long[] { 3 }), ("a", FLOAT, new long[] { 4, 3 }), ("b", FLOAT, new long[] { 4, 3 }) }, new[] { (scanned[0], FLOAT) }, 8);
            Assert.Throws<NotSupportedException>(() => OnnxImporter.Load(opset8));
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(new byte[] { 0x3A, 0x02, 0x0A, 0x05 }));
        }
    }
}
