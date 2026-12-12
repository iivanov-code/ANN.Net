using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using ANN.Net.Onnx;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeReference;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The importer's LSTM, GRU and RNN compute what ONNX Runtime computes, for every direction, layout, activation,
    /// optional input and output
    /// </summary>
    public class OnnxRecurrentImportTests
    {
        private const int Steps = 5, Batch = 3, InputSize = 4, Hidden = 3;

        private sealed class Options
        {
            public string Direction { get; init; } = "forward";

            public int Layout { get; init; }

            public bool Bias { get; init; }

            public int[] Lengths { get; init; }

            public bool InitialH { get; init; }

            public bool InitialC { get; init; }

            public bool Peepholes { get; init; }

            public float? Clip { get; init; }

            public string[] Activations { get; init; }

            public float[] Alphas { get; init; }

            public float[] Betas { get; init; }

            public bool LinearBeforeReset { get; init; }

            public bool InputForget { get; init; }

            public bool HiddenSize { get; init; } = true;

            public bool[] Outputs { get; init; } = { true, true, true };
        }

        private static Options Scenario(string op, string scenario)
        {
            string[] activations = op switch
            {
                "LSTM" => new[] { "HardSigmoid", "LeakyRelu", "ScaledTanh", "Sigmoid", "Elu", "Affine" },
                "GRU" => new[] { "HardSigmoid", "Softsign", "Sigmoid", "ThresholdedRelu" },
                _ => new[] { "ScaledTanh", "Affine" }
            };
            float[] alphas = op switch
            {
                "LSTM" => new[] { 0.3f, 0.05f, 1.5f, 0.8f, 0.7f },
                "GRU" => new[] { 0.25f, 0.1f },
                _ => new[] { 1.2f, 0.5f }
            };
            float[] betas = op switch
            {
                "LSTM" => new[] { 0.4f, 0.9f, 0.1f },
                "GRU" => new[] { 0.45f },
                _ => new[] { 0.8f, 0.2f }
            };

            return scenario switch
            {
                "minimal" => new Options { HiddenSize = false },
                "reverse" => new Options { Direction = "reverse", Bias = true },
                "bidirectional" => new Options { Direction = "bidirectional", Bias = true, InitialH = true, InitialC = true },
                "layout 1" => new Options { Direction = "bidirectional", Layout = 1, Bias = true, InitialH = true, InitialC = true, Lengths = new[] { 4, 2, 5 } },
                "layout 1 forward" => new Options { Layout = 1, Bias = true, InitialH = true, Lengths = new[] { 5, 3, 1 } },
                "sequence lengths" => new Options { Bias = true, InitialH = true, InitialC = true, Lengths = new[] { 5, 2, 3 } },
                "reverse sequence lengths" => new Options { Direction = "reverse", Bias = true, Lengths = new[] { 3, 5, 1 } },
                "bidirectional sequence lengths" => new Options { Direction = "bidirectional", InitialH = true, Lengths = new[] { 4, 1, 5 } },
                "clip" => new Options { Direction = "bidirectional", Bias = true, InitialH = true, Clip = 0.4f },
                "activations" => new Options { Direction = "bidirectional", Bias = true, InitialH = true, Activations = activations, Alphas = alphas, Betas = betas },
                "forward activations" => new Options
                {
                    Bias = true,
                    Activations = activations.Take(activations.Length / 2).ToArray(),
                    Alphas = alphas,
                    Betas = betas
                },
                "default activation parameters" => new Options
                {
                    Direction = "reverse",
                    Bias = true,
                    Activations = op switch
                    {
                        "LSTM" => new[] { "HardSigmoid", "LeakyRelu", "Softplus" },
                        "GRU" => new[] { "HardSigmoid", "Elu" },
                        _ => new[] { "Softsign" }
                    }
                },
                "relu" => new Options { Bias = true, Activations = new[] { "Relu" } },
                "only Y" => new Options { Direction = "bidirectional", Bias = true, Outputs = new[] { true, false, false } },
                "only Y_h" => new Options { Direction = "reverse", Bias = true, Lengths = new[] { 2, 5, 4 }, Outputs = new[] { false, true, false } },
                "only Y_c" => new Options { Direction = "bidirectional", Bias = true, Lengths = new[] { 2, 5, 4 }, Outputs = new[] { false, false, true } },
                "linear before reset" => new Options { Direction = "bidirectional", Bias = true, InitialH = true, Lengths = new[] { 5, 3, 4 }, LinearBeforeReset = true },
                "linear before reset clip" => new Options { Direction = "reverse", Bias = true, Clip = 0.5f, LinearBeforeReset = true, Activations = activations.Take(2).ToArray(), Alphas = alphas, Betas = betas },
                "linear before reset layout 1" => new Options { Direction = "bidirectional", Layout = 1, Bias = true, InitialH = true, LinearBeforeReset = true },
                "peepholes" => new Options { Direction = "bidirectional", Bias = true, InitialH = true, InitialC = true, Peepholes = true, Lengths = new[] { 5, 3, 2 } },
                "peepholes clip" => new Options { Bias = true, InitialC = true, Peepholes = true, Clip = 0.6f },
                "input forget" => new Options { Direction = "bidirectional", Bias = true, InitialC = true, Peepholes = true, InputForget = true },
                "input forget layout 1" => new Options { Direction = "reverse", Layout = 1, Bias = true, InitialH = true, InitialC = true, InputForget = true, Lengths = new[] { 1, 4, 5 } },
                _ => throw new ArgumentException(scenario, nameof(scenario))
            };
        }

        public static IEnumerable<object[]> Cases()
        {
            string[] common =
            {
                "minimal", "reverse", "bidirectional", "layout 1", "layout 1 forward", "sequence lengths", "reverse sequence lengths",
                "bidirectional sequence lengths", "clip", "activations", "forward activations", "default activation parameters", "only Y", "only Y_h"
            };
            foreach (string op in new[] { "LSTM", "GRU", "RNN" })
            {
                foreach (string scenario in common) yield return new object[] { op, scenario };
            }

            yield return new object[] { "RNN", "relu" };
            foreach (string scenario in new[] { "linear before reset", "linear before reset clip", "linear before reset layout 1" }) yield return new object[] { "GRU", scenario };
            foreach (string scenario in new[] { "only Y_c", "peepholes", "peepholes clip", "input forget", "input forget layout 1" }) yield return new object[] { "LSTM", scenario };
        }

        [Theory]
        [MemberData(nameof(Cases))]
        public void Recurrent_MatchesOnnxRuntime(string op, string scenario)
        {
            Options options = Scenario(op, scenario);
            int directions = options.Direction == "bidirectional" ? 2 : 1;
            bool lstm = op == "LSTM";
            int gates = op switch { "LSTM" => 4, "GRU" => 3, _ => 1 };
            bool batchFirst = options.Layout == 1;

            var inputs = new List<OnnxTensor> { Random(1, -1, 1, batchFirst ? new[] { Batch, Steps, InputSize } : new[] { Steps, Batch, InputSize }) };
            int[] stateShape = batchFirst ? new[] { Batch, directions, Hidden } : new[] { directions, Batch, Hidden };
            if (options.InitialH) inputs.Add(Random(2, -1, 1, stateShape));
            if (options.InitialC && lstm) inputs.Add(Random(3, -1, 1, stateShape));

            string[] outputs = new[] { "Y", "Y_h", "Y_c" }.Take(lstm ? 3 : 2).Where((_, i) => options.Outputs[i]).ToArray();
            byte[] subject = Build(op, options, directions, gates, inputs, reference: false);
            byte[] reference = batchFirst || !options.HiddenSize ? Build(op, options, directions, gates, inputs, reference: true) : subject;
            Compare($"{op} {scenario}", reference, subject, inputs.Select((_, i) => $"x{i}").ToArray(), inputs, outputs);
        }

        /// <summary>
        /// The recurrent model; with <paramref name="reference"/> the same model for ONNX Runtime, whose CPU kernels need
        /// hidden_size and only run layout 0: the inputs and outputs of layout 1 are transposed around a node of layout 0
        /// </summary>
        private static byte[] Build(string op, Options options, int directions, int gates, List<OnnxTensor> inputs, bool reference)
        {
            bool lstm = op == "LSTM";
            bool transposed = reference && options.Layout == 1;
            var g = new G();
            string Transposed(string name, params long[] perm) => transposed ? g.Node("Transpose", new[] { name }, G.IntsAttribute("perm", perm)) : name;

            int next = 1;
            string x = Transposed("x0", 1, 0, 2);
            string w = g.FloatTensor("W", Random(10, -0.6, 0.6, directions, gates * Hidden, InputSize).Data, directions, gates * Hidden, InputSize);
            string r = g.FloatTensor("R", Random(11, -0.6, 0.6, directions, gates * Hidden, Hidden).Data, directions, gates * Hidden, Hidden);
            string b = options.Bias ? g.FloatTensor("B", Random(12, -0.4, 0.4, directions, 2 * gates * Hidden).Data, directions, 2 * gates * Hidden) : string.Empty;
            string lengths = options.Lengths == null
                ? string.Empty
                : g.RawTensor("lengths", INT32, MemoryMarshal.AsBytes(options.Lengths.AsSpan()).ToArray(), options.Lengths.Length);
            string h = options.InitialH ? Transposed($"x{next++}", 1, 0, 2) : string.Empty;
            string c = options.InitialC && lstm ? Transposed($"x{next}", 1, 0, 2) : string.Empty;
            string p = options.Peepholes ? g.FloatTensor("P", Random(13, -0.5, 0.5, directions, 3 * Hidden).Data, directions, 3 * Hidden) : string.Empty;

            var nodeInputs = new List<string> { x, w, r, b, lengths, h };
            if (lstm) nodeInputs.AddRange(new[] { c, p });
            while (nodeInputs[^1].Length == 0) nodeInputs.RemoveAt(nodeInputs.Count - 1);

            var attributes = new List<Action<ProtoWriter>> { G.StringAttribute("direction", options.Direction) };
            if (options.HiddenSize || reference) attributes.Add(G.IntAttribute("hidden_size", Hidden));
            if (options.Layout != 0 && !transposed) attributes.Add(G.IntAttribute("layout", options.Layout));
            if (options.Clip.HasValue) attributes.Add(G.FloatAttribute("clip", options.Clip.Value));
            if (options.Activations != null) attributes.Add(G.StringsAttribute("activations", options.Activations));
            if (options.Alphas != null) attributes.Add(G.FloatsAttribute("activation_alpha", options.Alphas));
            if (options.Betas != null) attributes.Add(G.FloatsAttribute("activation_beta", options.Betas));
            if (options.LinearBeforeReset) attributes.Add(G.IntAttribute("linear_before_reset", 1));
            if (options.InputForget) attributes.Add(G.IntAttribute("input_forget", 1));

            string[] names = new[] { "Y", "Y_h", "Y_c" }.Take(lstm ? 3 : 2).ToArray();
            string[] nodeOutputs = names.Select((n, i) => !options.Outputs[i] ? string.Empty : transposed ? n + "_layout_0" : n).ToArray();
            int used = Array.FindLastIndex(nodeOutputs, o => o.Length > 0) + 1;
            g.Node(op, nodeInputs.ToArray(), nodeOutputs.Take(used).ToArray(), G.Attributes(attributes.ToArray()));
            if (transposed)
            {
                for (int i = 0; i < names.Length; i++)
                {
                    if (options.Outputs[i]) g.Node("Transpose", new[] { nodeOutputs[i] }, G.IntsAttribute("perm", i == 0 ? new long[] { 2, 0, 1, 3 } : new long[] { 1, 0, 2 }), names[i]);
                }
            }

            return g.ToModel(inputs.Select((t, i) => ($"x{i}", FLOAT, t.Shape.Select(d => (long)d).ToArray())),
                             names.Where((_, i) => options.Outputs[i]).Select(n => (n, FLOAT)), 14);
        }

        [Fact]
        public void Recurrent_RejectsUnknownActivationsAndDirections()
        {
            OnnxTensor x = Random(1, -1, 1, Steps, Batch, InputSize);
            byte[] Model(Action<ProtoWriter> attributes)
            {
                var g = new G();
                string w = g.FloatTensor("W", new float[Hidden * InputSize], 1, Hidden, InputSize);
                string r = g.FloatTensor("R", new float[Hidden * Hidden], 1, Hidden, Hidden);
                g.Node("RNN", new[] { "x", w, r }, new[] { "y" }, attributes);
                return g.ToModel(new[] { ("x", FLOAT, new long[] { Steps, Batch, InputSize }) }, new[] { ("y", FLOAT) }, 14);
            }

            var inputs = new Dictionary<string, OnnxTensor> { ["x"] = x };
            Assert.Throws<NotSupportedException>(() => OnnxImporter.Load(Model(G.StringsAttribute("activations", "Swish"))).Run(inputs));
            Assert.Throws<InvalidOperationException>(() => OnnxImporter.Load(Model(G.StringAttribute("direction", "sideways"))).Run(inputs));
        }
    }
}
