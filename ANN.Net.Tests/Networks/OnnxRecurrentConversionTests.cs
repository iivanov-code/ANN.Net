using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Onnx;
using ANN.Net.Serialization;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeRunner;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Imported recurrent networks, built here in the shapes PyTorch exports nn.LSTM, nn.GRU and nn.RNN followed by a
    /// Linear, become recurrent networks that compute what ONNX Runtime computes for the graph and train further
    /// </summary>
    public class OnnxRecurrentConversionTests
    {
        private const int FLOAT = 1;
        private const int Steps = 5;
        private const int Batch = 3;
        private const int Features = 4;
        private const int Hidden = 3;
        private const int Outputs = 2;

        private enum Initial
        {
            /// <summary>
            /// No initial states
            /// </summary>
            None,

            /// <summary>
            /// Zeros for the batch size of the input: Shape → Gather → Unsqueeze → Concat → ConstantOfShape
            /// </summary>
            Shaped,

            /// <summary>
            /// A constant tensor of zeros for a fixed batch size
            /// </summary>
            Constant,

            /// <summary>
            /// A constant tensor that is not all zeros
            /// </summary>
            NonZero
        }

        private static byte[] Model(G graph, string output, long[] inputShape, long opset = 13) =>
            graph.ToModel(new[] { ("input", FLOAT, inputShape) }, new[] { (output, FLOAT) }, opset);

        private static int Gates(string op) => op switch { "LSTM" => 4, "GRU" => 3, _ => 1 };

        private static int Directions(string direction) => direction == "bidirectional" ? 2 : 1;

        /// <summary>
        /// An LSTM, GRU or RNN node with random weights in the ONNX layout, as PyTorch exports it, with all its outputs
        /// </summary>
        private static string[] Recurrent(G g, string x, string op, int inputs, int seed, string direction = "forward", Initial initial = Initial.Shaped,
                                          bool bias = true, bool peepholes = false, params Action<ProtoWriter>[] attributes)
        {
            int gates = Gates(op), count = Directions(direction);
            var all = new List<string>
            {
                x,
                g.FloatTensor("W", Values(seed, count * gates * Hidden * inputs, 0.6f), count, gates * Hidden, inputs),
                g.FloatTensor("R", Values(seed + 1, count * gates * Hidden * Hidden, 0.6f), count, gates * Hidden, Hidden),
                bias ? g.FloatTensor("B", Values(seed + 2, count * 2 * gates * Hidden, 0.4f), count, 2 * gates * Hidden) : string.Empty,
                string.Empty
            };

            int states = op == "LSTM" ? 2 : 1;
            for (int s = 0; s < states && initial != Initial.None; s++)
            {
                all.Add(initial switch
                {
                    Initial.Shaped => ShapedZeros(g, x, count),
                    Initial.Constant => g.FloatTensor("h0", new float[count * Batch * Hidden], count, Batch, Hidden),
                    _ => g.FloatTensor("h0", Values(seed + 3 + s, count * Batch * Hidden, 0.5f), count, Batch, Hidden)
                });
            }

            if (peepholes)
            {
                while (all.Count < 7) all.Add(string.Empty);
                all.Add(g.FloatTensor("P", Values(seed + 5, count * 3 * Hidden, 0.5f), count, 3 * Hidden));
            }

            var attribute = attributes.Append(G.IntAttribute("hidden_size", Hidden));
            if (direction != "forward") attribute = attribute.Append(G.StringAttribute("direction", direction));
            return g.Node(op, all.ToArray(), op == "LSTM" ? 3 : 2, G.Attributes(attribute.ToArray()));
        }

        /// <summary>
        /// torch.zeros(directions, x.size(1), hidden), as the export of a recurrent layer without initial states builds them
        /// </summary>
        private static string ShapedZeros(G g, string x, int count)
        {
            string batch = g.Node("Gather", new[] { g.Node("Shape", new[] { x }), g.Int64Tensor("index", new long[] { 1 }) }, G.IntAttribute("axis", 0));
            batch = g.Node("Unsqueeze", new[] { batch, g.Int64Tensor("axes", new long[] { 0 }, 1) });
            string shape = g.Node("Concat", new[] { g.Int64Tensor("directions", new long[] { count }, 1), batch, g.Int64Tensor("hidden", new long[] { Hidden }, 1) },
                                  G.IntAttribute("axis", 0));
            return g.Node("ConstantOfShape", new[] { shape }, G.FloatTensorAttribute("value", 0));
        }

        /// <summary>
        /// The output Y [steps, directions, batch, hidden] as the next layer reads it: [steps, batch, directions · hidden]
        /// </summary>
        private static string Joined(G g, string y, string direction)
        {
            if (direction != "bidirectional") return g.Node("Squeeze", new[] { y, g.Int64Tensor("axes", new long[] { 1 }, 1) });

            string transposed = g.Node("Transpose", new[] { y }, G.IntsAttribute("perm", 0, 2, 1, 3));
            return g.Node("Reshape", new[] { transposed, g.Int64Tensor("shape", new long[] { 0, 0, -1 }, 3) });
        }

        /// <summary>
        /// nn.Linear on [steps, batch, width]: MatMul by the transposed weights, then Add of the bias
        /// </summary>
        private static string Linear(G g, string x, int width, int seed)
        {
            string product = g.Node("MatMul", new[] { x, g.FloatTensor("weight", Values(seed, width * Outputs, 0.5f), width, Outputs) });
            return g.Node("Add", new[] { product, g.FloatTensor("bias", Values(seed + 1, Outputs, 0.3f), Outputs) });
        }

        /// <summary>
        /// The attribute of a GRU that applies the reset gate after the recurrent weights, as PyTorch's nn.GRU does
        /// </summary>
        private static Action<ProtoWriter> ResetAfter => G.IntAttribute("linear_before_reset", 1);

        /// <summary>
        /// Stacked layers with the glue PyTorch puts between them, a Linear at every step and an optional Softmax;
        /// <paramref name="resetAfter"/> makes GRUs as nn.GRU exports them, with linear_before_reset 1
        /// </summary>
        private static byte[] Stack(string op, string direction, int layers, bool softMax, Initial initial = Initial.Shaped, bool resetAfter = false)
        {
            var g = new G();
            string x = "input";
            int width = Features;
            Action<ProtoWriter>[] attributes = resetAfter ? new[] { ResetAfter } : Array.Empty<Action<ProtoWriter>>();
            for (int l = 0; l < layers; l++)
            {
                x = Joined(g, Recurrent(g, x, op, width, 10 * (l + 1), direction, initial, attributes: attributes)[0], direction);
                width = Hidden * Directions(direction);
            }

            x = Linear(g, x, width, 100);
            if (softMax) x = g.Node("Softmax", new[] { x }, G.IntAttribute("axis", -1));
            return Model(g, x, new long[] { -1, initial == Initial.Constant ? Batch : -1, Features });
        }

        private static float[][] Sequences(int seed) => Samples(seed, Batch, Steps * Features);

        private static Quad[][] Sequence(float[] values, int features) =>
            Enumerable.Range(0, values.Length / features).Select(t => values.AsSpan(t * features, features).ToArray().Select(v => (Quad)v).ToArray()).ToArray();

        /// <summary>
        /// Asserts that the network computes for every sequence what ONNX Runtime computes for the batch of them, with
        /// the steps first, or the batch first when <paramref name="batchFirst"/>, in the input and in the output
        /// </summary>
        private static void AssertSame(byte[] model, IRecurrentNetwork network, bool batchFirst = false, int seed = 7)
        {
            float[][] sequences = Sequences(seed);
            var data = new float[Batch * Steps * Features];
            for (int b = 0; b < Batch; b++)
            {
                for (int t = 0; t < Steps; t++)
                {
                    int row = batchFirst ? (b * Steps) + t : (t * Batch) + b;
                    sequences[b].AsSpan(t * Features, Features).CopyTo(data.AsSpan(row * Features));
                }
            }

            (float[] expected, long[] shape) = Run(model, data, batchFirst ? new long[] { Batch, Steps, Features } : new long[] { Steps, Batch, Features });
            int width = (int)shape[^1];
            Assert.Equal(width, network.OutputDimension);
            Assert.Equal(Batch * Steps * width, expected.Length);
            for (int b = 0; b < Batch; b++)
            {
                Quad[][] actual = network.Propagate(Sequence(sequences[b], Features));
                for (int t = 0; t < Steps; t++)
                {
                    int row = batchFirst ? (b * Steps) + t : (t * Batch) + b;
                    OnnxExportTests.AssertClose(new[] { expected.AsSpan(row * width, width).ToArray() }, new[] { actual[t].Select(v => (float)v).ToArray() },
                                                $"sequence {b}, step {t}", 1e-5f);
                }
            }
        }

        private static IRecurrentNetwork AssertConverts(byte[] model, bool batchFirst = false)
        {
            IRecurrentNetwork network = OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(model));
            AssertSame(model, network, batchFirst);
            return network;
        }

        [Theory]
        [InlineData("LSTM", "forward", 2)]
        [InlineData("LSTM", "reverse", 1)]
        [InlineData("LSTM", "bidirectional", 2)]
        [InlineData("GRU", "forward", 2)]
        [InlineData("GRU", "reverse", 1)]
        [InlineData("GRU", "bidirectional", 2)]
        [InlineData("RNN", "forward", 2)]
        [InlineData("RNN", "reverse", 1)]
        [InlineData("RNN", "bidirectional", 2)]
        public void StackedLayers_ComputeWhatTheGraphComputes(string op, string direction, int layers)
        {
            IRecurrentNetwork network = AssertConverts(Stack(op, direction, layers, softMax: false));

            Assert.Equal(op == "LSTM" ? NeuronType.LSTM : op == "GRU" ? NeuronType.GRU : NeuronType.RNN, network.CellType);
            Assert.False(((ANN.Net.Recurrent.RecurrentNetwork)network).GruResetAfter);
            Assert.Equal(direction == "forward" ? RecurrentDirection.Forward : direction == "reverse" ? RecurrentDirection.Backward : RecurrentDirection.Both, ((ANN.Net.Recurrent.RecurrentNetwork)network).Direction);
            Assert.Equal(layers, network.LayersCount);
            Assert.False(network.OutputApplySoftMax);

            int gates = Gates(op), count = Directions(direction);
            long weights = count * gates * Hidden * (Features + Hidden + 1);
            for (int l = 1; l < layers; l++) weights += count * gates * Hidden * ((count * Hidden) + Hidden + 1);
            Assert.Equal(weights + (count * Hidden * Outputs) + Outputs, network.ParameterCount);
        }

        /// <summary>
        /// nn.GRU, whose candidate is tanh(W_n x + b_in + r ⊙ (U_n h + b_hn)) (linear_before_reset 1), stacked with the
        /// glue PyTorch writes: the network keeps Rb_h apart as b_hn
        /// </summary>
        [Theory]
        [InlineData("forward", 1, false)]
        [InlineData("forward", 2, true)]
        [InlineData("reverse", 1, true)]
        [InlineData("reverse", 2, false)]
        [InlineData("bidirectional", 1, false)]
        [InlineData("bidirectional", 2, true)]
        public void StackedResetAfterGrus_ComputeWhatTheGraphComputes(string direction, int layers, bool softMax)
        {
            IRecurrentNetwork network = AssertConverts(Stack("GRU", direction, layers, softMax, resetAfter: true));

            Assert.Equal(NeuronType.GRU, network.CellType);
            Assert.True(((ANN.Net.Recurrent.RecurrentNetwork)network).GruResetAfter);
            Assert.Equal(layers, network.LayersCount);
            Assert.Equal(softMax, network.OutputApplySoftMax);

            // the weights and biases of a GRU and b_hn of every layer
            int count = Directions(direction);
            long weights = count * ((3 * Hidden * (Features + Hidden + 1)) + Hidden);
            for (int l = 1; l < layers; l++) weights += count * ((3 * Hidden * ((count * Hidden) + Hidden + 1)) + Hidden);
            Assert.Equal(weights + (count * Hidden * Outputs) + Outputs, network.ParameterCount);
        }

        /// <summary>
        /// nn.GRU(batch_first=True) and Keras GRU (reset_after, through tf2onnx) read [batch, steps, features] through a
        /// Transpose; here with a constant zero state, out.reshape(-1, hidden), a Gemm and a soft-max
        /// </summary>
        [Fact]
        public void BatchFirstResetAfterGruWithGemm_ComputesWhatTheGraphComputes()
        {
            var g = new G();
            string x = g.Node("Transpose", new[] { "input" }, G.IntsAttribute("perm", 1, 0, 2));
            x = Joined(g, Recurrent(g, x, "GRU", Features, 3, initial: Initial.Constant, attributes: ResetAfter)[0], "forward");
            x = g.Node("Transpose", new[] { x }, G.IntsAttribute("perm", 1, 0, 2));
            x = g.Node("Reshape", new[] { x, g.Int64Tensor("shape", new long[] { -1, Hidden }, 2) });
            x = g.Node("Gemm", new[] { x, g.FloatTensor("weight", Values(40, Outputs * Hidden, 0.5f), Outputs, Hidden), g.FloatTensor("bias", Values(41, Outputs, 0.3f), Outputs) },
                       G.IntAttribute("transB", 1));
            x = g.Node("Softmax", new[] { x }, G.IntAttribute("axis", 1));
            byte[] model = Model(g, x, new long[] { Batch, -1, Features });

            IRecurrentNetwork network = AssertConverts(model, batchFirst: true);

            Assert.True(((ANN.Net.Recurrent.RecurrentNetwork)network).GruResetAfter);
            Assert.True(network.OutputApplySoftMax);
        }

        /// <summary>
        /// A reset-after GRU without bias and initial states that ends the model
        /// </summary>
        [Fact]
        public void ResetAfterGruWithoutBias_GivesTheHiddenVectors()
        {
            var g = new G();
            string x = Joined(g, Recurrent(g, "input", "GRU", Features, 5, "bidirectional", Initial.None, bias: false, attributes: ResetAfter)[0], "bidirectional");
            IRecurrentNetwork network = AssertConverts(Model(g, x, new long[] { -1, -1, Features }));

            Assert.True(((ANN.Net.Recurrent.RecurrentNetwork)network).GruResetAfter);
            Assert.Equal(2 * Hidden, network.OutputDimension);
        }

        [Fact]
        public void ConvertedResetAfterGru_TrainsFurtherAndSavesAndLoads()
        {
            byte[] model = Stack("GRU", "bidirectional", 2, softMax: true, resetAfter: true);
            IRecurrentNetwork network = OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(model), OptimizerTypes.Adam);

            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(network, stream);
                stream.Position = 0;
                AssertSame(model, (IRecurrentNetwork)ModelSerializer.LoadSequence(stream));
            }

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            Quad[][][] inputs = Samples(50, 8, Steps * Features).Select(x => Sequence(x, Features)).ToArray();
            Quad[][][] targets = inputs.Select((x, i) => x.Select((_, t) => Enumerable.Range(0, Outputs).Select(o => (Quad)(o == (i + t) % Outputs ? 1 : 0)).ToArray()).ToArray())
                                       .ToArray();

            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 80; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first / 2, $"loss went from {first} to {last}");
        }

        /// <summary>
        /// nn.LSTM(batch_first=True) with peepholes, a constant zero state, out.reshape(-1, hidden) and a Gemm, then a
        /// soft-max over the outputs of every step
        /// </summary>
        [Fact]
        public void BatchFirstPeepholeLstmWithGemm_ComputesWhatTheGraphComputes()
        {
            var g = new G();
            string x = g.Node("Transpose", new[] { "input" }, G.IntsAttribute("perm", 1, 0, 2));
            x = Joined(g, Recurrent(g, x, "LSTM", Features, 3, initial: Initial.Constant, peepholes: true)[0], "forward");
            x = g.Node("Transpose", new[] { x }, G.IntsAttribute("perm", 1, 0, 2));
            x = g.Node("Reshape", new[] { x, g.Int64Tensor("shape", new long[] { -1, Hidden }, 2) });
            x = g.Node("Gemm", new[] { x, g.FloatTensor("weight", Values(40, Outputs * Hidden, 0.5f), Outputs, Hidden), g.FloatTensor("bias", Values(41, Outputs, 0.3f), Outputs) },
                       G.IntAttribute("transB", 1));
            x = g.Node("Softmax", new[] { x }, G.IntAttribute("axis", 1));
            byte[] model = Model(g, x, new long[] { Batch, -1, Features });

            IRecurrentNetwork network = AssertConverts(model, batchFirst: true);

            Assert.Equal(NeuronType.LSTMPeepHole, network.CellType);
            Assert.True(network.OutputApplySoftMax);
        }

        /// <summary>
        /// A model that ends with its recurrent layer, without bias and initial states, gets an output layer that passes
        /// the hidden vectors on
        /// </summary>
        [Theory]
        [InlineData("forward")]
        [InlineData("bidirectional")]
        public void ModelEndingWithTheRecurrentLayer_GivesTheHiddenVectors(string direction)
        {
            var g = new G();
            string x = Joined(g, Recurrent(g, "input", "GRU", Features, 5, direction, Initial.None, bias: false)[0], direction);
            IRecurrentNetwork network = AssertConverts(Model(g, x, new long[] { -1, -1, Features }));

            Assert.Equal(Hidden * Directions(direction), network.OutputDimension);
        }

        [Fact]
        public void ConvertedNetwork_TrainsFurther()
        {
            IRecurrentNetwork network = OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(Stack("LSTM", "bidirectional", 2, softMax: true)), OptimizerTypes.Adam,
                                                                        LossFunctionTypes.CrossEntropy);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;

            Quad[][][] inputs = Samples(50, 8, Steps * Features).Select(x => Sequence(x, Features)).ToArray();
            Quad[][][] targets = inputs.Select((x, i) => x.Select((_, t) => Enumerable.Range(0, Outputs).Select(o => (Quad)(o == (i + t) % Outputs ? 1 : 0)).ToArray()).ToArray())
                                       .ToArray();

            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 80; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first / 2, $"loss went from {first} to {last}");
        }

        [Fact]
        public void ConvertedNetwork_SavesAndLoads()
        {
            byte[] model = Stack("GRU", "bidirectional", 2, softMax: true);
            IRecurrentNetwork network = OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(model));

            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream);
            stream.Position = 0;
            var loaded = (IRecurrentNetwork)ModelSerializer.LoadSequence(stream);

            AssertSame(model, loaded);
        }

        [Fact]
        public void WrongLoss_IsRejected()
        {
            OnnxModel model = OnnxImporter.Load(Stack("RNN", "forward", 1, softMax: false));
            var exception = Assert.Throws<ArgumentException>(() => OnnxImporter.ToRecurrentNetwork(model, OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy));
            Assert.Contains("Squared", exception.Message, StringComparison.Ordinal);
        }

        public static IEnumerable<object[]> Unconvertible()
        {
            static object[] Case(string label, string expected, Func<G, string> build, long[] shape = null)
            {
                var graph = new G();
                string output = build(graph);
                return new object[] { label, expected, Model(graph, output, shape ?? new long[] { -1, -1, Features }) };
            }

            static string Layer(G g, string op, string direction = "forward", Initial initial = Initial.Shaped, params Action<ProtoWriter>[] attributes) =>
                Joined(g, Recurrent(g, "input", op, Features, 1, direction, initial, attributes: attributes)[0], direction);

            yield return Case("linear_before_reset on an LSTM", "linear_before_reset", g => Layer(g, "LSTM", attributes: ResetAfter));
            yield return Case("GRUs that reset before and after the recurrent weights", "linear_before_reset", g =>
                Joined(g, Recurrent(g, Layer(g, "GRU", attributes: ResetAfter), "GRU", Hidden, 2)[0], "forward"));
            yield return Case("GRUs that reset after and before the recurrent weights", "same cell", g =>
                Joined(g, Recurrent(g, Layer(g, "GRU"), "GRU", Hidden, 2, attributes: ResetAfter)[0], "forward"));
            yield return Case("other activations", "activations", g => Layer(g, "LSTM", attributes: G.StringsAttribute("activations", "Sigmoid", "Relu", "Tanh")));
            yield return Case("activation parameters", "activation_alpha", g => Layer(g, "RNN", attributes: new[]
            {
                G.StringsAttribute("activations", "Tanh"), G.FloatsAttribute("activation_alpha", 1f)
            }));
            yield return Case("clip", "clip", g => Layer(g, "LSTM", attributes: G.FloatAttribute("clip", 3f)));
            yield return Case("input forget", "input_forget", g => Layer(g, "LSTM", attributes: G.IntAttribute("input_forget", 1)));
            yield return Case("batch-first layout", "layout", g => Layer(g, "GRU", attributes: G.IntAttribute("layout", 1)));
            yield return Case("non-zero initial state", "zero initial states", g => Layer(g, "LSTM", initial: Initial.NonZero), new long[] { -1, Batch, Features });
            yield return Case("sequence lengths", "sequence_lens", SequenceLengths);
            yield return Case("last hidden state as the output", "last hidden state", g => Recurrent(g, "input", "GRU", Features, 1)[1]);
            yield return Case("last cell state read by a node", "last cell state", g =>
            {
                string[] y = Recurrent(g, "input", "LSTM", Features, 1);
                return g.Node("Add", new[] { Joined(g, y[0], "forward"), g.Node("Squeeze", new[] { y[2], g.Int64Tensor("axes", new long[] { 0 }, 1) }) });
            });
            yield return Case("layers of different hidden sizes", "same cell", g =>
            {
                string x = Layer(g, "LSTM");
                string[] next = g.Node("LSTM", new[]
                {
                    x, g.FloatTensor("W", Values(3, 4 * 2 * Hidden, 0.5f), 1, 8, Hidden), g.FloatTensor("R", Values(4, 8 * 2, 0.5f), 1, 8, 2)
                }, 3, G.IntAttribute("hidden_size", 2));
                return Joined(g, next[0], "forward");
            });
            yield return Case("layers of different cells", "same cell", g =>
                Joined(g, Recurrent(g, Layer(g, "LSTM"), "GRU", Hidden, 2)[0], "forward"));
            yield return Case("directions joined without the transpose", "mix", g =>
            {
                string[] y = Recurrent(g, "input", "RNN", Features, 1, "bidirectional");
                return g.Node("Reshape", new[] { y[0], g.Int64Tensor("shape", new long[] { 0, 0, -1 }, 3) });
            });
            yield return Case("activation after the output layer", "linear", g => g.Node("Relu", new[] { Linear(g, Layer(g, "RNN"), Hidden, 5) }));
            yield return Case("two output layers", "one output layer", g => Linear(g, Linear(g, Layer(g, "RNN"), Hidden, 5), Outputs, 7));
            yield return Case("soft-max over the steps", "soft-max", g => g.Node("Softmax", new[] { Linear(g, Layer(g, "RNN"), Hidden, 5) }, G.IntAttribute("axis", 0)));
            yield return Case("recurrent layer reading the input transformed", "not part", g =>
                Joined(g, Recurrent(g, g.Node("Relu", new[] { "input" }), "RNN", Features, 1)[0], "forward"));
            yield return Case("no recurrent layer", "no LSTM", g => g.Node("Identity", new[] { "input" }));
            yield return Case("output layer reading the input", "hidden vectors", g => Linear(g, "input", Features, 5));
            yield return Case("output of the steps mixed with the batch", "mix", g =>
                g.Node("Reshape", new[] { Layer(g, "RNN"), g.Int64Tensor("shape", new long[] { 0, -1 }, 2) }));
        }

        private static string SequenceLengths(G g)
        {
            string[] y = g.Node("RNN", new[]
            {
                "input",
                g.FloatTensor("W", Values(1, Hidden * Features, 0.5f), 1, Hidden, Features),
                g.FloatTensor("R", Values(2, Hidden * Hidden, 0.5f), 1, Hidden, Hidden),
                string.Empty,
                g.Node("Cast", new[] { g.Node("Gather", new[] { g.Node("Shape", new[] { "input" }), g.Int64Tensor("index", new long[] { 1 }) }) },
                       G.IntAttribute("to", 6))
            }, 2, G.IntAttribute("hidden_size", Hidden));
            return Joined(g, y[0], "forward");
        }

        [Theory]
        [MemberData(nameof(Unconvertible))]
        public void OtherGraphs_AreRejectedWithTheReason(string label, string expected, byte[] model)
        {
            OnnxModel loaded = OnnxImporter.Load(model);
            var exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToRecurrentNetwork(loaded));
            Assert.True(exception.Message.Contains(expected, StringComparison.OrdinalIgnoreCase), $"{label}: {exception.Message}");
        }
    }
}
