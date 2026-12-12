using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Recurrent;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX graph of a recurrent network. The input [batch, sequence, features] is transposed to the time-major layout of
    /// the ONNX recurrent operators; every level is one LSTM, GRU or RNN node (direction forward, reverse or
    /// bidirectional), whose Y [sequence, directions, batch, hidden] becomes [sequence, batch, directions · hidden]: the
    /// forward and then the backward hidden vector of every step, as the network joins them. Attention, the output layer
    /// and its soft-max follow on [batch, sequence, values].
    /// The cells map onto the ONNX operators exactly: an LSTM's gates i, f, g, o become i, o, f, c and its peepholes
    /// p_i, p_f, p_o become P = [P_i, P_o, P_f]; a GRU's gates r, u, n become z (= u), r, h with linear_before_reset = 0,
    /// which applies the reset gate before the recurrent weights as the network does, and its single candidate bias goes
    /// to Wb_h with Rb_h = 0; a GRU that applies the reset gate after the recurrent weights
    /// (<see cref="Abstractions.Settings.RecurrentNetworkSettings.GruResetAfter"/>) gets linear_before_reset = 1, with b_in in
    /// Wb_h and b_hn in Rb_h; an RNN is tanh. The other recurrence biases Rb are 0, because the network has one bias per gate
    /// </summary>
    internal sealed class RecurrentOnnxBuilder
    {
        private const int Opset = 13;

        private readonly RecurrentNetwork network;
        private readonly OnnxExportOptions options;
        private readonly OnnxGraph graph = new OnnxGraph();

        public RecurrentOnnxBuilder(RecurrentNetwork network, OnnxExportOptions options)
        {
            this.network = network;
            this.options = options;
        }

        private int Hidden => network.HiddenDimension;

        private int Directions => network.Direction == RecurrentDirection.Both ? 2 : 1;

        private int Width => Hidden * Directions;

        public byte[] Build()
        {
            if (options.WeightPrecision != WeightPrecision.Single)
                throw new NotSupportedException("Recurrent networks are exported with float weights only");

            // [sequence, batch, features]
            string x = graph.Node("Transpose", new[] { options.InputName }, OnnxGraph.IntsAttribute("perm", 1, 0, 2));
            for (int level = 0; level < network.LayersCount; level++)
            {
                x = Level(level, x);
            }

            // [batch, sequence, width]
            string hidden = graph.Node("Transpose", new[] { x }, OnnxGraph.IntsAttribute("perm", 1, 0, 2));
            if (network.Attention != null) hidden = Attention(hidden);

            string output = graph.Node("MatMul", new[] { hidden, Weights("output_weights", network.OutputWeights.Weights, Width, network.OutputDimension) });
            output = graph.Node("Add", new[] { output, graph.FloatTensor("output_biases", network.OutputBiases.Weights.ToArray(), network.OutputDimension) });
            if (network.OutputApplySoftMax) output = graph.Node("Softmax", new[] { output }, OnnxGraph.IntAttribute("axis", -1));
            graph.Node("Identity", new[] { output }, output: options.OutputName);

            OnnxDimension batch = OnnxDimension.Open("batch"), sequence = OnnxDimension.Open("sequence");
            return graph.ToModel(options.GraphName,
                                 new[] { (options.InputName, new[] { batch, sequence, OnnxDimension.Fixed(network.InputDimension) }) },
                                 new[] { (options.OutputName, new[] { batch, sequence, OnnxDimension.Fixed(network.OutputDimension) }) },
                                 Opset, $"Exported from an ANN.Net recurrent network ({network.CellType}, {network.Direction})");
        }

        /// <summary>
        /// One level: [sequence, batch, inputs] to [sequence, batch, width]
        /// </summary>
        private string Level(int level, string x)
        {
            RecurrentLayer[] layers = Enumerable.Range(0, Directions).Select(d => network.Layers[(level * Directions) + d]).ToArray();
            RecurrentLayer first = layers[0];
            int gates = first.Columns / Hidden;

            // ONNX gate g takes the network's gate order[g]
            int[] order = network.CellType switch
            {
                NeuronType.LSTM or NeuronType.LSTMPeepHole => new[] { 0, 3, 1, 2 }, // i, o, f, c from i, f, g, o
                NeuronType.GRU => new[] { 1, 0, 2 },                                // z, r, h from r, u, n
                _ => new[] { 0 }
            };

            var w = new List<float>();
            var r = new List<float>();
            var b = new List<float>();
            var p = new List<float>();
            foreach (RecurrentLayer layer in layers)
            {
                ReadOnlySpan<float> weights = layer.Weights.Weights;
                ReadOnlySpan<float> biases = layer.Biases.Weights;
                for (int g = 0; g < gates; g++)
                {
                    for (int j = 0; j < Hidden; j++)
                    {
                        int column = (order[g] * Hidden) + j;
                        for (int k = 0; k < layer.InputSize; k++) w.Add(weights[(k * layer.Columns) + column]);
                        for (int k = 0; k < Hidden; k++) r.Add(weights[((layer.InputSize + k) * layer.Columns) + column]);
                    }
                }

                // Wb in the gate order, then Rb: 0 but for b_hn of a GRU that resets after the recurrent weights
                for (int g = 0; g < gates; g++)
                {
                    for (int j = 0; j < Hidden; j++) b.Add(biases[(order[g] * Hidden) + j]);
                }

                var recurrentBiases = new float[gates * Hidden];
                if (layer is GruLayer { ResetAfter: true } gru)
                {
                    // Rb_h = b_hn, the bias inside the reset gate
                    gru.RecurrentBias.Weights.CopyTo(recurrentBiases.AsSpan(2 * Hidden, Hidden));
                }

                b.AddRange(recurrentBiases);

                if (layer is LstmLayer { HasPeepholes: true } lstm)
                {
                    // P = [P_i, P_o, P_f] from p_i, p_f, p_o
                    ReadOnlySpan<float> peepholes = lstm.Peepholes.Weights;
                    foreach (int part in new[] { 0, 2, 1 })
                    {
                        for (int j = 0; j < Hidden; j++) p.Add(peepholes[(part * Hidden) + j]);
                    }
                }
            }

            int inputs = first.InputSize;
            var operands = new List<string>
            {
                x,
                graph.FloatTensor("W", w.ToArray(), Directions, gates * Hidden, inputs),
                graph.FloatTensor("R", r.ToArray(), Directions, gates * Hidden, Hidden),
                graph.FloatTensor("B", b.ToArray(), Directions, 2 * gates * Hidden)
            };

            if (p.Count > 0)
            {
                // sequence_lens, initial_h and initial_c are left out: every sequence runs to its end from zero states
                operands.AddRange(new[] { string.Empty, string.Empty, string.Empty, graph.FloatTensor("P", p.ToArray(), Directions, 3 * Hidden) });
            }

            string op = network.CellType switch
            {
                NeuronType.LSTM or NeuronType.LSTMPeepHole => "LSTM",
                NeuronType.GRU => "GRU",
                _ => "RNN"
            };
            string direction = network.Direction switch
            {
                RecurrentDirection.Both => "bidirectional",
                RecurrentDirection.Backward => "reverse",
                _ => "forward"
            };

            var attributes = new List<Action<ProtoWriter>>
            {
                OnnxGraph.IntAttribute("hidden_size", Hidden),
                OnnxGraph.StringAttribute("direction", direction)
            };
            if (op == "GRU") attributes.Add(OnnxGraph.IntAttribute("linear_before_reset", network.GruResetAfter ? 1 : 0));

            // Y: [sequence, directions, batch, hidden]
            string y = graph.Node(op, operands.ToArray(), OnnxGraph.Attributes(attributes.ToArray()));
            string joined = graph.Node("Transpose", new[] { y }, OnnxGraph.IntsAttribute("perm", 0, 2, 1, 3));
            return graph.Node("Reshape", new[] { joined, graph.Int64s("shape", 0, 0, Width) });
        }

        /// <summary>
        /// The attentional hidden states tanh(Wc [c; h] + bc) of [batch, sequence, width], with c the attention-weighted
        /// mix of the hidden states; a network that reads only forwards attends to the steps up to the current one
        /// </summary>
        private string Attention(string hidden)
        {
            RecurrentAttention attention = network.Attention;
            string scores;
            switch (attention.Type)
            {
                case RecurrentAttentionType.Additive:
                {
                    int dimension = attention.Dimension;
                    string queries = graph.Node("MatMul", new[] { hidden, Weights("query_weights", attention.QueryWeights.Weights, Width, dimension) });
                    string keys = graph.Node("MatMul", new[] { hidden, Weights("key_weights", attention.KeyWeights.Weights, Width, dimension) });
                    keys = graph.Node("Add", new[] { keys, graph.FloatTensor("key_biases", attention.KeyBiases.Weights.ToArray(), dimension) });

                    // [batch, t, s, dimension] = q(t) + k(s), then Σ v tanh(...)
                    string sum = graph.Node("Add", new[]
                    {
                        graph.Node("Unsqueeze", new[] { queries, graph.Int64s("axes", 2) }),
                        graph.Node("Unsqueeze", new[] { keys, graph.Int64s("axes", 1) })
                    });
                    string activated = graph.Node("Tanh", new[] { sum });
                    string weighted = graph.Node("Mul", new[] { activated, graph.FloatTensor("score_vector", attention.ScoreVector.Weights.ToArray(), dimension) });
                    scores = graph.Node("ReduceSum", new[] { weighted, graph.Int64s("axes", -1) }, OnnxGraph.IntAttribute("keepdims", 0));
                    break;
                }

                case RecurrentAttentionType.General:
                {
                    string keys = graph.Node("MatMul", new[] { hidden, Weights("key_weights", attention.KeyWeights.Weights, Width, Width) });
                    scores = graph.Node("MatMul", new[] { hidden, graph.Node("Transpose", new[] { keys }, OnnxGraph.IntsAttribute("perm", 0, 2, 1)) });
                    break;
                }

                default:
                    scores = graph.Node("MatMul", new[] { hidden, graph.Node("Transpose", new[] { hidden }, OnnxGraph.IntsAttribute("perm", 0, 2, 1)) });
                    break;
            }

            if (attention.Causal)
            {
                // step t attends to the steps s <= t
                string shape = graph.Node("Shape", new[] { hidden });
                string steps = graph.Node("Gather", new[] { shape, graph.Int64Tensor("sequence_index", new[] { 1L }) }, OnnxGraph.IntAttribute("axis", 0));
                string positions = graph.Node("Range", new[] { graph.Int64Tensor("zero", new[] { 0L }), steps, graph.Int64Tensor("one", new[] { 1L }) });
                string rows = graph.Node("Unsqueeze", new[] { positions, graph.Int64s("axes", 1) });
                string columns = graph.Node("Unsqueeze", new[] { positions, graph.Int64s("axes", 0) });
                string allowed = graph.Node("LessOrEqual", new[] { columns, rows });
                scores = graph.Node("Where", new[] { allowed, scores, graph.Scalar(float.NegativeInfinity) });
            }

            string weights = graph.Node("Softmax", new[] { scores }, OnnxGraph.IntAttribute("axis", -1));
            string context = graph.Node("MatMul", new[] { weights, hidden });
            string combined = graph.Node("Concat", new[] { context, hidden }, OnnxGraph.IntAttribute("axis", -1));
            combined = graph.Node("MatMul", new[] { combined, Weights("combination_weights", attention.CombinationWeights.Weights, 2 * Width, Width) });
            combined = graph.Node("Add", new[] { combined, graph.FloatTensor("combination_biases", attention.CombinationBiases.Weights.ToArray(), Width) });
            return graph.Node("Tanh", new[] { combined });
        }

        private string Weights(string name, ReadOnlySpan<float> values, int rows, int columns) => graph.FloatTensor(name, values.ToArray(), rows, columns);
    }
}
