using System;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX operators of a mixture of experts with top-k routing: the gate network's logits go through Softmax; expert e
    /// is chosen when fewer than k experts beat it, an expert beating it with a higher probability or with the same
    /// probability and a lower index (exactly the choice of <see cref="Experts.ExpertRouting"/>, without TopK). The gates
    /// are the chosen probabilities, divided by their sum when k &gt; 1, and 0 for the other experts; the output is the
    /// gate-weighted sum of all expert outputs (MatMul of [batch, 1, experts] and [batch, experts, outputs]). Routing has
    /// no noise, and the load balancing loss only trains, so neither is part of the model
    /// </summary>
    internal static class ExpertsOnnxBuilder
    {
        public static string Emit(OnnxGraph graph, Experts.MixtureOfExpertsNetwork network, string input, OnnxExportOptions options)
        {
            int count = network.Experts.Count, k = network.ExpertsPerInput;

            string logits = Inner(graph, network.Gate, input, options, "gate");
            string probabilities = graph.Node("Softmax", new[] { logits }, OnnxGraph.IntAttribute("axis", 1));
            string chosen = Chosen(graph, probabilities, count, k);
            string gates = graph.Node("Mul", new[] { probabilities, chosen });
            if (k > 1)
            {
                string sum = graph.Node("ReduceSum", new[] { gates, graph.Int64s("axes", 1) }, OnnxGraph.IntAttribute("keepdims", 1));
                gates = graph.Node("Div", new[] { gates, sum });
            }

            // [batch, experts, outputs]
            string[] outputs = network.Experts.Select((expert, e) => graph.Node("Unsqueeze", new[] { Inner(graph, expert, input, options, $"expert {e}"), graph.Int64s("axes", 1) }))
                                              .ToArray();
            string stacked = outputs.Length == 1 ? outputs[0] : graph.Node("Concat", outputs, OnnxGraph.IntAttribute("axis", 1));
            string weighted = graph.Node("MatMul", new[] { graph.Node("Unsqueeze", new[] { gates, graph.Int64s("axes", 1) }), stacked });
            return graph.Node("Squeeze", new[] { weighted, graph.Int64s("axes", 1) });
        }

        /// <summary>
        /// [batch, experts] of 1 for the k chosen experts and 0 for the others. The rank of expert e is the number of
        /// experts j with p_j &gt; p_e, or p_j = p_e and j &lt; e; the k experts of rank below k are chosen
        /// </summary>
        private static string Chosen(OnnxGraph graph, string probabilities, int count, int k)
        {
            if (k == count) return graph.Scalar(1f);

            string column = graph.Node("Unsqueeze", new[] { probabilities, graph.Int64s("axes", 2) }); // p_e at [b, e, 0]
            string row = graph.Node("Unsqueeze", new[] { probabilities, graph.Int64s("axes", 1) });    // p_j at [b, 0, j]
            string greater = graph.Node("Cast", new[] { graph.Node("Greater", new[] { row, column }) }, OnnxGraph.IntAttribute("to", 1));
            string equal = graph.Node("Cast", new[] { graph.Node("Equal", new[] { row, column }) }, OnnxGraph.IntAttribute("to", 1));

            // [e, j] = 1 where j < e: on a tie the lower index wins
            var lower = new float[count * count];
            for (int e = 0; e < count; e++)
            {
                for (int j = 0; j < e; j++) lower[(e * count) + j] = 1;
            }

            string beats = graph.Node("Add", new[] { greater, graph.Node("Mul", new[] { equal, graph.FloatTensor("lower_index", lower, count, count) }) });
            string rank = graph.Node("ReduceSum", new[] { beats, graph.Int64s("axes", 2) }, OnnxGraph.IntAttribute("keepdims", 0));
            return graph.Node("Cast", new[] { graph.Node("Less", new[] { rank, graph.Scalar(k) }) }, OnnxGraph.IntAttribute("to", 1));
        }

        private static string Inner(OnnxGraph graph, IVectorNetwork network, string input, OnnxExportOptions options, string what)
        {
            try
            {
                return OnnxVectorNetworks.Emit(graph, network, input, options);
            }
            catch (NotSupportedException exception)
            {
                throw new NotSupportedException($"The {what} of the mixture of experts cannot be exported: {exception.Message}", exception);
            }
        }
    }
}
