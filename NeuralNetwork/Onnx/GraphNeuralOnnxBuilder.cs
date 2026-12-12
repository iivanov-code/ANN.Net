using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.GraphNeural;
using ANN.Net.Transformers;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX graph of a graph neural network for one graph: node features [nodes, features] and a dense adjacency
    /// [nodes, nodes]. Any entry off the diagonal that is not 0 is an edge from its row to its column; the diagonal is
    /// ignored, as the network ignores edges from a node to itself. With N[i, j] = 1 when node i receives from node j:
    /// a graph convolution computes D^-1/2 (N + I) D^-1/2 H W + b with D the row sums of N + I; a Sage layer
    /// [H, N H / max(1, row sums of N)] W + b; graph attention the per-head soft-max, over the node and the nodes it
    /// receives from, of LeakyReLU(a · z_j + a' · z_i, 0.2) with z = H W + b. Every layer is activated; the readout
    /// (ReduceMean, ReduceSum, ReduceMax over the nodes) and the output layer with its soft-max follow
    /// </summary>
    internal sealed class GraphNeuralOnnxBuilder
    {
        private const int Opset = 13;

        private readonly GraphNeuralNetwork network;
        private readonly OnnxExportOptions options;
        private readonly OnnxGraph graph = new OnnxGraph();

        public GraphNeuralOnnxBuilder(GraphNeuralNetwork network, OnnxExportOptions options)
        {
            this.network = network;
            this.options = options;
        }

        public byte[] Build()
        {
            if (options.WeightPrecision != WeightPrecision.Single)
                throw new NotSupportedException("Graph neural networks are exported with float weights only");
            if (string.Equals(options.InputName, options.AdjacencyName, StringComparison.Ordinal))
                throw new ArgumentException("The node features and the adjacency need different names", nameof(options));

            // node i receives from node j where incoming[i, j] is true; the node itself is not among them
            string adjacency = options.AdjacencyName;
            string shape = graph.Node("Shape", new[] { adjacency });
            string count = graph.Node("Gather", new[] { shape, graph.Int64Tensor("node_index", new[] { 0L }) }, OnnxGraph.IntAttribute("axis", 0));
            string positions = graph.Node("Range", new[] { graph.Int64Tensor("zero", new[] { 0L }), count, graph.Int64Tensor("one", new[] { 1L }) });
            string identity = graph.Node("Equal", new[]
            {
                graph.Node("Unsqueeze", new[] { positions, graph.Int64s("axes", 1) }),
                graph.Node("Unsqueeze", new[] { positions, graph.Int64s("axes", 0) })
            });
            string edges = graph.Node("Not", new[] { graph.Node("Equal", new[] { graph.Node("Transpose", new[] { adjacency }, OnnxGraph.IntsAttribute("perm", 1, 0)), graph.Scalar(0f) }) });
            string incoming = graph.Node("And", new[] { edges, graph.Node("Not", new[] { identity }) });
            var structure = new Structure(graph, incoming, identity);

            string hidden = options.InputName;
            foreach (IGraphLayer layer in network.Layers)
            {
                string preActivation = layer switch
                {
                    GraphConvolutionLayer convolution => Convolution(convolution, structure, hidden),
                    GraphSageLayer sage => Sage(sage, structure, hidden),
                    GraphAttentionLayer attention => Attention(attention, structure, hidden),
                    _ => throw new NotSupportedException($"A {layer.GetType().Name} cannot be exported to ONNX")
                };

                // dropout only trains
                hidden = OnnxActivations.Apply(graph, preActivation, network.Settings.ActivationType);
            }

            GraphReadout readout = network.Readout;
            if (readout != GraphReadout.Nodes)
            {
                string reduction = readout switch
                {
                    GraphReadout.Mean => "ReduceMean",
                    GraphReadout.Sum => "ReduceSum",
                    _ => "ReduceMax"
                };
                hidden = readout == GraphReadout.Sum
                    ? graph.Node(reduction, new[] { hidden, graph.Int64s("axes", 0) }, OnnxGraph.IntAttribute("keepdims", 1))
                    : graph.Node(reduction, new[] { hidden }, OnnxGraph.Attributes(OnnxGraph.IntsAttribute("axes", 0), OnnxGraph.IntAttribute("keepdims", 1)));
            }

            string output = Project(network.OutputProjection, hidden, "output");
            if (network.OutputApplySoftMax) output = graph.Node("Softmax", new[] { output }, OnnxGraph.IntAttribute("axis", -1));
            graph.Node("Identity", new[] { output }, output: options.OutputName);

            OnnxDimension nodes = OnnxDimension.Open("nodes");
            OnnxDimension rows = readout == GraphReadout.Nodes ? nodes : OnnxDimension.Fixed(1);
            return graph.ToModel(options.GraphName,
                                 new[]
                                 {
                                     (options.InputName, new[] { nodes, OnnxDimension.Fixed(network.InputDimension) }),
                                     (adjacency, new[] { nodes, nodes })
                                 },
                                 new[] { (options.OutputName, new[] { rows, OnnxDimension.Fixed(network.OutputDimension) }) },
                                 Opset, $"Exported from an ANN.Net graph neural network ({network.Settings.LayerType}, readout {readout})");
        }

        /// <summary>
        /// D^-1/2 (N + I) D^-1/2 H, then W and b
        /// </summary>
        private string Convolution(GraphConvolutionLayer layer, Structure structure, string hidden)
        {
            string normalized = graph.Node("Mul", new[]
            {
                graph.Node("Mul", new[] { structure.InverseRootDegrees, structure.WithSelf }),
                graph.Node("Transpose", new[] { structure.InverseRootDegrees }, OnnxGraph.IntsAttribute("perm", 1, 0))
            });
            return Project(layer.Projection, graph.Node("MatMul", new[] { normalized, hidden }), "gcn");
        }

        /// <summary>
        /// [H, mean of the neighbours' H], then W and b; the mean of no neighbours is 0
        /// </summary>
        private string Sage(GraphSageLayer layer, Structure structure, string hidden)
        {
            string sum = graph.Node("MatMul", new[] { structure.Incoming, hidden });
            string mean = graph.Node("Div", new[] { sum, graph.Node("Max", new[] { structure.NeighbourCounts, graph.Scalar(1f) }) });
            return Project(layer.Projection, graph.Node("Concat", new[] { hidden, mean }, OnnxGraph.IntAttribute("axis", 1)), "sage");
        }

        /// <summary>
        /// z = H W + b; every head mixes the z of the node and the nodes it receives from with the soft-max of
        /// LeakyReLU(a · z_j + a' · z_i)
        /// </summary>
        private string Attention(GraphAttentionLayer layer, Structure structure, string hidden)
        {
            int heads = layer.HeadsCount, size = layer.HeadDimension;
            string projected = Project(layer.Projection, hidden, "gat");

            // [heads, nodes, size]
            string perHead = graph.Node("Transpose", new[] { graph.Node("Reshape", new[] { projected, graph.Int64s("shape", 0, heads, size) }) },
                                        OnnxGraph.IntsAttribute("perm", 1, 0, 2));
            string source = graph.Node("MatMul", new[] { perHead, graph.FloatTensor("gat_source", layer.SourceWeights.Select(x => (float)x).ToArray(), heads, size, 1) });
            string target = graph.Node("MatMul", new[] { perHead, graph.FloatTensor("gat_target", layer.TargetWeights.Select(x => (float)x).ToArray(), heads, size, 1) });

            // [heads, i, j] = a' · z_i + a · z_j
            string scores = graph.Node("Add", new[] { target, graph.Node("Transpose", new[] { source }, OnnxGraph.IntsAttribute("perm", 0, 2, 1)) });
            scores = graph.Node("LeakyRelu", new[] { scores }, OnnxGraph.FloatAttribute("alpha", GraphAttentionLayer.NegativeSlope));
            scores = graph.Node("Where", new[] { structure.Attended, scores, graph.Scalar(float.NegativeInfinity) });
            string weights = graph.Node("Softmax", new[] { scores }, OnnxGraph.IntAttribute("axis", -1));

            string mixed = graph.Node("Transpose", new[] { graph.Node("MatMul", new[] { weights, perHead }) }, OnnxGraph.IntsAttribute("perm", 1, 0, 2));
            return graph.Node("Reshape", new[] { mixed, graph.Int64s("shape", 0, heads * size) });
        }

        private string Project(LinearProjection projection, string value, string name)
        {
            int inputs = projection.InputsCount, outputs = projection.OutputsCount;
            float[] weights = projection.Weights.Cast<Quad>().Select(x => (float)x).ToArray();
            string product = graph.Node("MatMul", new[] { value, graph.FloatTensor(name + "_weights", weights, inputs, outputs) });
            return graph.Node("Add", new[] { product, graph.FloatTensor(name + "_biases", projection.Biases.Select(x => (float)x).ToArray(), outputs) });
        }

        /// <summary>
        /// Values of the adjacency that the layers share, each computed once when a layer first needs it
        /// </summary>
        private sealed class Structure
        {
            private readonly OnnxGraph graph;
            private readonly string incomingMask;
            private readonly string identity;
            private string incoming;
            private string neighbourCounts;
            private string withSelf;
            private string inverseRootDegrees;
            private string attended;

            public Structure(OnnxGraph graph, string incomingMask, string identity)
            {
                this.graph = graph;
                this.incomingMask = incomingMask;
                this.identity = identity;
            }

            /// <summary>
            /// N as floats
            /// </summary>
            public string Incoming => incoming ??= graph.Node("Cast", new[] { incomingMask }, OnnxGraph.IntAttribute("to", 1));

            /// <summary>
            /// [nodes, 1] row sums of N
            /// </summary>
            public string NeighbourCounts => neighbourCounts ??= graph.Node("ReduceSum", new[] { Incoming, graph.Int64s("axes", 1) }, OnnxGraph.IntAttribute("keepdims", 1));

            /// <summary>
            /// N + I
            /// </summary>
            public string WithSelf => withSelf ??= graph.Node("Add", new[] { Incoming, graph.Node("Cast", new[] { identity }, OnnxGraph.IntAttribute("to", 1)) });

            /// <summary>
            /// [nodes, 1] of 1 / sqrt(d) with d the row sums of N + I
            /// </summary>
            public string InverseRootDegrees => inverseRootDegrees ??=
                graph.Node("Reciprocal", new[] { graph.Node("Sqrt", new[] { graph.Node("Add", new[] { NeighbourCounts, graph.Scalar(1f) }) }) });

            /// <summary>
            /// Where node i attends to node j: itself and the nodes it receives from
            /// </summary>
            public string Attended => attended ??= graph.Node("Or", new[] { incomingMask, identity });
        }
    }
}
