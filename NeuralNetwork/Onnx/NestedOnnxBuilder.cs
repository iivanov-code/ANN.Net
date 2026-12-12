using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
using ANN.Net.Serialization;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX operators of the vector networks that can be inside other networks: each one reads a [batch, inputs] value
    /// of the graph it is added to and gives a [batch, outputs] value
    /// </summary>
    internal static class OnnxVectorNetworks
    {
        /// <summary>
        /// A model with the float input [batch, <see cref="IVectorNetwork.InputSize"/>] and the float output
        /// [batch, <see cref="IVectorNetwork.OutputSize"/>]
        /// </summary>
        public static byte[] Build(IVectorNetwork network, OnnxExportOptions options)
        {
            var graph = new OnnxGraph();
            string output = Emit(graph, network, options.InputName, options);
            graph.Node("Identity", new[] { output }, output: options.OutputName);

            string kind = network is Experts.MixtureOfExpertsNetwork ? "mixture of experts" : "nested network";
            return graph.ToModel(options.GraphName, options.InputName, network.InputSize, options.OutputName, network.OutputSize, $"Exported from an ANN.Net {kind}");
        }

        /// <summary>
        /// Adds the operators of <paramref name="network"/> to <paramref name="graph"/>; <paramref name="input"/> is its
        /// [batch, inputs] value. Returns the [batch, outputs] value
        /// </summary>
        public static string Emit(OnnxGraph graph, IVectorNetwork network, string input, OnnxExportOptions options)
        {
            switch (network)
            {
                case Nested.NestedNetwork nested:
                    return NestedOnnxBuilder.Emit(graph, nested, input, options);

                case Experts.MixtureOfExpertsNetwork mixture:
                    return ExpertsOnnxBuilder.Emit(graph, mixture, input, options);

                case Nested.LatentSampler sampler:
                    // inference takes the mean of the latent distribution, as Reconstruct does, so the model needs no random numbers
                    return graph.Node("Slice", new[] { input, graph.Int64s("starts", 0), graph.Int64s("ends", sampler.LatentSize), graph.Int64s("axes", 1) });

                case Convolutional.ConvolutionalNetwork convolutional:
                    return new ConvolutionalOnnxBuilder(convolutional, options, graph).Emit(input);

                case Matrix.MatrixNetwork matrix:
                    return new OnnxExporter.Builder(GraphPlan.Create(matrix), options, graph).Emit(input);

                case Nested.SequenceVectorNetwork:
                    throw new NotSupportedException("A transformer inside a network cannot be exported to ONNX");

                case Boltzmann.RestrictedBoltzmannMachine:
                    throw new NotSupportedException("A Boltzmann machine cannot be exported to ONNX");

                case Hopfield.HopfieldLayer:
                    throw new NotSupportedException("A Hopfield layer cannot be exported to ONNX");

                case INetwork other:
                    NetworkDocument document = NetworkSerializer.ToDocument(other);
                    if (document.Kind is not (NetworkKind.Layered or NetworkKind.Graph))
                        throw new NotSupportedException($"A {document.Kind} network inside a network cannot be exported to ONNX");
                    return new OnnxExporter.Builder(GraphPlan.Create(document), options, graph).Emit(input);

                default:
                    throw new NotSupportedException($"A {network?.GetType().Name ?? "null"} cannot be exported to ONNX");
            }
        }
    }

    /// <summary>
    /// ONNX operators of a nested network: the subgraph of every node network is inlined in dependency order and reads
    /// its input nodes concatenated (Concat) or summed (Add) along the features; the outputs are the output nodes
    /// concatenated. Every node network must be exportable on its own (matrix, layered, graph, KAN, convolutional,
    /// nested, mixture of experts) or be the latent sampler of a variational autoencoder, which gives the mean
    /// </summary>
    internal static class NestedOnnxBuilder
    {
        public static string Emit(OnnxGraph graph, Nested.NestedNetwork network, string input, OnnxExportOptions options)
        {
            var values = new Dictionary<uint, string> { [NestedNetworkSettings.InputNode] = input };
            foreach (var (id, node, inputs, combination) in network.NodeList)
            {
                string[] sources = inputs.Select(x => values[x]).ToArray();
                string x = sources.Length == 1 ? sources[0]
                    : combination == NodeCombination.Sum ? sources.Skip(1).Aggregate(sources[0], (sum, value) => graph.Node("Add", new[] { sum, value }))
                    : graph.Node("Concat", sources, OnnxGraph.IntAttribute("axis", 1));

                try
                {
                    values[id] = OnnxVectorNetworks.Emit(graph, node, x, options);
                }
                catch (NotSupportedException exception)
                {
                    throw new NotSupportedException($"Node {id} of the nested network cannot be exported: {exception.Message}", exception);
                }
            }

            string[] outputs = network.OutputIds.Select(x => values[x]).ToArray();
            return outputs.Length == 1 ? outputs[0] : graph.Node("Concat", outputs, OnnxGraph.IntAttribute("axis", 1));
        }
    }
}
