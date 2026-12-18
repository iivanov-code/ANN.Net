using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Compact;
using ANN.Net.Onnx;
using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// Names used in an exported ONNX model
    /// </summary>
    public sealed class OnnxExportOptions
    {
        /// <summary>
        /// Name of the float input tensor of shape [batch, inputs]
        /// </summary>
        public string InputName { get; set; } = "input";

        /// <summary>
        /// Name of the float output tensor of shape [batch, outputs]
        /// </summary>
        public string OutputName { get; set; } = "output";

        public string GraphName { get; set; } = "ann_net";

        /// <summary>
        /// Name of the second input of a graph neural network: the float adjacency matrix [nodes, nodes]; see
        /// <see cref="OnnxExporter.ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/>
        /// </summary>
        public string AdjacencyName { get; set; } = "adjacency";

        /// <summary>
        /// Number format of the weight matrices in the file: float16 weights are cast to float, int8 weights are
        /// dequantized with one scale per neuron or filter. Graph and layered networks then compute what the compact
        /// network of the same precision computes; convolutional networks quantize the weights before batch
        /// normalization, which compact networks fold into them first, so the two differ by a little rounding
        /// </summary>
        public WeightPrecision WeightPrecision { get; set; } = WeightPrecision.Single;
    }

    /// <summary>
    /// Exports networks to ONNX (opset 13), so they can run in ONNX Runtime and other ONNX tools.
    /// The exported model computes the same values as <see cref="INetwork.Propagate"/>, including input
    /// normalization and the output soft-max of the network. Supports the networks of <c>NetworkFactory.BuildFFN</c>
    /// and <c>NetworkFactory.BuildGraph</c> without recurrent connections, of <c>NetworkFactory.BuildConvolutional</c>, and nested networks and
    /// mixtures of experts whose node, gate and expert networks are among these (inlined in one graph). Recurrent and graph neural networks
    /// have entry points of their own: <see cref="ExportRecurrent(IRecurrentNetwork, OnnxExportOptions)"/> and
    /// <see cref="ExportGraphNeural(IGraphNeuralNetwork, OnnxExportOptions)"/>. Training settings (optimizers, learning
    /// rates, loss) are not part of ONNX; use <see cref="NetworkSerializer"/> to save a network for further training
    /// </summary>
    public static partial class OnnxExporter
    {
        public const string FileExtension = "onnx";

        /// <summary>
        /// Encodes a transformer of <c>NetworkFactory.BuildTransformer</c> as an ONNX model (opset 17) that computes what
        /// its <see cref="ISequenceNetwork.Propagate"/> computes when it is not training (no dropout). The input
        /// <see cref="OnnxSequenceExportOptions.InputName"/> ("input") is a float tensor [batch, sequence, InputDimension]
        /// and the output <see cref="OnnxSequenceExportOptions.OutputName"/> ("output") a float tensor
        /// [batch, sequence, OutputDimension], the soft-max of every position for a soft-max network. The batch size and
        /// the sequence length (1 to MaxSequenceLength) are open; every sequence of a batch has the same length. Every
        /// attention setting exports: grouped-query and multi-query attention, sinusoidal, rotary, ALiBi and relative (T5)
        /// positions, causal masks, sliding windows, BigBird sparse patterns, latent attention with or without its rotary
        /// part, and the standard, memory-efficient and linear algorithms; with layer or RMS normalization and matrix,
        /// gated, neuron-graph or mixture-of-experts feed-forward layers. Masks passed to
        /// <see cref="IMaskedSequenceNetwork.Propagate(Quad[][], AttentionMask)"/> are not part of the model; set
        /// <see cref="OnnxSequenceExportOptions.AttentionMaskName"/> for an input that takes their place
        /// </summary>
        /// <remarks>A recurrent network is exported as <see cref="ExportRecurrent(IRecurrentNetwork, OnnxExportOptions)"/>
        /// exports it, with the names, graph name and weight precision of <paramref name="options"/></remarks>
        /// <exception cref="NotSupportedException">The network is neither a transformer nor a recurrent network of ANN.Net,
        /// it has linear attention and the options ask for a mask input, or it is recurrent and the options ask for a mask
        /// input</exception>
        public static byte[] Export(ISequenceNetwork network, OnnxSequenceExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            FineTuning.FineTuningGuard.RequireNoAdapters(network);
            options ??= new OnnxSequenceExportOptions();
            if (network is IRecurrentNetwork recurrent)
            {
                if (options.AttentionMaskName != null)
                    throw new NotSupportedException("Recurrent networks take no attention mask, so their models cannot have a mask input");

                return ExportRecurrent(recurrent, new OnnxExportOptions
                {
                    InputName = options.InputName, OutputName = options.OutputName, GraphName = options.GraphName, WeightPrecision = options.WeightPrecision
                });
            }

            if (network is not Transformers.TransformerNetwork transformer)
                throw new NotSupportedException($"A {network.GetType().Name} cannot be exported to ONNX as a transformer");

            return TransformerOnnxBuilder.Build(transformer, options);
        }

        public static void Export(ISequenceNetwork network, string filePath, OnnxSequenceExportOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);
            File.WriteAllBytes(filePath, Export(network, options));
        }

        public static void Export(ISequenceNetwork network, Stream stream, OnnxSequenceExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(stream);
            stream.Write(Export(network, options));
        }

        /// <summary>
        /// Encodes an encoder-decoder transformer of <c>NetworkFactory.BuildEncoderDecoder</c> as an ONNX model (opset
        /// 17) that computes what its <see cref="IEncoderDecoderNetwork.Propagate"/> computes when it is not training.
        /// The inputs are <see cref="OnnxSequenceExportOptions.SourceName"/> ("source"), a float tensor
        /// [batch, source sequence, SourceDimension], and <see cref="OnnxSequenceExportOptions.DecoderInputName"/>
        /// ("decoder_input"), a float tensor [batch, target sequence, DecoderInputDimension]; the output
        /// <see cref="OnnxSequenceExportOptions.OutputName"/> ("output") is a float tensor
        /// [batch, target sequence, OutputDimension]. The batch size and both lengths (up to MaxSourceLength and
        /// MaxTargetLength) are open. The attention settings export as for a transformer; the decoder's self-attention is
        /// causal and its cross-attention sees the whole encoded source
        /// </summary>
        public static byte[] Export(IEncoderDecoderNetwork network, OnnxSequenceExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            FineTuning.FineTuningGuard.RequireNoAdapters(network);
            if (network is not Transformers.EncoderDecoderNetwork encoderDecoder)
                throw new NotSupportedException($"A {network.GetType().Name} cannot be exported to ONNX as an encoder-decoder transformer");

            return TransformerOnnxBuilder.Build(encoderDecoder, options ?? new OnnxSequenceExportOptions());
        }

        public static void Export(IEncoderDecoderNetwork network, string filePath, OnnxSequenceExportOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);
            File.WriteAllBytes(filePath, Export(network, options));
        }

        public static void Export(IEncoderDecoderNetwork network, Stream stream, OnnxSequenceExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(stream);
            stream.Write(Export(network, options));
        }


        public static void Export(INetwork network, string filePath, OnnxExportOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            byte[] model = Export(network, options);
            File.WriteAllBytes(filePath, model);
        }

        public static void Export(INetwork network, Stream stream, OnnxExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(stream);

            stream.Write(Export(network, options));
        }

        /// <summary>
        /// Encodes the network as an ONNX model
        /// </summary>
        public static byte[] Export(INetwork network, OnnxExportOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            FineTuning.FineTuningGuard.RequireNoAdapters(network);
            options ??= new OnnxExportOptions();

            if (network is Convolutional.ConvolutionalNetwork convolutional)
                return new ConvolutionalOnnxBuilder(convolutional, options).Build();

            if (network is Nested.NestedNetwork or Experts.MixtureOfExpertsNetwork)
                return OnnxVectorNetworks.Build((IVectorNetwork)network, options);

            if (network is Boltzmann.RestrictedBoltzmannMachine)
                throw new NotSupportedException("Boltzmann machines cannot be exported to ONNX");

            if (network is Hopfield.HopfieldNetwork or Hopfield.ModernHopfieldNetwork or Hopfield.HopfieldLayer)
                throw new NotSupportedException("Hopfield networks cannot be exported to ONNX");

            if (network is Maps.SelfOrganizingMap)
                throw new NotSupportedException("Self-organizing maps cannot be exported to ONNX");

            if (network is Matrix.MatrixNetwork matrix)
                return new Builder(GraphPlan.Create(matrix), "Exported from an ANN.Net matrix network", options).Build();

            NetworkDocument document = NetworkSerializer.ToDocument(network);
            return new Builder(GraphPlan.Create(document), $"Exported from an ANN.Net {document.Kind} network", options).Build();
        }

        /// <summary>
        /// ONNX operators of a <see cref="GraphPlan"/>: every level gathers the columns of its groups, multiplies them by
        /// the group weights, adds the biases, activates and appends the results to the [batch, columns] tensor
        /// </summary>
        internal sealed class Builder
        {
            private readonly GraphPlan plan;
            private readonly string description;
            private readonly OnnxExportOptions options;
            private readonly OnnxGraph graph;
            private string input;
            private string zeroColumn;

            public Builder(GraphPlan plan, string description, OnnxExportOptions options)
                : this(plan, options, new OnnxGraph())
            {
                this.description = description;
            }

            /// <summary>
            /// A builder that adds the operators of the network to <paramref name="graph"/>, for a network inside another one
            /// </summary>
            public Builder(GraphPlan plan, OnnxExportOptions options, OnnxGraph graph)
            {
                this.plan = plan;
                this.options = options;
                this.graph = graph;
            }

            public byte[] Build()
            {
                graph.Node("Identity", new[] { Emit(options.InputName) }, output: options.OutputName);
                return graph.ToModel(options.GraphName, options.InputName, plan.InputCount, options.OutputName, plan.OutputColumns.Length, description);
            }

            /// <summary>
            /// Adds the operators that compute the network's [batch, outputs] from <paramref name="value"/>, its [batch, inputs]; returns the outputs
            /// </summary>
            public string Emit(string value)
            {
                input = value;
                string values = Inputs();

                foreach (IReadOnlyList<GraphPlan.NeuronGroup> level in plan.Levels)
                {
                    var parts = new List<string> { values };
                    foreach (GraphPlan.NeuronGroup group in level)
                    {
                        parts.Add(OnnxActivations.Apply(graph, WeightedSum(values, group), group.Activation));
                    }

                    values = Concat(parts);
                }

                return Outputs(values);
            }

            /// <summary>
            /// Input values, normalized and activated like the input neurons do
            /// </summary>
            private string Inputs()
            {
                string x = input;

                if (plan.InputMinimum != null)
                {
                    x = graph.Node("Sub", new[] { x, graph.FloatTensor("input_min", plan.InputMinimum, plan.InputCount) });
                    x = graph.Node("Div", new[] { x, graph.FloatTensor("input_range", plan.InputRange, plan.InputCount) });
                }

                if (plan.InputGroups.Count == 0) return x;

                return Concat(plan.InputGroups.Select(g => OnnxActivations.Apply(graph, Gather(x, g.Positions), g.Activation)).ToList());
            }

            private string Outputs(string values)
            {
                int[] columns = plan.OutputColumns;
                if (columns.Contains(-1))
                {
                    values = Concat(new List<string> { values, ZeroColumn() });
                    columns = columns.Select(x => x < 0 ? plan.Width : x).ToArray();
                }

                string output = Gather(values, columns);

                if (plan.Exponential)
                {
                    output = graph.Node("Softmax", new[] { output }, OnnxGraph.IntAttribute("axis", 1));
                }
                else if (plan.DivideBySum)
                {
                    // ANN.Net divides every output by the sum of all outputs
                    float[] ones = Enumerable.Repeat(1f, columns.Length).ToArray();
                    string sum = graph.Node("MatMul", new[] { output, graph.FloatTensor("ones", ones, ones.Length, 1) });
                    output = graph.Node("Div", new[] { output, sum });
                }

                return output;
            }

            private string WeightedSum(string values, GraphPlan.NeuronGroup group)
            {
                string sum = group.Sources.Length > 0
                    ? graph.Node("MatMul", new[] { Gather(values, group.Sources), graph.WeightTensor("weights", group.Weights, options.WeightPrecision, 1, group.Sources.Length, group.Count) })
                    : ZeroColumn(); // fed only by bias neurons; broadcasts to [batch, neurons] below

                if (group.Sources.Length == 0 || group.Bias.Any(b => b != 0))
                {
                    sum = graph.Node("Add", new[] { sum, graph.FloatTensor("bias", group.Bias, group.Count) });
                }

                return sum;
            }

            private string Gather(string values, int[] columns)
            {
                return graph.Node("Gather", new[] { values, graph.Int64Tensor("columns", columns.Select(x => (long)x).ToArray(), columns.Length) }, OnnxGraph.IntAttribute("axis", 1));
            }

            private string Concat(List<string> parts)
            {
                return parts.Count == 1 ? parts[0] : graph.Node("Concat", parts.ToArray(), OnnxGraph.IntAttribute("axis", 1));
            }

            /// <summary>
            /// [batch, 1] tensor of zeros
            /// </summary>
            private string ZeroColumn()
            {
                if (zeroColumn != null) return zeroColumn;

                string shape = graph.Node("Shape", new[] { input });
                string batch = graph.Node("Gather", new[] { shape, graph.Int64Tensor("batch_index", new[] { 0L }, 1) }, OnnxGraph.IntAttribute("axis", 0));
                string columnShape = graph.Node("Concat", new[] { batch, graph.Int64Tensor("one", new[] { 1L }, 1) }, OnnxGraph.IntAttribute("axis", 0));
                zeroColumn = graph.Node("ConstantOfShape", new[] { columnShape }, OnnxGraph.FloatTensorAttribute("value", 0f));
                return zeroColumn;
            }
        }
    }
}
