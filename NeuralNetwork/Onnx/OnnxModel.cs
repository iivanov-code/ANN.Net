using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Onnx;

namespace ANN.Net
{
    /// <summary>
    /// An ONNX model loaded by <see cref="OnnxImporter"/>, which runs its graph without other libraries. A model with one
    /// float input of shape [batch, ...] and one output is also an <see cref="ICompactNetwork"/>, so it can stand where
    /// compact networks do. It keeps no state between runs, so one model can serve several threads at once
    /// </summary>
    public sealed class OnnxModel : ICompactNetwork
    {
        private readonly OnnxGraphDefinition graph;
        private readonly Dictionary<string, OnnxTensor> constants;
        private readonly List<OnnxNode> nodes;
        private readonly Dictionary<string, int> lastUse;
        private int outputCount = -1;

        internal OnnxModel(OnnxGraphDefinition graph)
        {
            this.graph = graph;
            // recurrent operators load for OnnxImporter.ToRecurrentNetwork even where the interpreter does not run them
            string[] unsupported = graph.Nodes.Where(x => !(x.Domain is "" or "ai.onnx") || !(OnnxOperators.IsSupported(x.OpType) || OnnxRecurrentConverter.Converts(x.OpType)))
                                               .Select(x => x.Domain is "" or "ai.onnx" ? x.OpType : $"{x.Domain}.{x.OpType}")
                                               .Distinct()
                                               .ToArray();
            if (unsupported.Length > 0) throw new NotSupportedException($"The model uses ONNX operators that are not supported: {string.Join(", ", unsupported)}");
            if (graph.Nodes.Any(x => x.Attributes.Values.Any(a => a.HasGraph)))
                throw new NotSupportedException("Operators with subgraphs (If, Loop, Scan) are not supported");

            // constants and what only depends on them are computed once
            this.constants = new Dictionary<string, OnnxTensor>(graph.Initializers, StringComparer.Ordinal);
            this.nodes = new List<OnnxNode>();
            foreach (OnnxNode node in graph.Nodes)
            {
                if (node.OpType != "Dropout" && node.Inputs.All(x => x.Length == 0 || this.constants.ContainsKey(x)))
                {
                    OnnxTensor[] outputs = OnnxOperators.Run(node, node.Inputs.Select(x => x.Length == 0 ? null : this.constants[x]).ToArray(), graph.OpsetVersion);
                    for (int i = 0; i < node.Outputs.Count && i < outputs.Length; i++) this.constants[node.Outputs[i]] = outputs[i];
                }
                else
                {
                    this.nodes.Add(node);
                }
            }

            this.lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int n = 0; n < this.nodes.Count; n++)
            {
                foreach (string input in this.nodes[n].Inputs) this.lastUse[input] = n;
            }

            foreach (OnnxValueInfo output in graph.Outputs) this.lastUse[output.Name] = int.MaxValue;
        }

        /// <summary>
        /// The nodes left to run once constants are folded, in order
        /// </summary>
        internal IReadOnlyList<OnnxNode> RuntimeNodes => this.nodes;

        /// <summary>
        /// Initializers and the values computed only from them
        /// </summary>
        internal IReadOnlyDictionary<string, OnnxTensor> Constants => this.constants;

        public IReadOnlyList<OnnxValueInfo> Inputs => this.graph.Inputs;

        public IReadOnlyList<OnnxValueInfo> Outputs => this.graph.Outputs;

        /// <summary>
        /// Version of the default ONNX operator set the model was written for
        /// </summary>
        public long OpsetVersion => this.graph.OpsetVersion;

        public string ProducerName => this.graph.ProducerName;

        /// <summary>
        /// The operators of the graph, each once
        /// </summary>
        public IReadOnlyList<string> Operators => this.graph.Nodes.Select(x => x.OpType).Distinct().ToList();

        /// <summary>
        /// Runs the graph on the named inputs and returns every output of the model by name
        /// </summary>
        public IReadOnlyDictionary<string, OnnxTensor> Run(IReadOnlyDictionary<string, OnnxTensor> inputs)
        {
            ArgumentNullException.ThrowIfNull(inputs);

            var values = new Dictionary<string, OnnxTensor>(this.constants, StringComparer.Ordinal);
            foreach (OnnxValueInfo info in this.graph.Inputs)
            {
                if (!inputs.TryGetValue(info.Name, out OnnxTensor tensor)) throw new ArgumentException($"The model needs the input {info.Name}", nameof(inputs));
                Check(info, tensor);
                values[info.Name] = tensor;
            }

            for (int n = 0; n < this.nodes.Count; n++)
            {
                OnnxNode node = this.nodes[n];
                var arguments = new OnnxTensor[node.Inputs.Count];
                for (int i = 0; i < arguments.Length; i++)
                {
                    string name = node.Inputs[i];
                    if (name.Length == 0) continue;
                    if (!values.TryGetValue(name, out arguments[i])) throw new InvalidOperationException($"The node {node.Name} ({node.OpType}) reads {name}, which nothing computes");
                }

                OnnxTensor[] outputs;
                try
                {
                    outputs = OnnxOperators.Run(node, arguments, this.graph.OpsetVersion);
                }
                catch (Exception exception) when (exception is InvalidOperationException or IndexOutOfRangeException or ArgumentException)
                {
                    throw new InvalidOperationException($"The node {node.Name} ({node.OpType}) failed: {exception.Message}", exception);
                }

                for (int i = 0; i < node.Outputs.Count && i < outputs.Length; i++)
                {
                    if (node.Outputs[i].Length > 0) values[node.Outputs[i]] = outputs[i];
                }

                // values no later node reads are dropped, so large intermediate tensors do not pile up
                foreach (string input in node.Inputs)
                {
                    if (this.lastUse.TryGetValue(input, out int last) && last == n && !this.constants.ContainsKey(input)) values.Remove(input);
                }
            }

            return this.graph.Outputs.ToDictionary(x => x.Name, x => values.TryGetValue(x.Name, out OnnxTensor value)
                ? value
                : throw new InvalidOperationException($"Nothing computes the output {x.Name}"));
        }

        /// <summary>
        /// Runs a model with one input and returns its first output
        /// </summary>
        public OnnxTensor Run(OnnxTensor input)
        {
            if (this.graph.Inputs.Count != 1) throw new InvalidOperationException($"The model has {this.graph.Inputs.Count} inputs; pass them by name");
            return this.Run(new Dictionary<string, OnnxTensor> { [this.graph.Inputs[0].Name] = input })[this.graph.Outputs[0].Name];
        }

        public int InputCount => this.FeatureDimensions().Aggregate(1, (a, b) => a * b);

        public int OutputCount
        {
            get
            {
                if (this.outputCount >= 0) return this.outputCount;

                IReadOnlyList<int> dimensions = this.Single(this.graph.Outputs, "output").Dimensions;
                this.outputCount = dimensions != null && dimensions.Count > 1 && dimensions.Skip(1).All(x => x > 0)
                    ? dimensions.Skip(1).Aggregate(1, (a, b) => a * b)
                    : this.PropagateBatch(new[] { new float[this.InputCount] })[0].Length;
                return this.outputCount;
            }
        }

        public long ParameterCount => this.graph.Initializers.Values.Where(x => x.IsFloat).Sum(x => (long)x.Length);

        public WeightPrecision Precision => WeightPrecision.Single;

        public long SizeInBytes => this.graph.Initializers.Values.Sum(x => x.IsFloat ? 4L * x.Length : 8L * x.Length);

        public Quad[] Propagate(params Quad[] values)
        {
            ArgumentNullException.ThrowIfNull(values);
            float[] output = this.PropagateBatch(new[] { values.Select(x => (float)x).ToArray() })[0];
            return output.Select(x => (Quad)x).ToArray();
        }

        public void Propagate(ReadOnlySpan<float> inputs, Span<float> outputs)
        {
            float[] output = this.PropagateBatch(new[] { inputs.ToArray() })[0];
            if (outputs.Length != output.Length) throw new ArgumentException($"Expected {output.Length} outputs but found {outputs.Length}", nameof(outputs));
            output.CopyTo(outputs);
        }

        /// <summary>
        /// Runs all samples as one batch along the first dimension of the input
        /// </summary>
        public float[][] PropagateBatch(IReadOnlyList<float[]> inputs)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            int[] features = this.FeatureDimensions();
            int width = features.Aggregate(1, (a, b) => a * b);
            var data = new float[inputs.Count * width];
            for (int i = 0; i < inputs.Count; i++)
            {
                if (inputs[i] == null || inputs[i].Length != width) throw new ArgumentException($"Every sample needs {width} inputs", nameof(inputs));
                inputs[i].CopyTo(data, i * width);
            }

            OnnxTensor output = this.Run(new OnnxTensor(data, new[] { inputs.Count }.Concat(features).ToArray()));
            float[] values = output.ToFloats();
            if (inputs.Count == 0) return Array.Empty<float[]>();
            int outputWidth = values.Length / inputs.Count;
            return Enumerable.Range(0, inputs.Count).Select(i => values.AsSpan(i * outputWidth, outputWidth).ToArray()).ToArray();
        }

        /// <summary>
        /// The dimensions of one sample of the only input: all but the first (the batch)
        /// </summary>
        private int[] FeatureDimensions()
        {
            OnnxValueInfo input = this.Single(this.graph.Inputs, "input");
            if (!input.IsFloat) throw new NotSupportedException("The input of the model does not hold floats");
            if (input.Dimensions == null || input.Dimensions.Count < 2 || input.Dimensions.Skip(1).Any(x => x < 1))
                throw new NotSupportedException("A model used as a compact network needs an input of shape [batch, ...] with fixed sample dimensions");
            return input.Dimensions.Skip(1).ToArray();
        }

        private OnnxValueInfo Single(List<OnnxValueInfo> values, string what)
        {
            if (values.Count != 1) throw new NotSupportedException($"A model used as a compact network needs one {what}, not {values.Count}");
            return values[0];
        }

        private static void Check(OnnxValueInfo info, OnnxTensor tensor)
        {
            ArgumentNullException.ThrowIfNull(tensor);
            if (info.Dimensions == null) return;
            if (info.Dimensions.Count != tensor.Rank)
                throw new ArgumentException($"The input {info.Name} has {info.Dimensions.Count} dimensions, not {tensor.Rank}");
            for (int d = 0; d < tensor.Rank; d++)
            {
                if (info.Dimensions[d] >= 0 && info.Dimensions[d] != tensor.Shape[d])
                    throw new ArgumentException($"Dimension {d} of the input {info.Name} must be {info.Dimensions[d]}, not {tensor.Shape[d]}");
            }
        }
    }
}
