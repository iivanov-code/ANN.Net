using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Onnx;

namespace ANN.Net
{
    /// <summary>
    /// An ONNX model loaded by <see cref="OnnxImporter"/>, which runs its graph without other libraries: the operators of
    /// <see cref="OnnxImporter.SupportedOperators"/>, including the recurrent LSTM, GRU and RNN, the control flow of If,
    /// Loop and Scan (whose subgraphs read the values of the graphs around them) and convolutions and pools of any number
    /// of spatial axes. A model with one float input of shape [batch, ...] and one output is also an
    /// <see cref="ICompactNetwork"/>, so it can stand where compact networks do. It keeps no state between runs, so one
    /// model can serve several threads at once
    /// </summary>
    public sealed class OnnxModel : ICompactNetwork
    {
        private readonly OnnxGraphDefinition graph;
        private readonly OnnxGraphRunner runner;
        private int outputCount = -1;

        internal OnnxModel(OnnxGraphDefinition graph)
        {
            this.graph = graph;
            string[] unsupported = OnnxGraphRunner.AllNodes(graph)
                                                  .Where(x => !(x.Domain is "" or "ai.onnx") || !OnnxOperators.IsSupported(x.OpType))
                                                  .Select(x => x.Domain is "" or "ai.onnx" ? x.OpType : $"{x.Domain}.{x.OpType}")
                                                  .Distinct()
                                                  .ToArray();
            if (unsupported.Length > 0) throw new NotSupportedException($"The model uses ONNX operators that are not supported: {string.Join(", ", unsupported)}");
            if (graph.OpsetVersion < 9 && OnnxGraphRunner.AllNodes(graph).Any(x => x.OpType == "Scan"))
                throw new NotSupportedException("Scan of operator sets before 9, with a batch axis and sequence lengths, is not supported");

            // constants and what only depends on them are computed once
            this.runner = new OnnxGraphRunner(graph);
        }

        /// <summary>
        /// The nodes left to run once constants are folded, in order
        /// </summary>
        internal IReadOnlyList<OnnxNode> RuntimeNodes => this.runner.Nodes;

        /// <summary>
        /// Initializers and the values computed only from them
        /// </summary>
        internal IReadOnlyDictionary<string, OnnxTensor> Constants => this.runner.Constants;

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

            var arguments = new OnnxTensor[this.graph.Inputs.Count];
            for (int i = 0; i < arguments.Length; i++)
            {
                OnnxValueInfo info = this.graph.Inputs[i];
                if (!inputs.TryGetValue(info.Name, out OnnxTensor tensor)) throw new ArgumentException($"The model needs the input {info.Name}", nameof(inputs));
                Check(info, tensor);
                arguments[i] = tensor;
            }

            OnnxTensor[] outputs = this.runner.Run(arguments, null);
            var results = new Dictionary<string, OnnxTensor>(StringComparer.Ordinal);
            for (int i = 0; i < outputs.Length; i++) results[this.graph.Outputs[i].Name] = outputs[i];
            return results;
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
