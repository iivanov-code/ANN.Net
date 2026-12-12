using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// The values a graph sees while it runs: its own, then those of the graphs around it (a subgraph of If, Loop or Scan
    /// reads the values of its enclosing graphs by name)
    /// </summary>
    internal sealed class OnnxScope
    {
        private readonly Dictionary<string, OnnxTensor> values;
        private readonly OnnxScope outer;

        public OnnxScope(Dictionary<string, OnnxTensor> values, OnnxScope outer)
        {
            this.values = values;
            this.outer = outer;
        }

        public bool TryGetValue(string name, out OnnxTensor value)
        {
            for (OnnxScope scope = this; scope != null; scope = scope.outer)
            {
                if (scope.values.TryGetValue(name, out value)) return true;
            }

            value = null;
            return false;
        }
    }

    /// <summary>
    /// Runs one graph of a model: the main graph, or a subgraph of If, Loop or Scan. Constants and what only depends on
    /// them are computed once; values are dropped once no later node reads them
    /// </summary>
    internal sealed partial class OnnxGraphRunner
    {
        private readonly OnnxGraphDefinition graph;
        private readonly Dictionary<string, OnnxTensor> constants;
        private readonly List<OnnxNode> nodes = new List<OnnxNode>();
        private readonly Dictionary<string, int> lastUse = new Dictionary<string, int>(StringComparer.Ordinal);
        private readonly Dictionary<OnnxGraphDefinition, OnnxGraphRunner> subgraphs = new Dictionary<OnnxGraphDefinition, OnnxGraphRunner>();
        private readonly Dictionary<OnnxNode, string[]> implicitInputs = new Dictionary<OnnxNode, string[]>();

        public OnnxGraphRunner(OnnxGraphDefinition graph)
        {
            this.graph = graph;
            var defined = new HashSet<string>(graph.Inputs.Select(x => x.Name).Concat(graph.Initializers.Keys).Concat(graph.Nodes.SelectMany(x => x.Outputs)), StringComparer.Ordinal);
            var outer = new HashSet<string>(StringComparer.Ordinal);
            foreach (OnnxNode node in graph.Nodes)
            {
                // the names the subgraphs of a node read from outside are inputs of the node too
                var reads = new HashSet<string>(StringComparer.Ordinal);
                foreach (OnnxGraphDefinition subgraph in Subgraphs(node))
                {
                    var runner = new OnnxGraphRunner(subgraph);
                    this.subgraphs[subgraph] = runner;
                    reads.UnionWith(runner.OuterNames);
                }

                if (reads.Count > 0) this.implicitInputs[node] = reads.ToArray();
                outer.UnionWith(node.Inputs.Concat(reads).Where(x => x.Length > 0 && !defined.Contains(x)));
            }

            // a subgraph may also return a value of the graphs around it as it is
            outer.UnionWith(graph.Outputs.Select(x => x.Name).Where(x => !defined.Contains(x)));
            this.OuterNames = outer;

            this.constants = new Dictionary<string, OnnxTensor>(graph.Initializers, StringComparer.Ordinal);
            var scope = new OnnxScope(this.constants, null);
            foreach (OnnxNode node in graph.Nodes)
            {
                if (node.OpType != "Dropout" && this.Reads(node).All(x => x.Length == 0 || this.constants.ContainsKey(x)))
                {
                    OnnxTensor[] outputs = this.RunNode(node, node.Inputs.Select(x => x.Length == 0 ? null : this.constants[x]).ToArray(), scope);
                    for (int i = 0; i < node.Outputs.Count && i < outputs.Length; i++)
                    {
                        if (node.Outputs[i].Length > 0) this.constants[node.Outputs[i]] = outputs[i];
                    }
                }
                else
                {
                    this.nodes.Add(node);
                }
            }

            for (int n = 0; n < this.nodes.Count; n++)
            {
                foreach (string input in this.Reads(this.nodes[n])) this.lastUse[input] = n;
            }

            foreach (OnnxValueInfo output in graph.Outputs) this.lastUse[output.Name] = int.MaxValue;
        }

        /// <summary>
        /// The names the graph and its subgraphs read from the graphs around it
        /// </summary>
        public IReadOnlyCollection<string> OuterNames { get; }

        public OnnxGraphDefinition Graph => this.graph;

        /// <summary>
        /// The nodes left to run once constants are folded, in order
        /// </summary>
        public IReadOnlyList<OnnxNode> Nodes => this.nodes;

        /// <summary>
        /// Initializers and the values computed only from them
        /// </summary>
        public IReadOnlyDictionary<string, OnnxTensor> Constants => this.constants;

        public long Opset => this.graph.OpsetVersion;

        /// <summary>
        /// The subgraphs of a node: the branches of If, the bodies of Loop and Scan
        /// </summary>
        public static IEnumerable<OnnxGraphDefinition> Subgraphs(OnnxNode node) =>
            node.Attributes.Values.SelectMany(a => a.Graph == null ? a.Graphs : a.Graphs.Prepend(a.Graph));

        /// <summary>
        /// The operators of a graph and of all its subgraphs, with their domains
        /// </summary>
        public static IEnumerable<OnnxNode> AllNodes(OnnxGraphDefinition graph) =>
            graph.Nodes.SelectMany(node => Subgraphs(node).SelectMany(AllNodes).Prepend(node));

        /// <summary>
        /// Runs the graph on its inputs, in the order the graph lists them, and returns its outputs in order
        /// </summary>
        public OnnxTensor[] Run(IReadOnlyList<OnnxTensor> inputs, OnnxScope outer)
        {
            if (inputs.Count != this.graph.Inputs.Count)
                throw new InvalidOperationException($"The graph {this.graph.Name} takes {this.graph.Inputs.Count} inputs, not {inputs.Count}");

            var values = new Dictionary<string, OnnxTensor>(this.constants, StringComparer.Ordinal);
            for (int i = 0; i < inputs.Count; i++) values[this.graph.Inputs[i].Name] = inputs[i];
            var scope = new OnnxScope(values, outer);

            for (int n = 0; n < this.nodes.Count; n++)
            {
                OnnxNode node = this.nodes[n];
                var arguments = new OnnxTensor[node.Inputs.Count];
                for (int i = 0; i < arguments.Length; i++)
                {
                    string name = node.Inputs[i];
                    if (name.Length == 0) continue;
                    if (!scope.TryGetValue(name, out arguments[i])) throw new InvalidOperationException($"The node {node.Name} ({node.OpType}) reads {name}, which nothing computes");
                }

                OnnxTensor[] outputs;
                try
                {
                    outputs = this.RunNode(node, arguments, scope);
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
                foreach (string input in this.Reads(node))
                {
                    if (this.lastUse.TryGetValue(input, out int last) && last == n && !this.constants.ContainsKey(input)) values.Remove(input);
                }
            }

            return this.graph.Outputs.Select(x => scope.TryGetValue(x.Name, out OnnxTensor value)
                ? value
                : throw new InvalidOperationException($"Nothing computes the output {x.Name}")).ToArray();
        }

        /// <summary>
        /// The names a node reads: its inputs and what its subgraphs read from outside
        /// </summary>
        private IEnumerable<string> Reads(OnnxNode node) =>
            this.implicitInputs.TryGetValue(node, out string[] reads) ? node.Inputs.Concat(reads) : node.Inputs;

        private OnnxTensor[] RunNode(OnnxNode node, OnnxTensor[] inputs, OnnxScope scope)
        {
            switch (node.OpType)
            {
                case "If":
                    return this.If(node, inputs, scope);
                case "Loop":
                    return this.Loop(node, inputs, scope);
                case "Scan":
                    return this.Scan(node, inputs, scope);
                default:
                    return OnnxOperators.Run(node, inputs, this.graph.OpsetVersion);
            }
        }
    }
}
