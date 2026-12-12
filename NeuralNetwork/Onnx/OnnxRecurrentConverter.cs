using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Recurrent;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Turns imported ONNX LSTM, GRU and RNN layers, stacked with the Squeeze, Transpose and Reshape nodes PyTorch and
    /// tf2onnx put between them, and a linear output applied at every step into a trainable <see cref="RecurrentNetwork"/>.
    /// Every value is followed with the meaning of its axes (steps, batch, directions, features), so the glue between
    /// the layers is checked to keep every step's vector together. The network is built from settings and the weights
    /// are copied in with the gate order and layout of ANN.Net
    /// </summary>
    internal sealed class OnnxRecurrentConverter
    {
        private const string Target = "a recurrent network";

        private const int Steps = 0;
        private const int Batch = 1;
        private const int Directions = 2;
        private const int Features = 3;
        private const int Unit = 4;

        /// <summary>
        /// The first two axes of the input, until the first recurrent layer tells which one holds the steps
        /// </summary>
        private const int Pending = 10;

        private readonly OnnxModel model;
        private readonly OnnxConversion conversion;
        private readonly Dictionary<string, Sequence> sequences = new Dictionary<string, Sequence>(StringComparer.Ordinal);
        private readonly HashSet<string> zeros = new HashSet<string>(StringComparer.Ordinal);
        private readonly Dictionary<string, string> finalStates = new Dictionary<string, string>(StringComparer.Ordinal);
        private readonly List<Level> levels = new List<Level>();
        private readonly int[] bound = { -1, -1 };
        private readonly int inputSize;
        private float[] outputWeights;
        private float[] outputBias;
        private int outputs;

        private OnnxRecurrentConverter(OnnxModel model)
        {
            this.model = model;
            conversion = new OnnxConversion(model, Unsupported);
            if (model.Inputs.Count != 1 || model.Outputs.Count != 1)
                throw new NotSupportedException("Only models with one input and one output convert to recurrent networks");

            OnnxValueInfo input = model.Inputs[0];
            IReadOnlyList<int> dims = input.Dimensions;
            if (!input.IsFloat || dims == null || dims.Count != 3 || dims[2] < 1)
                throw new NotSupportedException("The input must be a float tensor of shape [steps, batch, features] or [batch, steps, features] with a fixed number of features");

            inputSize = dims[2];
            Dim Size(int axis) => dims[axis] > 0 ? Dim.Of(dims[axis]) : new Dim(-1, axis + 1);
            sequences[input.Name] = new Sequence(new[] { Pending, Pending + 1, Features }, new[] { Size(0), Size(1), Dim.Of(inputSize) }, Content.Input, 0, false);
        }

        private enum Content
        {
            /// <summary>
            /// The features of the input
            /// </summary>
            Input,

            /// <summary>
            /// The hidden vectors of a level of recurrent layers
            /// </summary>
            Hidden,

            /// <summary>
            /// The outputs of the output layer
            /// </summary>
            Output
        }

        /// <summary>
        /// Whether ONNX operators of the type convert to recurrent layers
        /// </summary>
        public static bool Converts(string opType) => opType is "LSTM" or "GRU" or "RNN";

        public static RecurrentNetwork Convert(OnnxModel model, OptimizerTypes optimizer, LossFunctionTypes? lossType)
        {
            return new OnnxRecurrentConverter(model).Build(optimizer, lossType);
        }

        private RecurrentNetwork Build(OptimizerTypes optimizer, LossFunctionTypes? lossType)
        {
            foreach (OnnxNode node in model.RuntimeNodes) Run(node);

            string name = model.Outputs[0].Name;
            if (finalStates.TryGetValue(name, out string state)) throw new NotSupportedException($"The output {name} is {state}; the network gives the output of every step");
            if (!sequences.TryGetValue(name, out Sequence output)) throw new NotSupportedException($"The output {name} is not computed from the input");
            if (levels.Count == 0) throw new NotSupportedException("The model has no LSTM, GRU or RNN layer");
            int[] roles = output.Roles.Select(Resolve).ToArray();
            if (roles[^1] != Features || !roles.Contains(Steps) || roles.Any(r => r is Directions or >= Pending))
                throw new NotSupportedException("The output must hold one vector per step, with the features last");

            Level last = levels[^1];
            int width = last.Hidden * last.DirectionCount;
            if (output.Content == Content.Hidden)
            {
                if (output.Level != levels.Count - 1) throw new NotSupportedException("The output must be the last recurrent layer or read from it");

                // a model that ends with its recurrent layers gets an output layer that passes the hidden vectors on
                outputs = width;
                outputWeights = new float[width * width];
                for (int i = 0; i < width; i++) outputWeights[(i * width) + i] = 1;
            }
            else if (output.Content != Content.Output)
            {
                throw new NotSupportedException("The output is not computed by the recurrent layers");
            }

            LossFunctionTypes loss = output.SoftMax ? LossFunctionTypes.CrossEntropy : LossFunctionTypes.Squared;
            if (lossType.HasValue && lossType.Value != loss)
            {
                throw new ArgumentException($"Recurrent networks train soft-max outputs with {LossFunctionTypes.CrossEntropy} and other outputs with {LossFunctionTypes.Squared}; "
                                          + $"this model {(output.SoftMax ? "ends" : "does not end")} with a soft-max, so its loss is {loss}, not {lossType.Value}", nameof(lossType));
            }

            bool peepholes = levels.Any(l => l.Peepholes.Any(p => p != null && p.Any(v => v != 0)));
            var settings = new RecurrentNetworkSettings
            {
                InputDimension = Small(inputSize, "input features"),
                HiddenDimension = Small(last.Hidden, "hidden size"),
                LayersCount = Small(levels.Count, "layers"),
                Direction = last.Direction,
                OutputDimension = Small(outputs, "outputs"),
                CellType = last.Cell == NeuronType.LSTM && peepholes ? NeuronType.LSTMPeepHole : last.Cell,
                GruResetAfter = last.ResetAfter,
                OutputApplySoftMax = output.SoftMax,
                OptimizerType = optimizer,
                InitializationType = WeightInitType.Xavier,
                Seed = 0
            };

            var network = new RecurrentNetwork(settings);
            int directions = last.DirectionCount;
            for (int l = 0; l < levels.Count; l++)
            {
                for (int d = 0; d < directions; d++) levels[l].Load(network.Layers[(l * directions) + d], d);
            }

            outputWeights.CopyTo(network.OutputWeights.Weights);
            if (outputBias != null) outputBias.CopyTo(network.OutputBiases.Weights);
            return network;
        }

        private static ushort Small(int value, string what)
        {
            if (value < 1 || value > ushort.MaxValue) throw new NotSupportedException($"The {what} ({value}) must be between 1 and {ushort.MaxValue}");
            return (ushort)value;
        }

        private int Resolve(int role) => role >= Pending && bound[role - Pending] >= 0 ? bound[role - Pending] : role;

        private void Run(OnnxNode node)
        {
            foreach (string input in node.Inputs)
            {
                if (finalStates.TryGetValue(input, out string state))
                    throw Unsupported(node, $"it reads {state}; only the outputs of every step convert, and the network gives them all");
            }

            if (node.OpType == "Shape")
            {
                conversion.SetShape(node, Value(node, node.Inputs[0]).Sizes);
                return;
            }

            if (node.OpType == "ConstantOfShape")
            {
                OnnxTensor value = node.Attributes.TryGetValue("value", out OnnxAttribute attribute) ? attribute.Tensor : null;
                if (value != null && Enumerable.Range(0, value.Length).Any(i => value[i] != 0)) throw Unsupported(node, "only zeros are supported as initial states");
                zeros.Add(node.Outputs[0]);
                return;
            }

            if (conversion.TryRunShapeNode(node)) return;

            string[] runtime = node.Inputs.Where(x => x.Length > 0 && !conversion.IsConstant(x) && !conversion.IsShape(x)).ToArray();
            if (node.Inputs.Count > 0 && runtime.All(zeros.Contains) && (node.OpType == "Concat" ? node.Inputs.All(Zero) : Zero(node.Inputs[0]))
                && node.OpType is "Slice" or "Gather" or "Squeeze" or "Unsqueeze" or "Reshape" or "Expand" or "Identity" or "Transpose" or "Concat" or "Cast" or "Tile")
            {
                // the zero initial states PyTorch builds for the batch size of the input
                zeros.Add(node.Outputs[0]);
                return;
            }

            if (runtime.Length == 0) throw Unsupported(node, "it reads no value of the network");
            switch (node.OpType)
            {
                case "LSTM":
                case "GRU":
                case "RNN":
                    Recurrent(node);
                    return;
                case "Identity":
                case "Dropout":
                    if (OnnxConversion.HasOutput(node, 1)) throw Unsupported(node, "the dropout mask is not supported");
                    sequences[node.Outputs[0]] = Operand(node);
                    return;
                case "Transpose":
                    Sequence x = Operand(node);
                    long[] permutation = OnnxConversion.Ints(node, "perm", Enumerable.Range(0, x.Rank).Reverse().Select(v => (long)v).ToArray());
                    if (permutation.Length != x.Rank || permutation.Distinct().Count() != x.Rank || permutation.Any(p => p < 0 || p >= x.Rank))
                        throw Unsupported(node, "the permutation does not fit the value");
                    sequences[node.Outputs[0]] = x with
                    {
                        Roles = permutation.Select(p => x.Roles[p]).ToArray(),
                        Sizes = permutation.Select(p => x.Sizes[p]).ToArray()
                    };
                    return;
                case "Squeeze":
                case "Unsqueeze":
                case "Reshape":
                case "Flatten":
                    sequences[node.Outputs[0]] = Reshape(node, Operand(node));
                    return;
                case "MatMul":
                case "Gemm":
                    OutputLayer(node, Operand(node));
                    return;
                case "Add":
                    AddBias(node);
                    return;
                case "Softmax":
                    SoftMax(node, Operand(node));
                    return;
                default:
                    throw Unsupported(node, Operand(node).Content == Content.Output
                        ? "the output layer of a recurrent network is linear, with an optional Softmax"
                        : "it is not part of a recurrent network");
            }
        }

        /// <summary>
        /// Whether the value is all zeros: a constant, or built from one for the batch size of the input
        /// </summary>
        private bool Zero(string name)
        {
            if (zeros.Contains(name)) return true;
            return conversion.Constants.TryGetValue(name, out OnnxTensor constant) && constant.IsFloat && constant.Data.All(v => v == 0);
        }

        private Sequence Value(OnnxNode node, string name)
        {
            if (sequences.TryGetValue(name, out Sequence sequence)) return sequence;
            if (zeros.Contains(name)) throw Unsupported(node, "it reads zeros where it needs values computed from the input");
            throw Unsupported(node, $"it reads {name}, which is not computed from the input");
        }

        /// <summary>
        /// The first input, which must be a value computed from the input of the network
        /// </summary>
        private Sequence Operand(OnnxNode node)
        {
            if (conversion.IsConstant(node.Inputs[0])) throw Unsupported(node, "its first input must be computed from the input of the network");
            Sequence x = Value(node, node.Inputs[0]);
            if (x.SoftMax && node.OpType != "Identity") throw Unsupported(node, "nothing but Identity can follow the soft-max");
            return x;
        }

        private void Recurrent(OnnxNode node)
        {
            Sequence x = Operand(node);
            if (OnnxConversion.Int(node, "layout", 0) != 0) throw Unsupported(node, "only layout 0, with the steps first, is supported");
            if (x.Rank != 3 || Resolve(x.Roles[2]) != Features) throw Unsupported(node, "its input must be [steps, batch, features]");

            // the first recurrent layer tells which axis of the input holds the steps
            for (int axis = 0; axis < 2; axis++)
            {
                if (x.Roles[axis] >= Pending && bound[x.Roles[axis] - Pending] < 0)
                {
                    bound[x.Roles[axis] - Pending] = axis == 0 ? Steps : Batch;
                    bound[1 - (x.Roles[axis] - Pending)] = axis == 0 ? Batch : Steps;
                }
            }

            if (Resolve(x.Roles[0]) != Steps || Resolve(x.Roles[1]) != Batch) throw Unsupported(node, "its input must be [steps, batch, features]");
            bool first = levels.Count == 0;
            if (first ? x.Content != Content.Input : x.Content != Content.Hidden || x.Level != levels.Count - 1)
                throw Unsupported(node, first ? "the first recurrent layer must read the input" : "every recurrent layer must read the outputs of the one before, every step's vector whole");

            Level level = Level.Read(node, conversion, x.Sizes[2].Value);
            if (!first)
            {
                Level previous = levels[^1];
                if (level.Cell != previous.Cell || level.ResetAfter != previous.ResetAfter || level.Direction != previous.Direction || level.Hidden != previous.Hidden)
                    throw Unsupported(node, "all recurrent layers must have the same cell (and linear_before_reset), direction and hidden size");
            }

            for (int i = 5; i < node.Inputs.Count && i <= 6; i++)
            {
                string initial = node.Inputs[i];
                if (initial.Length > 0 && !Zero(initial)) throw Unsupported(node, "only zero initial states are supported; the network starts every sequence from zeros");
            }

            levels.Add(level);
            sequences[node.Outputs[0]] = new Sequence(new[] { Steps, Directions, Batch, Features },
                                                      new[] { x.Sizes[0], Dim.Of(level.DirectionCount), x.Sizes[1], Dim.Of(level.Hidden) },
                                                      Content.Hidden, levels.Count - 1, false);
            if (OnnxConversion.HasOutput(node, 1)) finalStates[node.Outputs[1]] = $"the last hidden state of {node.Name}";
            if (OnnxConversion.HasOutput(node, 2)) finalStates[node.Outputs[2]] = $"the last cell state of {node.Name}";
        }

        /// <summary>
        /// Squeeze, Unsqueeze, Reshape and Flatten: every axis of the result is made of neighboring axes of the value,
        /// and may only join the directions with the features after them, or axes of size 1 with anything
        /// </summary>
        private Sequence Reshape(OnnxNode node, Sequence x)
        {
            switch (node.OpType)
            {
                case "Squeeze":
                {
                    int[] axes = conversion.AxesOf(node, x.Rank)
                                 ?? Enumerable.Range(0, x.Rank).Where(a => x.Sizes[a] == Dim.Of(1)).ToArray();
                    var groups = new List<int[]>();
                    for (int a = 0; a < x.Rank; a++)
                    {
                        if (axes.Contains(a))
                        {
                            if (x.Sizes[a] != Dim.Of(1)) throw Unsupported(node, "only axes of size 1 can be removed");
                            if (groups.Count > 0) groups[^1] = groups[^1].Append(a).ToArray();
                            else if (a + 1 < x.Rank) continue;
                            else throw Unsupported(node, "it removes every axis");
                        }
                        else
                        {
                            int[] leading = groups.Count == 0 ? Enumerable.Range(0, a).ToArray() : Array.Empty<int>();
                            groups.Add(leading.Append(a).ToArray());
                        }
                    }

                    return Grouped(node, x, groups);
                }

                case "Unsqueeze":
                {
                    int rank = x.Rank + (conversion.AxesValues(node)?.Length ?? throw Unsupported(node, "Unsqueeze needs its axes"));
                    int[] axes = conversion.AxesOf(node, rank);
                    var groups = new List<int[]>();
                    int next = 0;
                    for (int a = 0; a < rank; a++) groups.Add(axes.Contains(a) ? Array.Empty<int>() : new[] { next++ });
                    return Grouped(node, x, groups);
                }

                case "Flatten":
                {
                    int axis = OnnxConversion.Axis((int)OnnxConversion.Int(node, "axis", 1), x.Rank + 1, clamp: false);
                    return Grouped(node, x, new List<int[]> { Enumerable.Range(0, axis).ToArray(), Enumerable.Range(axis, x.Rank - axis).ToArray() });
                }

                default:
                    return Grouped(node, x, Groups(node, x, conversion.ReshapeTarget(node, x.Sizes)));
            }
        }

        /// <summary>
        /// The neighboring axes of the value that make every axis of the target shape
        /// </summary>
        private List<int[]> Groups(OnnxNode node, Sequence x, Dim[] target)
        {
            int infer = Array.FindIndex(target, d => d.IsKnown && d.Value == -1);
            int end = infer < 0 ? target.Length : infer;
            var groups = new int[target.Length][];
            int position = 0;
            for (int t = 0; t < end; t++)
            {
                var group = new List<int>();
                while (!Same(group.Select(a => x.Sizes[a]), target[t]))
                {
                    if (position >= x.Rank) throw Unsupported(node, "the target shape does not follow the axes of the value");
                    group.Add(position++);
                }

                groups[t] = group.ToArray();
            }

            if (infer < 0)
            {
                // axes of size 1 left at the end join the last group
                for (; position < x.Rank; position++)
                {
                    if (x.Sizes[position] != Dim.Of(1) || target.Length == 0) throw Unsupported(node, "the target shape does not follow the axes of the value");
                    groups[^1] = groups[^1].Append(position).ToArray();
                }

                return groups.ToList();
            }

            int back = x.Rank - 1;
            for (int t = target.Length - 1; t > infer; t--)
            {
                var group = new List<int>();
                while (!Same(group.Select(a => x.Sizes[a]), target[t]))
                {
                    if (back < position) throw Unsupported(node, "the target shape does not follow the axes of the value");
                    group.Insert(0, back--);
                }

                groups[t] = group.ToArray();
            }

            groups[infer] = Enumerable.Range(position, back - position + 1).ToArray();
            return groups.ToList();
        }

        /// <summary>
        /// Whether the product of the sizes is the target size
        /// </summary>
        private static bool Same(IEnumerable<Dim> sizes, Dim target)
        {
            long known = 1;
            var symbols = new List<int>();
            foreach (Dim size in sizes)
            {
                if (size.IsKnown) known *= size.Value;
                else symbols.Add(size.Symbol);
            }

            return target.IsKnown ? symbols.Count == 0 && known == target.Value : known == 1 && symbols.Count == 1 && symbols[0] == target.Symbol;
        }

        private Sequence Grouped(OnnxNode node, Sequence x, List<int[]> groups)
        {
            var roles = new int[groups.Count];
            var sizes = new Dim[groups.Count];
            for (int g = 0; g < groups.Count; g++)
            {
                int[] axes = groups[g];
                int[] kept = axes.Where(a => !(x.Sizes[a] == Dim.Of(1) && Resolve(x.Roles[a]) is Unit or Directions or Batch)).ToArray();
                sizes[g] = axes.Length == 1 ? x.Sizes[axes[0]]
                         : axes.All(a => x.Sizes[a].IsKnown) ? Dim.Of(axes.Aggregate(1L, (p, a) => p * x.Sizes[a].Value))
                         : kept.Length == 1 && kept.All(a => !x.Sizes[a].IsKnown) ? x.Sizes[kept[0]]
                         : conversion.Unknown();
                if (kept.Length == 0)
                {
                    roles[g] = axes.Length == 1 ? x.Roles[axes[0]] : Unit;
                }
                else if (kept.Length == 1)
                {
                    roles[g] = x.Roles[kept[0]];
                }
                else if (kept.Length == 2 && Resolve(x.Roles[kept[0]]) == Directions && Resolve(x.Roles[kept[1]]) == Features && x.Content == Content.Hidden)
                {
                    // the hidden vectors of both directions, one after the other, as the network joins them
                    roles[g] = Features;
                }
                else if (kept.Length == 2 && x.Content != Content.Input && kept.Select(a => Resolve(x.Roles[a])).Order().SequenceEqual(new[] { Steps, Batch }))
                {
                    // out.reshape(-1, hidden) in front of a Linear: a row per step of every sequence
                    roles[g] = Steps;
                }
                else
                {
                    throw Unsupported(node, "it would mix the steps, the batch, the directions or the features");
                }
            }

            return x with { Roles = roles, Sizes = sizes };
        }

        private void OutputLayer(OnnxNode node, Sequence x)
        {
            int[] roles = x.Roles.Select(Resolve).ToArray();
            if (outputWeights != null) throw Unsupported(node, "a recurrent network has one output layer");
            if (x.Content != Content.Hidden || x.Level != levels.Count - 1) throw Unsupported(node, "the output layer must read the hidden vectors of the last recurrent layer");
            if (roles[^1] != Features || roles.Contains(Directions)) throw Unsupported(node, "the output layer must read every step's hidden vector, with the directions joined");
            if (!roles.Contains(Steps)) throw Unsupported(node, "the output layer must apply at every step");
            if (node.Inputs.Count < 2 || !conversion.IsConstant(node.Inputs[1])) throw Unsupported(node, "the weights must be a constant second operand");

            OnnxDenseConverter.PendingLayer layer = node.OpType == "Gemm"
                ? x.Rank == 2 ? OnnxDenseConverter.Gemm(node, conversion.Constants, Target) : throw Unsupported(node, "Gemm needs two dimensions")
                : OnnxDenseConverter.Dense(OnnxDenseConverter.Matrix(conversion.Constants[node.Inputs[1]], node, Target), transposed: false, alpha: 1f);
            if (layer.Inputs != x.Sizes[^1].Value) throw Unsupported(node, $"the weights take {layer.Inputs} values but every step has {x.Sizes[^1].Value}");

            outputWeights = layer.Weights;
            outputBias = layer.Bias;
            outputs = layer.Outputs;
            sequences[node.Outputs[0]] = x with { Content = Content.Output, Sizes = x.Sizes.Take(x.Rank - 1).Append(Dim.Of(outputs)).ToArray() };
        }

        private void AddBias(OnnxNode node)
        {
            string[] runtime = node.Inputs.Where(x => !conversion.IsConstant(x)).ToArray();
            if (runtime.Length != 1) throw Unsupported(node, "only a constant bias can be added");
            Sequence x = Value(node, runtime[0]);
            if (x.Content != Content.Output || outputBias != null || x.SoftMax) throw Unsupported(node, "only a bias right after the output layer can be added");

            outputBias = OnnxDenseConverter.Bias(conversion.Constants[node.Inputs.First(conversion.IsConstant)], outputs, 1f, node, Target);
            sequences[node.Outputs[0]] = x;
        }

        private void SoftMax(OnnxNode node, Sequence x)
        {
            if (x.Content != Content.Output) throw Unsupported(node, "the soft-max must follow the output layer");
            int rank = x.Rank;
            int axis = OnnxConversion.Axis((int)OnnxConversion.Int(node, "axis", conversion.Opset >= 13 ? -1 : 1), rank, clamp: false);
            bool features = conversion.Opset >= 13
                ? axis == rank - 1
                // before opset 13 the soft-max runs over all axes from the axis on
                : Enumerable.Range(axis, rank - axis - 1).All(a => x.Sizes[a] == Dim.Of(1));
            if (!features) throw Unsupported(node, "the soft-max must run over the outputs of every step");
            sequences[node.Outputs[0]] = x with { SoftMax = true };
        }

        private static NotSupportedException Unsupported(OnnxNode node, string reason)
        {
            return new NotSupportedException($"The node {node.Name} ({node.OpType}) does not convert to {Target}: {reason}");
        }

        /// <summary>
        /// A value computed from the input: what every axis holds, its sizes, and what the features are
        /// </summary>
        private sealed record Sequence(int[] Roles, Dim[] Sizes, Content Content, int Level, bool SoftMax)
        {
            public int Rank => Roles.Length;
        }

        /// <summary>
        /// One ONNX LSTM, GRU or RNN node: a level of the network, with the weights of every direction
        /// </summary>
        private sealed class Level
        {
            private Level()
            {
            }

            public NeuronType Cell { get; private init; }

            /// <summary>
            /// A GRU with linear_before_reset 1, which applies the reset gate after the recurrent weights
            /// </summary>
            public bool ResetAfter { get; private init; }

            public RecurrentDirection Direction { get; private init; }

            public int DirectionCount => Direction == RecurrentDirection.Both ? 2 : 1;

            public int Hidden { get; private init; }

            public int Inputs { get; private init; }

            /// <summary>
            /// The ONNX gate of every ANN.Net gate: LSTM i, f, g, o from ONNX i, o, f, c; GRU r, u, n from ONNX z, r, h
            /// </summary>
            public int[] Gates { get; private init; }

            public float[][] W { get; private init; }

            public float[][] R { get; private init; }

            public float[][] B { get; private init; }

            public float[][] Peepholes { get; private init; }

            public static Level Read(OnnxNode node, OnnxConversion conversion, long inputs)
            {
                (NeuronType cell, int[] gates, string[] activations) = node.OpType switch
                {
                    "LSTM" => (NeuronType.LSTM, new[] { 0, 2, 3, 1 }, new[] { "Sigmoid", "Tanh", "Tanh" }),
                    "GRU" => (NeuronType.GRU, new[] { 1, 0, 2 }, new[] { "Sigmoid", "Tanh" }),
                    _ => (NeuronType.RNN, new[] { 0 }, new[] { "Tanh" })
                };

                string direction = OnnxConversion.String(node, "direction", "forward");
                (RecurrentDirection mapped, int count) = direction switch
                {
                    "forward" => (RecurrentDirection.Forward, 1),
                    "reverse" => (RecurrentDirection.Backward, 1),
                    "bidirectional" => (RecurrentDirection.Both, 2),
                    _ => throw Unsupported(node, $"the direction {direction} is not supported")
                };

                if (node.Attributes.TryGetValue("activations", out OnnxAttribute given)
                    && (given.Strings.Count != activations.Length * count || given.Strings.Where((a, i) => !string.Equals(a, activations[i % activations.Length], StringComparison.OrdinalIgnoreCase)).Any()))
                {
                    throw Unsupported(node, $"only the activations {string.Join(", ", activations)} of the ANN.Net {cell} are supported, not {string.Join(", ", given.Strings)}");
                }

                if (node.Attributes.ContainsKey("activation_alpha") || node.Attributes.ContainsKey("activation_beta")) throw Unsupported(node, "activation_alpha and activation_beta are not supported");
                if (node.Attributes.ContainsKey("clip")) throw Unsupported(node, "clipped cells are not supported");
                if (OnnxConversion.Int(node, "input_forget", 0) != 0) throw Unsupported(node, "LSTM with input_forget is not supported");
                bool resetAfter = OnnxConversion.Int(node, "linear_before_reset", 0) != 0;
                if (resetAfter && cell != NeuronType.GRU) throw Unsupported(node, "linear_before_reset is only supported on GRU");

                if (node.Inputs.Count > 4 && node.Inputs[4].Length > 0) throw Unsupported(node, "sequence_lens is not supported; every sequence runs to its end");

                OnnxTensor w = conversion.FloatInput(node, 1, "input weights W") ?? throw Unsupported(node, "it needs W");
                OnnxTensor r = conversion.FloatInput(node, 2, "recurrent weights R") ?? throw Unsupported(node, "it needs R");
                OnnxTensor b = conversion.FloatInput(node, 3, "bias B");
                OnnxTensor p = node.OpType == "LSTM" ? conversion.FloatInput(node, 7, "peepholes P") : null;
                int hidden = r.Rank == 3 ? r.Shape[2] : -1;
                long declared = OnnxConversion.Int(node, "hidden_size", hidden);
                int columns = gates.Length * hidden;
                if (hidden < 1 || declared != hidden || w.Rank != 3 || r.Rank != 3 || w.Shape[0] != count || r.Shape[0] != count
                    || w.Shape[1] != columns || r.Shape[1] != columns || w.Shape[2] != inputs)
                    throw Unsupported(node, $"W must be [{count}, {gates.Length} · hidden, {inputs}] and R [{count}, {gates.Length} · hidden, hidden]");
                if (b != null && (b.Rank != 2 || b.Shape[0] != count || b.Shape[1] != 2 * columns)) throw Unsupported(node, $"B must be [{count}, {2 * columns}]");
                if (p != null && (p.Rank != 2 || p.Shape[0] != count || p.Shape[1] != 3 * hidden)) throw Unsupported(node, $"P must be [{count}, {3 * hidden}]");

                float[] Slice(OnnxTensor tensor, int d) => tensor?.Data.AsSpan(d * (tensor.Length / count), tensor.Length / count).ToArray();
                return new Level
                {
                    Cell = cell,
                    ResetAfter = resetAfter,
                    Direction = mapped,
                    Hidden = hidden,
                    Inputs = (int)inputs,
                    Gates = gates,
                    W = Enumerable.Range(0, count).Select(d => Slice(w, d)).ToArray(),
                    R = Enumerable.Range(0, count).Select(d => Slice(r, d)).ToArray(),
                    B = Enumerable.Range(0, count).Select(d => Slice(b, d)).ToArray(),
                    Peepholes = Enumerable.Range(0, count).Select(d => Slice(p, d)).ToArray()
                };
            }

            /// <summary>
            /// Copies the weights of ONNX direction <paramref name="d"/>: ANN.Net keeps one matrix with a row per input
            /// and hidden value and a column per gate unit, and one bias per column, which is the sum of ONNX's Wb and Rb.
            /// A GRU with linear_before_reset 1 keeps Rb_h apart as b_hn, inside the reset gate, and takes only Wb_h for b_in
            /// </summary>
            public void Load(RecurrentLayer layer, int d)
            {
                int hidden = Hidden, inputs = Inputs, columns = layer.Columns;
                if (layer.InputSize != inputs || layer.HiddenSize != hidden || columns != Gates.Length * hidden)
                    throw new InvalidOperationException("The recurrent layer has another size than the ONNX layer");

                Span<float> weights = layer.Weights.Weights, biases = layer.Biases.Weights;
                float[] w = W[d], r = R[d], b = B[d];
                for (int gate = 0; gate < Gates.Length; gate++)
                {
                    for (int j = 0; j < hidden; j++)
                    {
                        int column = (gate * hidden) + j, row = (Gates[gate] * hidden) + j;
                        for (int i = 0; i < inputs; i++) weights[(i * columns) + column] = w[(row * inputs) + i];
                        for (int k = 0; k < hidden; k++) weights[((inputs + k) * columns) + column] = r[(row * hidden) + k];
                        biases[column] = b == null ? 0 : b[row] + b[columns + row];
                    }
                }

                if (layer is GruLayer { ResetAfter: true } gru)
                {
                    // ANN.Net's gate n is ONNX's gate h
                    Span<float> recurrentBias = gru.RecurrentBias.Weights;
                    int candidate = Gates[2] * hidden;
                    for (int j = 0; j < hidden; j++)
                    {
                        biases[(2 * hidden) + j] = b == null ? 0 : b[candidate + j];
                        recurrentBias[j] = b == null ? 0 : b[columns + candidate + j];
                    }
                }

                if (layer is LstmLayer { HasPeepholes: true } lstm)
                {
                    // ONNX keeps the peepholes as i, o, f and ANN.Net as i, f, o
                    Span<float> peepholes = lstm.Peepholes.Weights;
                    float[] p = Peepholes[d] ?? new float[3 * hidden];
                    for (int j = 0; j < hidden; j++)
                    {
                        peepholes[j] = p[j];
                        peepholes[hidden + j] = p[(2 * hidden) + j];
                        peepholes[(2 * hidden) + j] = p[hidden + j];
                    }
                }
            }
        }
    }
}
