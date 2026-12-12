using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Matrix;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Turns an imported chain of fully connected layers (Gemm, or MatMul with an optional Add, each followed by an
    /// optional activation) into a trainable <see cref="MatrixNetwork"/>. It follows where every column of every value
    /// comes from, so the Gather and Concat graphs of <see cref="OnnxExporter"/> convert back as well
    /// </summary>
    internal static class OnnxDenseConverter
    {
        /// <summary>
        /// What the messages of the shared layer helpers name; the other converters pass their own
        /// </summary>
        internal const string MatrixTarget = "a matrix network";

        internal sealed class PendingLayer
        {
            public int Inputs;
            public int Outputs;
            public float[] Weights;
            public float[] Bias;
            public ActivationTypes? Activation;
        }

        /// <summary>
        /// Where a column of a value comes from: an input feature (layer -1) or an output of a layer
        /// </summary>
        private readonly record struct Column(int Layer, int Index);

        /// <summary>
        /// An elementwise function of the columns <paramref name="Start"/>; <paramref name="Single"/> is the node when
        /// one node computes it, <paramref name="Last"/> the node that computes the end of it
        /// </summary>
        private sealed record Expression(Column[] Start, Func<double, double> Function, OnnxNode Single, OnnxNode Last);

        public static MatrixNetwork Convert(OnnxModel model, OptimizerTypes optimizer, LossFunctionTypes lossType)
        {
            if (model.Inputs.Count != 1 || model.Outputs.Count != 1)
                throw new NotSupportedException("Only models with one input and one output convert to matrix networks");

            OnnxValueInfo input = model.Inputs[0];
            if (!input.IsFloat || input.Dimensions.Count < 2)
                throw new NotSupportedException("The input must be a float tensor of shape [batch, features]");

            IReadOnlyDictionary<string, OnnxTensor> constants = model.Constants;
            var layers = new List<PendingLayer>();
            bool softMax = false;
            SoftMaxType softMaxType = SoftMaxType.DivideBySum;
            bool inputKnown = input.Dimensions.Skip(1).All(x => x > 0);
            int inputCount = inputKnown ? input.Dimensions.Skip(1).Aggregate(1, (a, b) => a * b) : -1;

            // the columns of every value computed so far; null for the input before it is flattened
            var values = new Dictionary<string, Column[]>(StringComparer.Ordinal) { [input.Name] = input.Dimensions.Count == 2 ? InputColumns(inputCount) : null };
            // sums of a layer's outputs, which a Div can turn into ANN.Net's soft-max
            var sums = new Dictionary<string, Column[]>(StringComparer.Ordinal);
            // elementwise functions of all outputs of the last layer, which become its activation where they are read
            var expressions = new Dictionary<string, Expression>(StringComparer.Ordinal);
            var conversion = new OnnxConversion(model, (node, reason) => Unsupported(node, reason));
            Dim batch = input.Dimensions[0] > 0 ? Dim.Of(input.Dimensions[0]) : conversion.Unknown();
            Dim[] inputDims = input.Dimensions.Select((d, i) => i == 0 ? batch : d > 0 ? Dim.Of(d) : conversion.Unknown()).ToArray();

            Dim[] DimsOf(string name, Column[] columns) => name == input.Name && columns == null ? inputDims : new[] { batch, Dim.Of(columns?.Length ?? -1) };

            Column[] Read(OnnxNode node, string name)
            {
                if (values.TryGetValue(name, out Column[] columns)) return columns;
                if (!expressions.TryGetValue(name, out Expression expression)) throw Unsupported(node, "it reads a value that is not a column of a layer");

                // the elementwise nodes end here: they become the activation of the layer
                string reason = null;
                ActivationTypes? activation = expression.Single != null ? OnnxActivations.Import(expression.Single, constants, out reason) : null;
                activation ??= OnnxElementwise.Match(expression.Function);
                if (activation == null) throw Unsupported(expression.Last, reason ?? "the elementwise function that ends here is no activation of ANN.Net");
                PendingLayer activated = Last(expression.Last, expression.Start, layers);
                if (activation != ActivationTypes.Identity)
                {
                    if (activated.Activation != null) throw Unsupported(expression.Last, "a layer has one activation");
                    activated.Activation = activation;
                }

                values[name] = expression.Start;
                return expression.Start;
            }

            bool TryElementwise(OnnxNode node)
            {
                if (!OnnxElementwise.IsElementwise(node.OpType) || node.Outputs.Count > 1 || softMax || node.Inputs.Any(sums.ContainsKey)) return false;

                Column[] start = null;
                bool composed = false;
                int runtime = 0;
                var functions = new Func<double, double>[node.Inputs.Count];
                for (int i = 0; i < node.Inputs.Count; i++)
                {
                    string name = node.Inputs[i];
                    if (name.Length == 0 || constants.ContainsKey(name)) continue;

                    Column[] from;
                    if (expressions.TryGetValue(name, out Expression expression))
                    {
                        (from, functions[i]) = (expression.Start, expression.Function);
                        composed = true;
                    }
                    else if (values.TryGetValue(name, out from) && layers.Count > 0 && IsLayer(from, layers.Count - 1, layers) && layers[^1].Activation == null)
                    {
                        functions[i] = v => v;
                    }
                    else
                    {
                        return false;
                    }

                    if (start != null && !ReferenceEquals(start, from)) return false;
                    start = from;
                    runtime++;
                }

                // an Add of a constant to the weighted sums is their bias
                if (start == null || (node.OpType == "Add" && runtime == 1 && !composed)) return false;
                Func<double, double> function = OnnxElementwise.Compose(node, functions, constants, out _);
                if (function == null) return false;

                expressions[node.Outputs[0]] = new Expression(start, function, runtime == 1 && !composed ? node : null, node);
                return true;
            }

            foreach (OnnxNode node in model.RuntimeNodes)
            {
                if (node.OpType != "Div" && node.Inputs.Any(sums.ContainsKey)) throw Unsupported(node, "the sum of the outputs can only divide them");
                if (node.OpType == "Shape")
                {
                    conversion.SetShape(node, DimsOf(node.Inputs[0], Read(node, node.Inputs[0])));
                    continue;
                }

                if (conversion.TryRunShapeNode(node) || TryElementwise(node)) continue;
                Column[][] operands = node.Inputs.Where(x => x.Length > 0 && !constants.ContainsKey(x) && !sums.ContainsKey(x) && !conversion.IsShape(x))
                                                 .Select(x => Read(node, x))
                                                 .ToArray();
                if (softMax && node.OpType != "Identity") throw Unsupported(node, "nothing but Identity can follow the soft-max");
                if (operands.Length == 0) throw Unsupported(node, "it reads no value of the network");

                Column[] x = operands[0];
                Column[] result;
                switch (node.OpType)
                {
                    case "Identity":
                    case "Dropout":
                        result = Single(node, operands);
                        break;
                    case "Flatten":
                        if (Int(node, "axis", 1) != 1) throw Unsupported(node, "only Flatten with axis 1 keeps the batch");
                        result = Single(node, operands) ?? InputColumns(inputCount);
                        break;
                    case "Reshape":
                    case "Squeeze":
                        Single(node, operands);
                        result = Flattened(node, conversion, DimsOf(node.Inputs[0], x), batch) ? x ?? InputColumns(inputCount) : null;
                        break;
                    case "BatchNormalization":
                        Single(node, operands);
                        Normalize(node, conversion, Last(node, x, layers));
                        result = x;
                        break;
                    case "Gather":
                        Single(node, operands);
                        if (x == null || node.Inputs[0].Length == 0 || constants.ContainsKey(node.Inputs[0]) || !constants.TryGetValue(node.Inputs[1], out OnnxTensor indices)
                            || indices.IsFloat || indices.Rank != 1 || (Int(node, "axis", 0) != 1 && Int(node, "axis", 0) != -1))
                            throw Unsupported(node, "only Gather of constant columns is supported");
                        result = indices.Int64Data.Select(i => x[i < 0 ? (int)(i + x.Length) : (int)i]).ToArray();
                        break;
                    case "Concat":
                        if (node.Inputs.Any(constants.ContainsKey) || operands.Any(o => o == null) || (Int(node, "axis", 0) != 1 && Int(node, "axis", 0) != -1))
                            throw Unsupported(node, "only Concat of computed columns is supported");
                        result = operands.SelectMany(o => o).ToArray();
                        break;
                    case "Gemm":
                    case "MatMul":
                        Single(node, operands);
                        if (node.Inputs[0].Length == 0 || constants.ContainsKey(node.Inputs[0])) throw Unsupported(node, "the weights must be the second operand");
                        if (x == null) throw Unsupported(node, "the input must be flattened to [batch, features] first");
                        if (node.OpType == "MatMul" && IsOnesColumn(constants[node.Inputs[1]]) && IsLayer(x, layers.Count - 1, layers))
                        {
                            sums[node.Outputs[0]] = x;
                            continue;
                        }

                        if (!IsLayer(x, layers.Count - 1, layers)) throw Unsupported(node, "a layer must read all outputs of the layer before, in order");
                        PendingLayer layer = node.OpType == "Gemm" ? Gemm(node, constants) : Dense(Matrix(constants[node.Inputs[1]], node), transposed: false, alpha: 1f);
                        if (layer.Inputs != x.Length) throw Unsupported(node, $"the weights take {layer.Inputs} values but the layer before gives {x.Length}");
                        layers.Add(layer);
                        result = LayerColumns(layers.Count - 1, layer.Outputs);
                        break;
                    case "Add":
                        Single(node, operands);
                        PendingLayer biased = Last(node, x, layers);
                        if (biased.Bias != null || biased.Activation != null) throw Unsupported(node, "Add must add the bias right after MatMul");
                        biased.Bias = Bias(constants[node.Inputs[node.Inputs[0].Length > 0 && !constants.ContainsKey(node.Inputs[0]) ? 1 : 0]], biased.Outputs, 1f, node);
                        result = x;
                        break;
                    case "Div":
                        if (node.Inputs.Count != 2 || !sums.TryGetValue(node.Inputs[1], out Column[] summed) || !values.TryGetValue(node.Inputs[0], out Column[] divided) || !summed.SequenceEqual(divided))
                            throw Unsupported(node, "only the division of a layer's outputs by their sum is supported");
                        if (layers[^1].Activation != null) throw Unsupported(node, "the outputs divided by their sum must not be activated");
                        softMax = true;
                        result = divided;
                        break;
                    case "Softmax":
                        Single(node, operands);
                        Last(node, x, layers);
                        if (Int(node, "axis", model.OpsetVersion < 13 ? 1 : -1) is not (1 or -1)) throw Unsupported(node, "only the soft-max over the features is supported");
                        if (layers[^1].Activation != null) throw Unsupported(node, "the soft-max must follow the weighted sums directly");
                        softMax = true;
                        softMaxType = SoftMaxType.Exponential;
                        result = x;
                        break;
                    default:
                        throw Unsupported(node, OnnxElementwise.IsElementwise(node.OpType)
                            ? "it must apply to all outputs of the last layer, before any other activation"
                            : "it is not part of a chain of fully connected layers");
                }

                values[node.Outputs[0]] = result;
            }

            if (layers.Count == 0) throw new NotSupportedException("The model has no fully connected layer");
            Column[] output = values.ContainsKey(model.Outputs[0].Name) || expressions.ContainsKey(model.Outputs[0].Name)
                ? Read(model.RuntimeNodes[^1], model.Outputs[0].Name)
                : null;
            if (output == null || !IsLayer(output, layers.Count - 1, layers))
                throw new NotSupportedException("The model's output is not all outputs of its last layer, in order");

            if (inputKnown && inputCount != layers[0].Inputs)
                throw new NotSupportedException($"The input has {inputCount} features but the first layer takes {layers[0].Inputs}");

            var network = new MatrixNetwork(layers[0].Inputs, layers[0].Bias != null, ActivationTypes.Identity, false, null, softMax, lossType, null, softMaxType);
            for (int l = 0; l < layers.Count; l++)
            {
                PendingLayer source = layers[l];
                var layer = new MatrixLayer(source.Inputs, source.Bias != null, source.Outputs, source.Activation ?? ActivationTypes.Identity,
                                            !(softMax && l == layers.Count - 1), optimizer, optimizer, network.Optimizers);
                for (int i = 0; i < source.Weights.Length; i++) layer.Weights[i] = source.Weights[i];
                if (source.Bias != null)
                {
                    for (int j = 0; j < source.Bias.Length; j++) layer.Bias[j] = source.Bias[j];
                }

                network.Layers.Add(layer);
            }

            return network;
        }

        private static Column[] InputColumns(int count) => count < 0 ? null : LayerColumns(-1, count);

        private static Column[] LayerColumns(int layer, int count) => Enumerable.Range(0, count).Select(i => new Column(layer, i)).ToArray();

        /// <summary>
        /// Whether the columns are all outputs of the layer in order; layer -1 is the input, whose size may be open
        /// </summary>
        private static bool IsLayer(Column[] columns, int layer, List<PendingLayer> layers)
        {
            if (columns == null) return false;
            int count = layer < 0 ? columns.Length : layers[layer].Outputs;
            if (columns.Length != count) return false;
            for (int i = 0; i < columns.Length; i++)
            {
                if (columns[i].Layer != layer || columns[i].Index != i) return false;
            }

            return true;
        }

        private static PendingLayer Last(OnnxNode node, Column[] columns, List<PendingLayer> layers)
        {
            if (layers.Count == 0 || !IsLayer(columns, layers.Count - 1, layers)) throw Unsupported(node, "it must apply to all outputs of the last layer");
            return layers[^1];
        }

        private static Column[] Single(OnnxNode node, Column[][] operands)
        {
            if (operands.Length != 1) throw Unsupported(node, "it must read one value of the network");
            return operands[0];
        }

        /// <summary>
        /// Whether a Reshape or Squeeze only flattens the value to [batch, features], as x.view(x.size(0), -1) and
        /// x.reshape(-1, features) do; throws for anything else
        /// </summary>
        private static bool Flattened(OnnxNode node, OnnxConversion conversion, Dim[] dims, Dim batch)
        {
            Dim[] target;
            if (node.OpType == "Reshape")
            {
                target = conversion.ReshapeTarget(node, dims);
            }
            else
            {
                int[] axes = conversion.AxesOf(node, dims.Length) ?? Enumerable.Range(1, dims.Length - 1).Where(a => dims[a] == Dim.Of(1)).ToArray();
                if (axes.Any(a => a == 0 || dims[a] != Dim.Of(1))) throw Unsupported(node, "only axes of size 1 after the batch can be removed");
                target = dims.Where((_, a) => !axes.Contains(a)).ToArray();
            }

            Dim[] features = dims.Skip(1).ToArray();
            long count = features.All(d => d.IsKnown) ? features.Aggregate(1L, (p, d) => p * d.Value) : -1;
            bool any = target.Length == 2 && target[1] == Dim.Of(-1);
            bool flattens = target.Length == 2 && count > 0
                         && ((target[0] == batch && (any || target[1] == Dim.Of(count))) || (target[0] == Dim.Of(-1) && target[1] == Dim.Of(count)));
            if (!flattens) throw Unsupported(node, "only flattening to [batch, features] is supported");
            return true;
        }

        /// <summary>
        /// Folds a batch normalization of the weighted sums into the weights and bias of the layer
        /// </summary>
        private static void Normalize(OnnxNode node, OnnxConversion conversion, PendingLayer layer)
        {
            if (layer.Activation != null) throw Unsupported(node, "batch normalization must follow the weighted sums of a layer, before its activation");
            if (Int(node, "training_mode", 0) != 0 || OnnxConversion.HasOutput(node, 1) || OnnxConversion.HasOutput(node, 2))
                throw Unsupported(node, "only batch normalization with its running averages (inference mode) is supported");

            OnnxTensor[] parameters = Enumerable.Range(1, 4).Select(i => conversion.FloatInput(node, i, "scale, bias, mean and variance")).ToArray();
            if (parameters.Any(p => p == null || p.Length != layer.Outputs))
                throw Unsupported(node, $"the scale, bias, mean and variance must each hold {layer.Outputs} values");

            float epsilon = Float(node, "epsilon", 1e-5f);
            layer.Bias ??= new float[layer.Outputs];
            for (int j = 0; j < layer.Outputs; j++)
            {
                double scale = parameters[0].Data[j] / Math.Sqrt(parameters[3].Data[j] + (double)epsilon);
                for (int i = 0; i < layer.Inputs; i++) layer.Weights[(i * layer.Outputs) + j] = (float)(layer.Weights[(i * layer.Outputs) + j] * scale);
                layer.Bias[j] = (float)(((layer.Bias[j] - parameters[2].Data[j]) * scale) + parameters[1].Data[j]);
            }
        }

        private static bool IsOnesColumn(OnnxTensor tensor) => tensor.IsFloat && tensor.Rank == 2 && tensor.Shape[1] == 1 && tensor.Data.All(x => x == 1f);

        internal static PendingLayer Gemm(OnnxNode node, IReadOnlyDictionary<string, OnnxTensor> constants, string network = MatrixTarget)
        {
            if (Int(node, "transA", 0) != 0) throw Unsupported(node, "transA is not supported", network);
            if (!constants.TryGetValue(node.Inputs[1], out OnnxTensor b)) throw Unsupported(node, "the weights must be constant", network);

            PendingLayer layer = Dense(Matrix(b, node, network), Int(node, "transB", 0) != 0, Float(node, "alpha", 1f));
            if (node.Inputs.Count > 2 && node.Inputs[2].Length > 0)
                layer.Bias = Bias(constants[node.Inputs[2]], layer.Outputs, Float(node, "beta", 1f), node, network);
            return layer;
        }

        internal static OnnxTensor Matrix(OnnxTensor weights, OnnxNode node, string network = MatrixTarget)
        {
            if (!weights.IsFloat || weights.Rank != 2) throw Unsupported(node, "the weights must be a float matrix", network);
            return weights;
        }

        /// <summary>
        /// Weights of shape [inputs, outputs], or [outputs, inputs] when transposed, scaled by alpha
        /// </summary>
        internal static PendingLayer Dense(OnnxTensor weights, bool transposed, float alpha)
        {
            int inputs = transposed ? weights.Shape[1] : weights.Shape[0];
            int outputs = transposed ? weights.Shape[0] : weights.Shape[1];
            var values = new float[checked(inputs * outputs)];
            for (int i = 0; i < inputs; i++)
            {
                for (int j = 0; j < outputs; j++)
                {
                    values[(i * outputs) + j] = alpha * weights.Data[transposed ? (j * inputs) + i : (i * outputs) + j];
                }
            }

            return new PendingLayer { Inputs = inputs, Outputs = outputs, Weights = values };
        }

        /// <summary>
        /// A bias that broadcasts to [batch, outputs]: a scalar, [outputs] or [1, outputs]
        /// </summary>
        internal static float[] Bias(OnnxTensor bias, int outputs, float beta, OnnxNode node, string network = MatrixTarget)
        {
            if (!bias.IsFloat || bias.Shape.Take(Math.Max(0, bias.Rank - 1)).Any(x => x != 1) || (bias.Length != 1 && bias.Length != outputs))
                throw Unsupported(node, $"the bias must broadcast to {outputs} outputs", network);

            return Enumerable.Range(0, outputs).Select(j => beta * bias.Data[bias.Length == 1 ? 0 : j]).ToArray();
        }

        private static long Int(OnnxNode node, string name, long fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Int : fallback;

        private static float Float(OnnxNode node, string name, float fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Float : fallback;

        private static NotSupportedException Unsupported(OnnxNode node, string reason, string network = MatrixTarget)
        {
            return new NotSupportedException($"The node {node.Name} ({node.OpType}) does not convert to {network}: {reason}");
        }
    }
}
