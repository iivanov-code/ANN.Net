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
        private sealed class PendingLayer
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

            foreach (OnnxNode node in model.RuntimeNodes)
            {
                if (node.OpType != "Div" && node.Inputs.Any(sums.ContainsKey)) throw Unsupported(node, "the sum of the outputs can only divide them");
                Column[][] operands = node.Inputs.Where(x => x.Length > 0 && !constants.ContainsKey(x) && !sums.ContainsKey(x))
                                                 .Select(x => values.TryGetValue(x, out Column[] c) ? c : throw Unsupported(node, "it reads a value that is not a column of a layer"))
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
                        Single(node, operands);
                        PendingLayer activated = Last(node, x, layers);
                        if (activated.Activation != null) throw Unsupported(node, "a layer has one activation");
                        activated.Activation = Activation(node);
                        result = x;
                        break;
                }

                values[node.Outputs[0]] = result;
            }

            if (layers.Count == 0) throw new NotSupportedException("The model has no fully connected layer");
            if (!values.TryGetValue(model.Outputs[0].Name, out Column[] output) || !IsLayer(output, layers.Count - 1, layers))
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

        private static bool IsOnesColumn(OnnxTensor tensor) => tensor.IsFloat && tensor.Rank == 2 && tensor.Shape[1] == 1 && tensor.Data.All(x => x == 1f);

        private static PendingLayer Gemm(OnnxNode node, IReadOnlyDictionary<string, OnnxTensor> constants)
        {
            if (Int(node, "transA", 0) != 0) throw Unsupported(node, "transA is not supported");
            if (!constants.TryGetValue(node.Inputs[1], out OnnxTensor b)) throw Unsupported(node, "the weights must be constant");

            PendingLayer layer = Dense(Matrix(b, node), Int(node, "transB", 0) != 0, Float(node, "alpha", 1f));
            if (node.Inputs.Count > 2 && node.Inputs[2].Length > 0)
                layer.Bias = Bias(constants[node.Inputs[2]], layer.Outputs, Float(node, "beta", 1f), node);
            return layer;
        }

        private static OnnxTensor Matrix(OnnxTensor weights, OnnxNode node)
        {
            if (!weights.IsFloat || weights.Rank != 2) throw Unsupported(node, "the weights must be a float matrix");
            return weights;
        }

        /// <summary>
        /// Weights of shape [inputs, outputs], or [outputs, inputs] when transposed, scaled by alpha
        /// </summary>
        private static PendingLayer Dense(OnnxTensor weights, bool transposed, float alpha)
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
        private static float[] Bias(OnnxTensor bias, int outputs, float beta, OnnxNode node)
        {
            if (!bias.IsFloat || bias.Shape.Take(Math.Max(0, bias.Rank - 1)).Any(x => x != 1) || (bias.Length != 1 && bias.Length != outputs))
                throw Unsupported(node, $"the bias must broadcast to {outputs} outputs");

            return Enumerable.Range(0, outputs).Select(j => beta * bias.Data[bias.Length == 1 ? 0 : j]).ToArray();
        }

        private static ActivationTypes Activation(OnnxNode node)
        {
            switch (node.OpType)
            {
                case "Relu": return ActivationTypes.RELU;
                case "Sigmoid": return ActivationTypes.Sigmoid;
                case "Tanh": return ActivationTypes.HyperbolicTangens;
                case "Softplus": return ActivationTypes.SoftPlus;
                case "Softsign": return ActivationTypes.SoftSign;
                case "Atan": return ActivationTypes.ArcusTangens;
                case "Sin": return ActivationTypes.Sinusoid;
                case "LeakyRelu":
                    float alpha = Float(node, "alpha", 0.01f);
                    if (alpha == 0.01f) return ActivationTypes.LeakyRELU;
                    if (alpha == ActivationFunctions.PReLUActivation.DefaultAlpha) return ActivationTypes.ParametricRELU;
                    throw Unsupported(node, $"only the slopes 0.01 and {ActivationFunctions.PReLUActivation.DefaultAlpha} have matching activations");
                default:
                    throw Unsupported(node, "it has no matching activation");
            }
        }

        private static long Int(OnnxNode node, string name, long fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Int : fallback;

        private static float Float(OnnxNode node, string name, float fallback) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Float : fallback;

        private static NotSupportedException Unsupported(OnnxNode node, string reason)
        {
            return new NotSupportedException($"The node {node.Name} ({node.OpType}) does not convert to a matrix network: {reason}");
        }
    }
}
