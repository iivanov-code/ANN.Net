using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// The recurrent operators LSTM, GRU and RNN as the ONNX operator specification defines them: gates in the order iofc
    /// (LSTM), zrh (GRU) or one gate (RNN); B holds the input biases Wb, then the recurrent biases Rb; forward, reverse or
    /// bidirectional; any activations; clip; layout 0 or 1; optional sequence lengths, initial states and peepholes
    /// </summary>
    internal static partial class OnnxOperators
    {
        /// <summary>
        /// The geometry and attributes of one recurrent node
        /// </summary>
        private sealed class RecurrentLayout
        {
            public int Gates;
            public int Steps;
            public int Batch;
            public int InputSize;
            public int Hidden;
            public int Directions;
            public bool BatchFirst;
            public double Clip;
        }

        private static OnnxTensor[] Recurrent(OnnxNode node, OnnxTensor[] inputs)
        {
            string op = node.OpType;
            int gates = op switch { "LSTM" => 4, "GRU" => 3, _ => 1 };
            string direction = String(node, "direction", "forward");
            if (direction is not ("forward" or "reverse" or "bidirectional")) throw new InvalidOperationException($"{op} has the unknown direction {direction}");

            OnnxTensor x = inputs[0], w = inputs[1], r = inputs[2];
            if (x.Rank != 3 || w.Rank != 3 || r.Rank != 3) throw new InvalidOperationException($"{op} needs an input, W and R of three dimensions");
            bool batchFirst = Int(node, "layout", 0) != 0;
            var layout = new RecurrentLayout
            {
                Gates = gates,
                BatchFirst = batchFirst,
                Steps = batchFirst ? x.Shape[1] : x.Shape[0],
                Batch = batchFirst ? x.Shape[0] : x.Shape[1],
                InputSize = x.Shape[2],
                Hidden = (int)Int(node, "hidden_size", r.Shape[2]),
                Directions = direction == "bidirectional" ? 2 : 1,
                Clip = node.Attributes.ContainsKey("clip") ? Float(node, "clip", 0) : double.PositiveInfinity
            };

            int hidden = layout.Hidden, directions = layout.Directions;
            if (w.Shape[0] != directions || w.Shape[1] != gates * hidden || w.Shape[2] != layout.InputSize)
                throw new InvalidOperationException($"W of {op} has the shape [{string.Join(", ", w.Shape)}], not [{directions}, {gates * hidden}, {layout.InputSize}]");
            if (r.Shape[0] != directions || r.Shape[1] != gates * hidden || r.Shape[2] != hidden)
                throw new InvalidOperationException($"R of {op} has the shape [{string.Join(", ", r.Shape)}], not [{directions}, {gates * hidden}, {hidden}]");

            OnnxTensor bias = Optional(inputs, 3), lengths = Optional(inputs, 4), initialH = Optional(inputs, 5);
            OnnxTensor initialC = op == "LSTM" ? Optional(inputs, 6) : null, peepholes = op == "LSTM" ? Optional(inputs, 7) : null;
            if (bias != null && bias.Length != directions * 2 * gates * hidden) throw new InvalidOperationException($"B of {op} needs {directions * 2 * gates * hidden} values");
            if (peepholes != null && peepholes.Length != directions * 3 * hidden) throw new InvalidOperationException($"P of {op} needs {directions * 3 * hidden} values");

            int[] steps = new int[layout.Batch];
            for (int b = 0; b < steps.Length; b++)
            {
                steps[b] = lengths == null ? layout.Steps : (int)lengths[b];
                if (steps[b] < 0 || steps[b] > layout.Steps) throw new InvalidOperationException($"The sequence length {steps[b]} of {op} is outside 0 to {layout.Steps}");
            }

            Func<double, double>[] functions = RecurrentActivations(node, op, directions);
            int perDirection = functions.Length / directions;

            int[] stateShape = batchFirst ? new[] { layout.Batch, directions, hidden } : new[] { directions, layout.Batch, hidden };
            int[] outputShape = batchFirst ? new[] { layout.Batch, layout.Steps, directions, hidden } : new[] { layout.Steps, directions, layout.Batch, hidden };
            float[] y = new float[OnnxTensor.Size(outputShape)], lastH = new float[OnnxTensor.Size(stateShape)], lastC = new float[lastH.Length];
            float[] input = x.ToFloats(), weights = w.ToFloats(), recurrence = r.ToFloats();
            float[] biases = bias?.ToFloats(), peephole = peepholes?.ToFloats(), h0 = initialH?.ToFloats(), c0 = initialC?.ToFloats();

            for (int d = 0; d < directions; d++)
            {
                bool reverse = direction == "reverse" || d == 1;
                var cell = new RecurrentCell
                {
                    Layout = layout,
                    Weights = weights.AsMemory(d * gates * hidden * layout.InputSize, gates * hidden * layout.InputSize),
                    Recurrence = recurrence.AsMemory(d * gates * hidden * hidden, gates * hidden * hidden),
                    InputBias = biases?.AsMemory(d * 2 * gates * hidden, gates * hidden) ?? new float[gates * hidden],
                    RecurrentBias = biases?.AsMemory(((d * 2) + 1) * gates * hidden, gates * hidden) ?? new float[gates * hidden],
                    Peepholes = peephole?.AsMemory(d * 3 * hidden, 3 * hidden),
                    Functions = functions.AsMemory(d * perDirection, perDirection),
                    InputForget = Int(node, "input_forget", 0) != 0,
                    LinearBeforeReset = Int(node, "linear_before_reset", 0) != 0
                };

                for (int b = 0; b < layout.Batch; b++)
                {
                    int state = StateOffset(layout, d, b);
                    float[] h = h0 == null ? new float[hidden] : h0.AsSpan(state, hidden).ToArray();
                    float[] c = c0 == null ? new float[hidden] : c0.AsSpan(state, hidden).ToArray();
                    for (int s = 0; s < steps[b]; s++)
                    {
                        int t = reverse ? steps[b] - 1 - s : s;
                        int inputOffset = (batchFirst ? (b * layout.Steps) + t : (t * layout.Batch) + b) * layout.InputSize;
                        ReadOnlySpan<float> xt = input.AsSpan(inputOffset, layout.InputSize);
                        switch (op)
                        {
                            case "LSTM":
                                cell.Lstm(xt, h, c);
                                break;
                            case "GRU":
                                cell.Gru(xt, h);
                                break;
                            default:
                                cell.Rnn(xt, h);
                                break;
                        }

                        int outputOffset = (batchFirst ? (((b * layout.Steps) + t) * directions) + d : (((t * directions) + d) * layout.Batch) + b) * hidden;
                        h.CopyTo(y, outputOffset);
                    }

                    h.CopyTo(lastH, state);
                    c.CopyTo(lastC, state);
                }
            }

            var outputs = new List<OnnxTensor> { new OnnxTensor(y, outputShape), new OnnxTensor(lastH, stateShape) };
            if (op == "LSTM") outputs.Add(new OnnxTensor(lastC, stateShape));
            return outputs.ToArray();
        }

        /// <summary>
        /// Where the state of batch entry <paramref name="b"/> in direction <paramref name="d"/> starts in initial_h, Y_h,
        /// initial_c and Y_c
        /// </summary>
        private static int StateOffset(RecurrentLayout layout, int d, int b) =>
            (layout.BatchFirst ? (b * layout.Directions) + d : (d * layout.Batch) + b) * layout.Hidden;

        /// <summary>
        /// The activations of every direction (f, g, h for LSTM; f, g for GRU; f for RNN), with activation_alpha and
        /// activation_beta consumed in order by the functions that take them
        /// </summary>
        private static Func<double, double>[] RecurrentActivations(OnnxNode node, string op, int directions)
        {
            string[] defaults = op switch
            {
                "LSTM" => new[] { "Sigmoid", "Tanh", "Tanh" },
                "GRU" => new[] { "Sigmoid", "Tanh" },
                _ => new[] { "Tanh" }
            };

            string[] names = node.Attributes.TryGetValue("activations", out OnnxAttribute attribute) && attribute.Strings.Count > 0
                ? attribute.Strings.ToArray()
                : Enumerable.Repeat(defaults, directions).SelectMany(x => x).ToArray();
            if (names.Length == defaults.Length && directions == 2) names = names.Concat(names).ToArray();
            if (names.Length != defaults.Length * directions)
                throw new InvalidOperationException($"{op} needs {defaults.Length * directions} activations, not {names.Length}");

            float[] alphas = node.Attributes.TryGetValue("activation_alpha", out OnnxAttribute a) ? a.Floats.ToArray() : Array.Empty<float>();
            float[] betas = node.Attributes.TryGetValue("activation_beta", out OnnxAttribute be) ? be.Floats.ToArray() : Array.Empty<float>();
            int nextAlpha = 0, nextBeta = 0;
            double Alpha(double fallback) => nextAlpha < alphas.Length ? alphas[nextAlpha++] : fallback;
            double Beta(double fallback) => nextBeta < betas.Length ? betas[nextBeta++] : fallback;

            var functions = new Func<double, double>[names.Length];
            for (int i = 0; i < names.Length; i++)
            {
                switch (names[i].ToUpperInvariant())
                {
                    case "SIGMOID":
                        functions[i] = v => 1 / (1 + Math.Exp(-v));
                        break;
                    case "TANH":
                        functions[i] = Math.Tanh;
                        break;
                    case "RELU":
                        functions[i] = v => v > 0 ? v : 0;
                        break;
                    case "AFFINE":
                    {
                        double alpha = Alpha(1), beta = Beta(0);
                        functions[i] = v => (alpha * v) + beta;
                        break;
                    }

                    case "LEAKYRELU":
                    {
                        double alpha = Alpha(0.01f);
                        functions[i] = v => v < 0 ? alpha * v : v;
                        break;
                    }

                    case "THRESHOLDEDRELU":
                    {
                        double alpha = Alpha(1);
                        functions[i] = v => v > alpha ? v : 0;
                        break;
                    }

                    case "SCALEDTANH":
                    {
                        double alpha = Alpha(1), beta = Beta(1);
                        functions[i] = v => alpha * Math.Tanh(beta * v);
                        break;
                    }

                    case "HARDSIGMOID":
                    {
                        double alpha = Alpha(0.2f), beta = Beta(0.5f);
                        functions[i] = v => Math.Max(0, Math.Min(1, (alpha * v) + beta));
                        break;
                    }

                    case "ELU":
                    {
                        double alpha = Alpha(1);
                        functions[i] = v => v < 0 ? alpha * (Math.Exp(v) - 1) : v;
                        break;
                    }

                    case "SOFTSIGN":
                        functions[i] = v => v / (1 + Math.Abs(v));
                        break;
                    case "SOFTPLUS":
                        functions[i] = v => v > 0 ? v + Math.Log(1 + Math.Exp(-v)) : Math.Log(1 + Math.Exp(v));
                        break;
                    default:
                        throw new NotSupportedException($"{op} with the activation {names[i]} is not supported");
                }
            }

            return functions;
        }

        /// <summary>
        /// The weights of one direction of a recurrent node and the step of each operator; the states are updated in place
        /// </summary>
        private sealed class RecurrentCell
        {
            public RecurrentLayout Layout;
            public ReadOnlyMemory<float> Weights;
            public ReadOnlyMemory<float> Recurrence;
            public ReadOnlyMemory<float> InputBias;
            public ReadOnlyMemory<float> RecurrentBias;
            public ReadOnlyMemory<float>? Peepholes;
            public ReadOnlyMemory<Func<double, double>> Functions;
            public bool InputForget;
            public bool LinearBeforeReset;

            /// <summary>
            /// it = f(Xt·Wiᵀ + Ht-1·Riᵀ + Pi ⊙ Ct-1 + Wbi + Rbi), ft likewise (or 1 - it with input_forget),
            /// ct = g(Xt·Wcᵀ + Ht-1·Rcᵀ + Wbc + Rbc), Ct = ft ⊙ Ct-1 + it ⊙ ct,
            /// ot = f(Xt·Woᵀ + Ht-1·Roᵀ + Po ⊙ Ct + Wbo + Rbo), Ht = ot ⊙ h(Ct)
            /// </summary>
            public void Lstm(ReadOnlySpan<float> x, float[] h, float[] c)
            {
                int hidden = this.Layout.Hidden;
                double[] pre = this.Preactivations(x, h, this.Layout.Gates);
                ReadOnlySpan<float> peepholes = this.Peepholes.HasValue ? this.Peepholes.Value.Span : default;
                ReadOnlySpan<Func<double, double>> functions = this.Functions.Span;
                Func<double, double> f = functions[0], g = functions[1], output = functions[2];
                for (int k = 0; k < hidden; k++)
                {
                    double previous = c[k];
                    double inputGate = f(this.Clip(pre[k] + (peepholes.IsEmpty ? 0 : peepholes[k] * previous)));
                    double forgetGate = this.InputForget ? 1 - inputGate : f(this.Clip(pre[(2 * hidden) + k] + (peepholes.IsEmpty ? 0 : peepholes[(2 * hidden) + k] * previous)));
                    double candidate = g(this.Clip(pre[(3 * hidden) + k]));
                    float cell = (float)((forgetGate * previous) + (inputGate * candidate));
                    double outputGate = f(this.Clip(pre[hidden + k] + (peepholes.IsEmpty ? 0 : peepholes[hidden + k] * cell)));
                    c[k] = cell;
                    h[k] = (float)(outputGate * output(cell));
                }
            }

            /// <summary>
            /// zt = f(Xt·Wzᵀ + Ht-1·Rzᵀ + Wbz + Rbz), rt likewise, ht = g(Xt·Whᵀ + (rt ⊙ Ht-1)·Rhᵀ + Rbh + Wbh), or with
            /// linear_before_reset ht = g(Xt·Whᵀ + rt ⊙ (Ht-1·Rhᵀ + Rbh) + Wbh), Ht = (1 - zt) ⊙ ht + zt ⊙ Ht-1
            /// </summary>
            public void Gru(ReadOnlySpan<float> x, float[] h)
            {
                int hidden = this.Layout.Hidden;
                double[] inputs = Product(x, this.Weights.Span, this.InputBias.Span, 3 * hidden);

                // the reset and update gates read Ht-1·Rᵀ; the hidden gate does only with linear_before_reset
                double[] recurrent = Product(h, this.Recurrence.Span, this.RecurrentBias.Span, this.LinearBeforeReset ? 3 * hidden : 2 * hidden);
                ReadOnlySpan<Func<double, double>> functions = this.Functions.Span;
                Func<double, double> f = functions[0], g = functions[1];
                var update = new double[hidden];
                var reset = new double[hidden];
                for (int k = 0; k < hidden; k++)
                {
                    update[k] = f(this.Clip(inputs[k] + recurrent[k]));
                    reset[k] = f(this.Clip(inputs[hidden + k] + recurrent[hidden + k]));
                }

                double[] candidate;
                if (this.LinearBeforeReset)
                {
                    candidate = new double[hidden];
                    for (int k = 0; k < hidden; k++) candidate[k] = inputs[(2 * hidden) + k] + (reset[k] * recurrent[(2 * hidden) + k]);
                }
                else
                {
                    var gated = new float[hidden];
                    for (int k = 0; k < hidden; k++) gated[k] = (float)(reset[k] * h[k]);
                    ReadOnlySpan<float> rh = this.Recurrence.Span.Slice(2 * hidden * hidden, hidden * hidden);
                    candidate = Product(gated, rh, this.RecurrentBias.Span.Slice(2 * hidden, hidden), hidden);
                    for (int k = 0; k < hidden; k++) candidate[k] += inputs[(2 * hidden) + k];
                }

                for (int k = 0; k < hidden; k++)
                {
                    double next = g(this.Clip(candidate[k]));
                    h[k] = (float)(((1 - update[k]) * next) + (update[k] * h[k]));
                }
            }

            /// <summary>
            /// Ht = f(Xt·Wiᵀ + Ht-1·Riᵀ + Wbi + Rbi)
            /// </summary>
            public void Rnn(ReadOnlySpan<float> x, float[] h)
            {
                double[] pre = this.Preactivations(x, h, 1);
                Func<double, double> f = this.Functions.Span[0];
                for (int k = 0; k < h.Length; k++) h[k] = (float)f(this.Clip(pre[k]));
            }

            private double Clip(double value) => Math.Clamp(value, -this.Layout.Clip, this.Layout.Clip);

            /// <summary>
            /// Xt·Wᵀ + Wb + Ht-1·Rᵀ + Rb for every gate
            /// </summary>
            private double[] Preactivations(ReadOnlySpan<float> x, float[] h, int gates)
            {
                int rows = gates * this.Layout.Hidden;
                double[] result = Product(x, this.Weights.Span, this.InputBias.Span, rows);
                double[] recurrent = Product(h, this.Recurrence.Span, this.RecurrentBias.Span, rows);
                for (int j = 0; j < rows; j++) result[j] += recurrent[j];
                return result;
            }

            /// <summary>
            /// v·Mᵀ + bias for the first <paramref name="rows"/> rows of the row-major matrix M
            /// </summary>
            private static double[] Product(ReadOnlySpan<float> v, ReadOnlySpan<float> matrix, ReadOnlySpan<float> bias, int rows)
            {
                var result = new double[rows];
                int width = v.Length;
                for (int j = 0; j < rows; j++)
                {
                    ReadOnlySpan<float> row = matrix.Slice(j * width, width);
                    double sum = bias[j];
                    for (int k = 0; k < width; k++) sum += (double)v[k] * row[k];
                    result[j] = sum;
                }

                return result;
            }
        }
    }
}
