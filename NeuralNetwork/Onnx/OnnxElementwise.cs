using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Elementwise functions that exporters write as several nodes, such as x · sigmoid(x) for swish or the tanh
    /// formula of GELU. The converters follow such nodes as one function of the value they start from and find the
    /// ANN.Net activation that computes the same function by comparing both at many points
    /// </summary>
    internal static class OnnxElementwise
    {
        private static readonly HashSet<string> Unary = new HashSet<string>(StringComparer.Ordinal)
        {
            "Relu", "Sigmoid", "Tanh", "Softplus", "Softsign", "Atan", "Sin", "Cos", "Exp", "Log", "Neg", "Abs", "Sqrt", "Reciprocal", "Erf",
            "LeakyRelu", "HardSigmoid", "HardSwish", "Gelu", "Shrink", "Elu", "Selu", "Celu", "Mish", "ThresholdedRelu", "Clip", "Cast", "PRelu"
        };

        private static readonly HashSet<string> Binary = new HashSet<string>(StringComparer.Ordinal)
        {
            "Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "Equal"
        };

        /// <summary>
        /// Points where the functions are compared: 0, where steps jump, and points between the knots of the
        /// piecewise activations
        /// </summary>
        private static readonly double[] Probes = new[] { 0d }.Concat(Enumerable.Range(-60, 121).Select(k => (k * 0.137) + 0.0123)).ToArray();

        public static bool IsElementwise(string opType) => Unary.Contains(opType) || Binary.Contains(opType);

        /// <summary>
        /// The function of a node whose runtime inputs are functions of one value: <paramref name="operands"/> holds the
        /// function of every input, or null for a constant, which must hold a single number. Null, with the reason,
        /// when the node is not an elementwise function of one number
        /// </summary>
        public static Func<double, double> Compose(OnnxNode node, IReadOnlyList<Func<double, double>> operands, IReadOnlyDictionary<string, OnnxTensor> constants, out string reason)
        {
            reason = null;
            var inputs = new Func<double, double>[node.Inputs.Count];
            for (int i = 0; i < inputs.Length; i++)
            {
                if (operands[i] != null || node.Inputs[i].Length == 0)
                {
                    inputs[i] = operands[i];
                    continue;
                }

                if (!constants.TryGetValue(node.Inputs[i], out OnnxTensor constant) || constant.Length == 0 || Enumerable.Range(0, constant.Length).Any(k => constant[k] != constant[0]))
                {
                    reason = "its constant operands must be single numbers";
                    return null;
                }

                double value = constant[0];
                inputs[i] = _ => value;
            }

            Func<double, double> x = inputs[0];
            if (Binary.Contains(node.OpType))
            {
                Func<double, double> y = inputs.Length > 1 ? inputs[1] : null;
                if (x == null || y == null)
                {
                    reason = "it needs two operands";
                    return null;
                }

                return node.OpType switch
                {
                    "Add" => v => x(v) + y(v),
                    "Sub" => v => x(v) - y(v),
                    "Mul" => v => x(v) * y(v),
                    "Div" => v => x(v) / y(v),
                    "Pow" => v => Math.Pow(x(v), y(v)),
                    "Max" => v => Math.Max(x(v), y(v)),
                    "Min" => v => Math.Min(x(v), y(v)),
                    "Greater" => v => x(v) > y(v) ? 1 : 0,
                    "GreaterOrEqual" => v => x(v) >= y(v) ? 1 : 0,
                    "Less" => v => x(v) < y(v) ? 1 : 0,
                    "LessOrEqual" => v => x(v) <= y(v) ? 1 : 0,
                    _ => v => x(v) == y(v) ? 1 : 0
                };
            }

            float alpha = OnnxConversion.Float(node, "alpha", node.OpType switch { "LeakyRelu" => 0.01f, "HardSigmoid" => 0.2f, "Elu" or "Celu" or "ThresholdedRelu" => 1f, _ => 1.67326319217681884765625f });
            float beta = OnnxConversion.Float(node, "beta", 0.5f);
            switch (node.OpType)
            {
                case "Relu": return v => Math.Max(0, x(v));
                case "Sigmoid": return v => Sigmoid(x(v));
                case "Tanh": return v => Math.Tanh(x(v));
                case "Softplus": return v => SoftPlus(x(v));
                case "Softsign": return v => x(v) / (1 + Math.Abs(x(v)));
                case "Atan": return v => Math.Atan(x(v));
                case "Sin": return v => Math.Sin(x(v));
                case "Cos": return v => Math.Cos(x(v));
                case "Exp": return v => Math.Exp(x(v));
                case "Log": return v => Math.Log(x(v));
                case "Neg": return v => -x(v);
                case "Abs": return v => Math.Abs(x(v));
                case "Sqrt": return v => Math.Sqrt(x(v));
                case "Reciprocal": return v => 1 / x(v);
                case "Erf": return v => Erf(x(v));
                case "Cast": return OnnxConversion.Int(node, "to", 1) is 1 or 11 ? x : null;
                case "LeakyRelu": return v => x(v) < 0 ? alpha * x(v) : x(v);
                case "PRelu": return inputs.Length > 1 && inputs[1] != null ? v => x(v) < 0 ? inputs[1](v) * x(v) : x(v) : null;
                case "HardSigmoid": return v => Math.Clamp((alpha * x(v)) + beta, 0, 1);
                case "HardSwish": return v => x(v) * Math.Clamp((x(v) / 6) + 0.5, 0, 1);
                case "Elu": return v => x(v) < 0 ? alpha * (Math.Exp(x(v)) - 1) : x(v);
                case "Celu": return v => Math.Max(0, x(v)) + Math.Min(0, alpha * (Math.Exp(x(v) / alpha) - 1));
                case "Selu":
                    float gamma = OnnxConversion.Float(node, "gamma", 1.05070102214813232421875f);
                    return v => gamma * (x(v) <= 0 ? alpha * (Math.Exp(x(v)) - 1) : x(v));
                case "Mish": return v => x(v) * Math.Tanh(SoftPlus(x(v)));
                case "ThresholdedRelu": return v => x(v) > alpha ? x(v) : 0;
                case "Gelu":
                    return OnnxConversion.String(node, "approximate", "none") == "tanh"
                        ? v => 0.5 * x(v) * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (x(v) + (0.044715 * x(v) * x(v) * x(v)))))
                        : v => 0.5 * x(v) * (1 + Erf(x(v) / Math.Sqrt(2)));
                case "Shrink":
                    float lambd = OnnxConversion.Float(node, "lambd", 0.5f), bias = OnnxConversion.Float(node, "bias", 0f);
                    return v => x(v) < -lambd ? x(v) + bias : x(v) > lambd ? x(v) - bias : 0;
                case "Clip":
                    double low = inputs.Length > 1 && inputs[1] != null ? inputs[1](0) : OnnxConversion.Float(node, "min", float.MinValue);
                    double high = inputs.Length > 2 && inputs[2] != null ? inputs[2](0) : OnnxConversion.Float(node, "max", float.MaxValue);
                    return v => Math.Clamp(x(v), low, high);
                default:
                    reason = "it is not an elementwise function";
                    return null;
            }
        }

        /// <summary>
        /// The ANN.Net activation that computes <paramref name="function"/>: Identity when the function gives its
        /// input back, null when none does
        /// </summary>
        public static ActivationTypes? Match(Func<double, double> function)
        {
            double[] values = Probes.Select(function).ToArray();
            if (Same(values, Probes)) return ActivationTypes.Identity;

            foreach (ActivationTypes type in Enum.GetValues<ActivationTypes>())
            {
                if (type is ActivationTypes.SoftMax or ActivationTypes.BReLU or ActivationTypes.Identity) continue;

                IActivationFunction activation = Utils.NetworkUtils.GetActivation(type);
                double[] expected = Probes.Select(p =>
                {
                    Quad value = (float)p;
                    return (double)(float)activation.Activation(ref value);
                }).ToArray();
                if (Same(values, expected)) return type;
            }

            return null;
        }

        private static bool Same(double[] actual, double[] expected)
        {
            for (int i = 0; i < actual.Length; i++)
            {
                if (!(Math.Abs(actual[i] - expected[i]) <= 1e-5 * Math.Max(1, Math.Abs(expected[i])))) return false;
            }

            return true;
        }

        private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

        private static double SoftPlus(double x) => x > 0 ? x + Math.Log(1 + Math.Exp(-x)) : Math.Log(1 + Math.Exp(x));

        /// <summary>
        /// The error function, to 1.2e-7 (Numerical Recipes, erfc by Chebyshev fitting)
        /// </summary>
        private static double Erf(double x)
        {
            double z = Math.Abs(x);
            double t = 1 / (1 + (0.5 * z));
            double polynomial = -(z * z) - 1.26551223 + (t * (1.00002368 + (t * (0.37409196 + (t * (0.09678418 + (t * (-0.18628806 + (t * (0.27886807
                              + (t * (-1.13520398 + (t * (1.48851587 + (t * (-0.82215223 + (t * 0.17087277)))))))))))))))));
            double complement = t * Math.Exp(polynomial);
            return x >= 0 ? 1 - complement : complement - 1;
        }
    }
}
