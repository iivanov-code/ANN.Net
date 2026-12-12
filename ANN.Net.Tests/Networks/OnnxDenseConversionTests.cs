using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Matrix;
using Xunit;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Imported multilayer perceptrons become matrix networks that compute what the ONNX graph computes and train further
    /// </summary>
    public class OnnxDenseConversionTests
    {
        private const int FLOAT = 1;

        private static float[] Values(int seed, int count)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray();
        }

        private static float[][] Samples(int seed, int count, int size) => Enumerable.Range(0, count).Select(i => Values(seed + i, size)).ToArray();

        /// <summary>
        /// What PyTorch exports for Flatten, Linear, ReLU, Linear, LeakyReLU, and a MatMul with a bias whose logits an
        /// optional activation follows
        /// </summary>
        private static byte[] PyTorchStyle(string lastActivation = null, float leakySlope = 0.01f)
        {
            var graph = new G();
            string flat = graph.Node("Flatten", new[] { "input" }, G.IntAttribute("axis", 1));
            string first = graph.Node("Gemm", new[] { flat, graph.FloatTensor("w1", Values(1, 5 * 6), 5, 6), graph.FloatTensor("b1", Values(2, 5), 5) },
                                      G.Attributes(G.IntAttribute("transB", 1)));
            string hidden = graph.Node("Relu", new[] { first });
            string second = graph.Node("Gemm", new[] { hidden, graph.FloatTensor("w2", Values(3, 5 * 4), 5, 4), graph.FloatTensor("b2", new[] { -0.4f }, 1) },
                                       G.Attributes(G.FloatAttribute("alpha", 0.5f), G.FloatAttribute("beta", 2f)));
            string leaky = graph.Node("LeakyRelu", new[] { second }, G.FloatAttribute("alpha", leakySlope));
            string dropout = graph.Node("Identity", new[] { leaky });
            string third = graph.Node("MatMul", new[] { dropout, graph.FloatTensor("w3", Values(5, 4 * 3), 4, 3) });
            string biased = graph.Node("Add", new[] { graph.FloatTensor("b3", Values(6, 3), 1, 3), third });
            string output = lastActivation == null ? biased : graph.Node(lastActivation, new[] { biased });
            return graph.ToModel(new[] { ("input", FLOAT, new long[] { -1, 2, 3 }) }, new[] { (output, FLOAT) }, 13);
        }

        private static void AssertSame(OnnxModel model, IMatrixNetwork network, int size)
        {
            float[][] samples = Samples(10, 6, size);
            float[][] expected = model.PropagateBatch(samples);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected[s] }, new[] { actual }, $"sample {s}", 1e-5f);
            }
        }

        [Fact]
        public void PyTorchStyleModel_ComputesWhatTheGraphComputes()
        {
            OnnxModel model = OnnxImporter.Load(PyTorchStyle());
            IMatrixNetwork network = OnnxImporter.ToMatrixNetwork(model);

            Assert.Equal((6 * 5) + 5 + (5 * 4) + 4 + (4 * 3) + 3, network.ParameterCount);
            AssertSame(model, network, 6);
        }

        [Theory]
        [InlineData("Sigmoid")]
        [InlineData("Tanh")]
        [InlineData("Softsign")]
        [InlineData("Softplus")]
        [InlineData("Identity")]
        [InlineData("Softmax")]
        public void LastActivation_ConvertsToTheMatchingFunction(string activation)
        {
            OnnxModel model = OnnxImporter.Load(PyTorchStyle(activation));
            AssertSame(model, OnnxImporter.ToMatrixNetwork(model), 6);
        }

        [Fact]
        public void PReLUSlope_ConvertsToParametricReLU()
        {
            OnnxModel model = OnnxImporter.Load(PyTorchStyle(leakySlope: 0.25f));
            AssertSame(model, OnnxImporter.ToMatrixNetwork(model), 6);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void ExportedMatrixNetwork_ComesBackWithTheSameOutputs(bool softMax)
        {
            IMatrixNetwork original = NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = 4,
                IdentityGenerator = new IncrementalGenerator(),
                OutputApplySoftMax = softMax,
                InputSettings = new InputLayerSettings { NeuronsCount = 5, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Sigmoid, InitializationType = WeightInitType.Xavier }
            },
            new RecurrentLayerSettings
            {
                NeuronsCount = 7, LayersCount = 2, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, InitializationType = WeightInitType.Xavier
            });

            IMatrixNetwork imported = OnnxImporter.ToMatrixNetwork(OnnxImporter.Load(OnnxExporter.Export(original)));

            Assert.Equal(original.ParameterCount, imported.ParameterCount);
            foreach (float[] sample in Samples(20, 5, 5))
            {
                Quad[] input = sample.Select(x => (Quad)x).ToArray();
                float[] expected = original.Propagate(input).Select(x => (float)x).ToArray();
                float[] actual = imported.Propagate(input).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected }, new[] { actual }, "round trip", 1e-5f);
            }
        }

        [Fact]
        public void ConvertedNetwork_TrainsFurther()
        {
            OnnxModel model = OnnxImporter.Load(PyTorchStyle("Sigmoid"));
            IMatrixNetwork network = OnnxImporter.ToMatrixNetwork(model, OptimizerTypes.Adam, LossFunctionTypes.Squared);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;

            Quad[][] inputs = Samples(30, 16, 6).Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            Quad[][] targets = inputs.Select(x => new Quad[] { x[0] > 0 ? 1 : 0, x[1] > 0 ? 1 : 0, 0.5f }).ToArray();

            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 300; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first / 4, $"loss went from {first} to {last}");
            // the source model is untouched
            Assert.NotEqual(model.PropagateBatch(new[] { Values(30, 6) })[0], network.Propagate(inputs[0]).Select(x => (float)x).ToArray());
        }

        private static float[] Range(int seed, int count, float scale, float offset = 0) => OnnxRuntimeRunner.Values(seed, count, scale, offset);

        private static string BatchNorm(G graph, string x, int features, int seed, float epsilon) =>
            graph.Node("BatchNormalization", new[]
            {
                x,
                graph.FloatTensor("scale", Range(seed, features, 0.5f, 1f), features),
                graph.FloatTensor("bias", Range(seed + 1, features, 0.5f), features),
                graph.FloatTensor("mean", Range(seed + 2, features, 0.5f), features),
                graph.FloatTensor("var", Range(seed + 3, features, 0.4f, 0.8f), features)
            }, G.FloatAttribute("epsilon", epsilon));

        /// <summary>
        /// Asserts that the network computes what ONNX Runtime computes for the model on samples of the given shape
        /// </summary>
        private static MatrixNetwork AssertConverts(byte[] model, params long[] sampleShape)
        {
            var network = (MatrixNetwork)OnnxImporter.ToMatrixNetwork(OnnxImporter.Load(model));
            int size = (int)sampleShape.Aggregate(1L, (a, b) => a * b);
            float[][] samples = Samples(40, 5, size);
            float[][] expected = OnnxRuntimeRunner.RunBatch(model, samples, sampleShape);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected[s] }, new[] { actual }, $"sample {s}", 1e-5f);
            }

            return network;
        }

        /// <summary>
        /// x.view(x.size(0), -1) → Linear → BatchNorm1d → ReLU → Linear → BatchNorm1d → Hardsigmoid → Linear → Softmax:
        /// the batch normalizations fold into the layers before them
        /// </summary>
        [Fact]
        public void BatchNormalizationAndViewOfTheBatchSize_Convert()
        {
            var g = new G();
            string size = g.Node("Gather", new[] { g.Node("Shape", new[] { "input" }), g.Int64Tensor("zero", new long[] { 0 }) }, G.IntAttribute("axis", 0));
            string shape = g.Node("Concat", new[] { g.Node("Unsqueeze", new[] { size, g.Int64Tensor("axes", new long[] { 0 }, 1) }), g.Int64Tensor("rest", new long[] { -1 }, 1) },
                                  G.IntAttribute("axis", 0));
            string x = g.Node("Reshape", new[] { "input", shape });
            x = g.Node("Gemm", new[] { x, g.FloatTensor("w1", Range(1, 5 * 6, 0.6f), 5, 6), g.FloatTensor("b1", Range(2, 5, 0.3f), 5) }, G.IntAttribute("transB", 1));
            x = g.Node("Relu", new[] { BatchNorm(g, x, 5, 3, 1e-3f) });
            x = g.Node("Gemm", new[] { x, g.FloatTensor("w2", Range(7, 4 * 5, 0.6f), 4, 5) }, G.IntAttribute("transB", 1));
            x = g.Node("HardSigmoid", new[] { BatchNorm(g, x, 4, 8, 1e-5f) }, G.Attributes(G.FloatAttribute("alpha", 1f / 6), G.FloatAttribute("beta", 0.5f)));
            x = g.Node("Add", new[] { g.Node("MatMul", new[] { x, g.FloatTensor("w3", Range(12, 4 * 3, 0.6f), 4, 3) }), g.FloatTensor("b3", Range(13, 3, 0.3f), 3) });
            x = g.Node("Softmax", new[] { x }, G.IntAttribute("axis", -1));
            byte[] model = g.ToModel(new[] { ("input", FLOAT, new long[] { -1, 2, 3 }) }, new[] { (x, FLOAT) }, 13);

            MatrixNetwork network = AssertConverts(model, 2, 3);

            Assert.Equal((6 * 5) + 5 + (5 * 4) + 4 + (4 * 3) + 3, network.ParameterCount);
            Assert.Equal(new[] { ActivationTypes.RELU, ActivationTypes.HardSigmoid, ActivationTypes.Identity }, network.Layers.Select(l => l.Activation));
        }

        [Theory]
        [InlineData("squeeze")]
        [InlineData("reshape")]
        public void FlatteningReshapes_Convert(string kind)
        {
            var g = new G();
            string x = kind == "squeeze"
                ? g.Node("Squeeze", new[] { "input", g.Int64Tensor("axes", new long[] { 1 }, 1) })
                : g.Node("Reshape", new[] { "input", g.Int64Tensor("shape", new long[] { -1, 6 }, 2) });
            x = g.Node("Gemm", new[] { x, g.FloatTensor("w", Range(1, 6 * 3, 0.6f), 6, 3) });
            x = g.Node("Reshape", new[] { x, g.Int64Tensor("shape", new long[] { 0, -1 }, 2) });
            byte[] model = g.ToModel(new[] { ("input", FLOAT, new long[] { -1, 1, 6 }) }, new[] { (x, FLOAT) }, 13);

            AssertConverts(model, 1, 6);
        }

        /// <summary>
        /// The activations a single ONNX node or a small elementwise graph computes, as PyTorch exports nn.SiLU,
        /// nn.GELU(approximate="tanh"), nn.Hardsigmoid, nn.PReLU, nn.Softshrink and nn.Tanhshrink
        /// </summary>
        [Theory]
        [InlineData("HardSigmoid", ActivationTypes.HardSigmoid)]
        [InlineData("Gelu", ActivationTypes.GELU)]
        [InlineData("PRelu", ActivationTypes.ParametricRELU)]
        [InlineData("Shrink", ActivationTypes.SoftShrink)]
        [InlineData("HardShrink", ActivationTypes.HardShrink)]
        [InlineData("SiLU", ActivationTypes.SWISH)]
        [InlineData("Tanhshrink", ActivationTypes.TanHShrink)]
        [InlineData("GeluTanhGraph", ActivationTypes.GELU)]
        public void MoreActivations_Convert(string kind, ActivationTypes expected)
        {
            var g = new G();
            string x = g.Node("Gemm", new[] { "input", g.FloatTensor("w", Range(1, 4 * 3, 1.5f), 4, 3), g.FloatTensor("b", Range(2, 3, 0.5f), 3) });
            x = kind switch
            {
                "HardSigmoid" => g.Node("HardSigmoid", new[] { x }, G.Attributes(G.FloatAttribute("alpha", 1f / 6), G.FloatAttribute("beta", 0.5f))),
                "Gelu" => g.Node("Gelu", new[] { x }, G.StringAttribute("approximate", "tanh")),
                "PRelu" => g.Node("PRelu", new[] { x, g.FloatTensor("slope", new[] { 0.25f }, 1) }),
                "Shrink" => g.Node("Shrink", new[] { x }, G.Attributes(G.FloatAttribute("lambd", 0.5f), G.FloatAttribute("bias", 0.5f))),
                "HardShrink" => g.Node("Shrink", new[] { x }, G.FloatAttribute("lambd", 0.5f)),
                "SiLU" => g.Node("Mul", new[] { x, g.Node("Sigmoid", new[] { x }) }),
                "Tanhshrink" => g.Node("Sub", new[] { x, g.Node("Tanh", new[] { x }) }),
                _ => GeluTanh(g, x)
            };

            byte[] model = g.ToModel(new[] { ("input", FLOAT, new long[] { -1, 4 }) }, new[] { (x, FLOAT) }, 20);
            MatrixNetwork network = AssertConverts(model, 4);

            Assert.Equal(expected, network.Layers.Single().Activation);
        }

        /// <summary>
        /// 0.5 x (1 + tanh(sqrt(2 / π) (x + 0.044715 x³))), as exporters before opset 20 write GELU with the tanh approximation
        /// </summary>
        private static string GeluTanh(G g, string x)
        {
            string Scalar(float value) => g.FloatTensor("c", new[] { value });
            string cube = g.Node("Mul", new[] { g.Node("Pow", new[] { x, Scalar(3) }), Scalar(0.044715f) });
            string inner = g.Node("Mul", new[] { g.Node("Add", new[] { x, cube }), Scalar(MathF.Sqrt(2 / MathF.PI)) });
            string half = g.Node("Mul", new[] { x, Scalar(0.5f) });
            return g.Node("Mul", new[] { half, g.Node("Add", new[] { g.Node("Tanh", new[] { inner }), Scalar(1) }) });
        }

        public static IEnumerable<object[]> UnconvertibleWithReason()
        {
            static object[] Case(string label, string expected, Func<G, string> build, long[] shape = null, long opset = 13)
            {
                var graph = new G();
                string output = build(graph);
                return new object[] { label, expected, graph.ToModel(new[] { ("x", FLOAT, shape ?? new long[] { -1, 4 }) }, new[] { (output, FLOAT) }, opset) };
            }

            static string Gemm(G g, string x) => g.Node("Gemm", new[] { x, g.FloatTensor("w", Values(1, 4 * 3), 4, 3) });

            yield return Case("batch normalization after the activation", "before its activation", g => BatchNorm(g, g.Node("Relu", new[] { Gemm(g, "x") }), 3, 1, 1e-5f));
            yield return Case("batch normalization in training mode", "inference", g =>
                g.Node("BatchNormalization", new[]
                {
                    Gemm(g, "x"), g.FloatTensor("s", Values(1, 3), 3), g.FloatTensor("b", Values(2, 3), 3), g.FloatTensor("m", Values(3, 3), 3), g.FloatTensor("v", Range(4, 3, 0.2f, 1f), 3)
                }, G.IntAttribute("training_mode", 1)), opset: 15);
            yield return Case("reshape of the batch", "flattening", g => g.Node("Reshape", new[] { Gemm(g, "x"), g.Int64Tensor("s", new long[] { 1, -1 }, 2) }));
            yield return Case("reshape to more axes", "flattening", g => g.Node("Reshape", new[] { "x", g.Int64Tensor("s", new long[] { -1, 2, 2 }, 3) }));
            yield return Case("squeeze of the batch", "after the batch", g => Gemm(g, g.Node("Squeeze", new[] { "x", g.Int64Tensor("a", new long[] { 0 }, 1) })), new long[] { 1, 4 });
            yield return Case("exact GELU", "tanh approximation", g => g.Node("Gelu", new[] { Gemm(g, "x") }), opset: 20);
            yield return Case("other hard sigmoid", "alpha", g => g.Node("HardSigmoid", new[] { Gemm(g, "x") }));
            yield return Case("elementwise function that is no activation", "no activation", g =>
            {
                string y = Gemm(g, "x");
                return g.Node("Mul", new[] { y, g.Node("Mul", new[] { y, y }) });
            });
            yield return Case("convolution", "not part", g => g.Node("Conv", new[] { "x", g.FloatTensor("k", Values(1, 8), 2, 1, 2, 2) }), new long[] { 1, 1, 3, 3 });
        }

        [Theory]
        [MemberData(nameof(UnconvertibleWithReason))]
        public void OtherGraphs_AreRejectedWithTheReason(string label, string expected, byte[] model)
        {
            OnnxModel loaded = OnnxImporter.Load(model);
            var exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToMatrixNetwork(loaded));
            Assert.True(exception.Message.Contains(expected, StringComparison.OrdinalIgnoreCase), $"{label}: {exception.Message}");
        }

        public static IEnumerable<object[]> Unconvertible()
        {
            static byte[] Model(Func<G, string> build, long[] shape = null)
            {
                var graph = new G();
                string output = build(graph);
                return graph.ToModel(new[] { ("x", FLOAT, shape ?? new long[] { -1, 4 }) }, new[] { (output, FLOAT) }, 13);
            }

            static string Weights(G graph, int rows, int columns) => graph.FloatTensor("w", Values(rows * columns, rows * columns), rows, columns);

            yield return new object[] { "convolution", Model(g => g.Node("Conv", new[] { "x", g.FloatTensor("k", Values(1, 8), 2, 1, 2, 2) }), new long[] { 1, 1, 3, 3 }) };
            yield return new object[] { "activation first", Model(g => g.Node("Gemm", new[] { g.Node("Relu", new[] { "x" }), Weights(g, 4, 2) })) };
            yield return new object[] { "two activations", Model(g => g.Node("Tanh", new[] { g.Node("Relu", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) }) })) };
            yield return new object[] { "activated softmax", Model(g => g.Node("Softmax", new[] { g.Node("Relu", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) }) })) };
            yield return new object[] { "softmax over the batch", Model(g => g.Node("Softmax", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) }, G.IntAttribute("axis", 0))) };
            yield return new object[] { "activated division by the sum", Model(g =>
            {
                string relu = g.Node("Relu", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) });
                return g.Node("Div", new[] { relu, g.Node("MatMul", new[] { relu, g.FloatTensor("ones", new[] { 1f, 1 }, 2, 1) }) });
            }) };
            yield return new object[] { "after the division", Model(g =>
            {
                string gemm = g.Node("Gemm", new[] { "x", Weights(g, 4, 2) });
                return g.Node("Relu", new[] { g.Node("Div", new[] { gemm, g.Node("MatMul", new[] { gemm, g.FloatTensor("ones", new[] { 1f, 1 }, 2, 1) }) }) });
            }) };
            yield return new object[] { "activated sum", Model(g => g.Node("Relu", new[] { g.Node("MatMul", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }), g.FloatTensor("ones", new[] { 1f, 1 }, 2, 1) }) })) };
            yield return new object[] { "reordered columns", Model(g => g.Node("Gemm", new[] { g.Node("Gather", new[] { "x", g.Int64Tensor("c", new long[] { 1, 0, 2, 3 }, 4) }, G.IntAttribute("axis", 1)), Weights(g, 4, 2) })) };
            yield return new object[] { "partial output", Model(g => g.Node("Gather", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }), g.Int64Tensor("c", new long[] { 1 }, 1) }, G.IntAttribute("axis", 1))) };
            yield return new object[] { "other slope", Model(g => g.Node("LeakyRelu", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) }, G.FloatAttribute("alpha", 0.2f))) };
            yield return new object[] { "transposed input", Model(g => g.Node("Gemm", new[] { "x", Weights(g, 2, 2) }, G.IntAttribute("transA", 1)), new long[] { 2, 2 }) };
            yield return new object[] { "mismatched layers", Model(g => g.Node("Gemm", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 3) }), Weights(g, 2, 2) })) };
            yield return new object[] { "residual", Model(g => g.Node("Add", new[] { "x", g.Node("Gemm", new[] { "x", Weights(g, 4, 4) }) })) };
            yield return new object[] { "unflattened", Model(g => g.Node("MatMul", new[] { "x", Weights(g, 3, 2) }), new long[] { -1, 2, 3 }) };
            yield return new object[] { "wide bias", Model(g => g.Node("Add", new[] { g.Node("MatMul", new[] { "x", Weights(g, 4, 2) }), g.FloatTensor("b", Values(1, 4), 2, 2) })) };
            yield return new object[] { "exponent", Model(g => g.Node("Exp", new[] { g.Node("Gemm", new[] { "x", Weights(g, 4, 2) }) })) };
        }

        [Theory]
        [MemberData(nameof(Unconvertible))]
        public void OtherGraphs_AreRejected(string label, byte[] model)
        {
            OnnxModel loaded = OnnxImporter.Load(model);
            var exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToMatrixNetwork(loaded));
            Assert.False(string.IsNullOrEmpty(exception.Message), label);
        }
    }
}
