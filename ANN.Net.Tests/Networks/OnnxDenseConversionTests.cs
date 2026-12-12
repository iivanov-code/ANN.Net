using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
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
