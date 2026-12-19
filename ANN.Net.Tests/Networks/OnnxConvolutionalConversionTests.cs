using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Onnx;
using ANN.Net.Serialization;
using ANN.Net.Tests.Convolutional;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeRunner;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Imported convolutional networks, built here in the shapes PyTorch and Keras export them, become convolutional
    /// networks that compute what ONNX Runtime computes for the graph and train further
    /// </summary>
    public class OnnxConvolutionalConversionTests
    {
        private const int FLOAT = 1;

        private static byte[] Model(G graph, string output, long[] inputShape, long opset = 13) =>
            graph.ToModel(new[] { ("input", FLOAT, inputShape) }, new[] { (output, FLOAT) }, opset);

        private static Action<ProtoWriter> Ints(string name, params long[] values) => G.IntsAttribute(name, values);

        /// <summary>
        /// A Conv node with random weights of shape [filters, channels / groups, kernel...] and an optional bias
        /// </summary>
        private static string Conv(G graph, string x, int channels, int filters, int[] kernel, int seed, bool bias = true, int groups = 1, params Action<ProtoWriter>[] attributes)
        {
            long[] shape = new long[] { filters, channels / groups }.Concat(kernel.Select(k => (long)k)).ToArray();
            int count = (int)shape.Aggregate(1L, (a, b) => a * b);
            var inputs = new List<string> { x, graph.FloatTensor("w", Values(seed, count, 0.6f), shape) };
            if (bias) inputs.Add(graph.FloatTensor("b", Values(seed + 1, filters, 0.3f), filters));
            var all = attributes.Append(Ints("kernel_shape", kernel.Select(k => (long)k).ToArray()));
            if (groups != 1) all = all.Append(G.IntAttribute("group", groups));
            return graph.Node("Conv", inputs.ToArray(), G.Attributes(all.ToArray()));
        }

        private static string BatchNorm(G graph, string x, int channels, int seed, float epsilon = 1e-5f)
        {
            return graph.Node("BatchNormalization", new[]
            {
                x,
                graph.FloatTensor("scale", Values(seed, channels, 0.5f, 1f), channels),
                graph.FloatTensor("bias", Values(seed + 1, channels, 0.5f), channels),
                graph.FloatTensor("mean", Values(seed + 2, channels, 0.5f), channels),
                graph.FloatTensor("var", Values(seed + 3, channels, 0.4f, 0.8f), channels)
            }, G.FloatAttribute("epsilon", epsilon));
        }

        private static string Gemm(G graph, string x, int inputs, int outputs, int seed) =>
            graph.Node("Gemm", new[] { x, graph.FloatTensor("w", Values(seed, inputs * outputs, 0.5f), outputs, inputs), graph.FloatTensor("b", Values(seed + 1, outputs, 0.2f), outputs) },
                       G.IntAttribute("transB", 1));

        /// <summary>
        /// Asserts that the converted network computes what ONNX Runtime computes for <paramref name="model"/>
        /// </summary>
        private static IConvolutionalNetwork AssertConverts(byte[] model, params long[] sampleShape)
        {
            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            AssertSame(model, network, sampleShape);
            return network;
        }

        private static void AssertSame(byte[] model, IConvolutionalNetwork network, long[] sampleShape)
        {
            int size = (int)sampleShape.Aggregate(1L, (a, b) => a * b);
            Assert.Equal(size, network.InputSize);
            float[][] samples = Samples(10, 4, size);
            float[][] expected = RunBatch(model, samples, sampleShape);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected[s] }, new[] { actual }, $"the converted network for sample {s}", 1e-5f);
            }
        }

        /// <summary>
        /// conv → relu → max pool → conv → batch norm → relu → average pool → flatten → linear → relu → linear →
        /// soft-max, as PyTorch exports a small CNN (with batch normalization kept, as in training mode exports)
        /// </summary>
        private static byte[] PyTorchCnn()
        {
            var g = new G();
            string x = g.Node("Relu", new[] { Conv(g, "input", 3, 4, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1)) });
            x = g.Node("MaxPool", new[] { x }, G.Attributes(Ints("kernel_shape", 2, 2), Ints("strides", 2, 2)));
            x = BatchNorm(g, Conv(g, x, 4, 6, new[] { 3, 3 }, 3), 6, 5, 1e-3f);
            x = g.Node("Relu", new[] { x });
            x = g.Node("AveragePool", new[] { x }, G.Attributes(Ints("kernel_shape", 2, 2), Ints("strides", 1, 1)));
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));
            x = g.Node("Relu", new[] { Gemm(g, x, 24, 8, 10) });
            x = g.Node("Softmax", new[] { Gemm(g, x, 8, 3, 12) }, G.IntAttribute("axis", 1));
            return Model(g, x, new long[] { -1, 3, 10, 10 });
        }

        [Fact]
        public void PyTorchCnn_ComputesWhatTheGraphComputes()
        {
            IConvolutionalNetwork network = AssertConverts(PyTorchCnn(), 3, 10, 10);

            Assert.True(network.OutputApplySoftMax);
            Assert.False(network.Training);
            Assert.Equal((4 * 3 * 9) + 4 + (6 * 4 * 9) + 6 + (2 * 6) + (24 * 8) + 8 + (8 * 3) + 3, network.ParameterCount);
        }

        /// <summary>
        /// The classic PyTorch MNIST example: conv → max pool → relu, and x.view(x.size(0), -1), which exports as
        /// Shape → Gather → Unsqueeze → Concat → Reshape
        /// </summary>
        [Fact]
        public void ReluAfterMaxPoolAndViewOfTheBatchSize_Convert()
        {
            var g = new G();
            string x = Conv(g, "input", 1, 3, new[] { 3, 3 }, 1);
            x = g.Node("MaxPool", new[] { x }, G.Attributes(Ints("kernel_shape", 2, 2), Ints("strides", 2, 2)));
            x = g.Node("Relu", new[] { x });
            string size = g.Node("Gather", new[] { g.Node("Shape", new[] { x }), g.Int64Tensor("zero", new long[] { 0 }) }, G.IntAttribute("axis", 0));
            string batch = g.Node("Unsqueeze", new[] { size, g.Int64Tensor("axes", new long[] { 0 }, 1) });
            string shape = g.Node("Concat", new[] { batch, g.Int64Tensor("rest", new long[] { -1 }, 1) }, G.IntAttribute("axis", 0));
            x = g.Node("Reshape", new[] { x, shape });
            x = Gemm(g, x, 27, 5, 4);

            AssertConverts(Model(g, x, new long[] { -1, 1, 8, 8 }), 1, 8, 8);
        }

        [Fact]
        public void GroupedDilatedStridedAndDepthwiseConvolutions_Convert()
        {
            var g = new G();
            string x = Conv(g, "input", 4, 4, new[] { 3, 3 }, 1, groups: 2, attributes: new[] { Ints("pads", 2, 2, 2, 2), Ints("strides", 2, 2), Ints("dilations", 2, 2) });
            x = g.Node("Tanh", new[] { Conv(g, x, 4, 4, new[] { 3, 3 }, 3, groups: 4, attributes: Ints("pads", 1, 1, 1, 1)) });
            x = Conv(g, x, 4, 2, new[] { 1, 1 }, 5, bias: false);

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 4, 9, 9 }), 4, 9, 9);
            Assert.Equal(2 * 5 * 5, network.OutputDimension);
        }

        /// <summary>
        /// Pads that differ at the two ends, and auto_pad, convert where no window reaches the extra padding
        /// </summary>
        [Fact]
        public void AsymmetricPadsAndAutoPad_Convert()
        {
            var g = new G();
            string x = Conv(g, "input", 2, 3, new[] { 3, 3 }, 1, attributes: new[] { Ints("pads", 0, 0, 1, 1), Ints("strides", 2, 2) });
            x = g.Node("Relu", new[] { Conv(g, x, 3, 3, new[] { 3, 3 }, 3, attributes: G.StringAttribute("auto_pad", "SAME_UPPER")) });
            x = g.Node("MaxPool", new[] { x }, G.Attributes(Ints("kernel_shape", 3, 3), Ints("strides", 2, 2), G.StringAttribute("auto_pad", "SAME_LOWER")));

            AssertConverts(Model(g, x, new long[] { -1, 2, 7, 7 }), 2, 7, 7);
        }

        /// <summary>
        /// SAME_LOWER puts the odd row of padding at the start, which equal padding at both ends gives as well, where
        /// the last window stops before the end
        /// </summary>
        [Fact]
        public void SameLowerPaddingAtTheStart_Converts()
        {
            var g = new G();
            string x = Conv(g, "input", 2, 3, new[] { 3, 3 }, 1, attributes: new[] { G.StringAttribute("auto_pad", "SAME_LOWER"), Ints("strides", 2, 2) });

            AssertConverts(Model(g, x, new long[] { -1, 2, 8, 8 }), 2, 8, 8);
        }

        [Fact]
        public void OneDimensionalConvolutions_Convert()
        {
            var g = new G();
            string x = BatchNorm(g, Conv(g, "input", 3, 4, new[] { 3 }, 1, attributes: Ints("pads", 1, 1)), 4, 3);
            x = g.Node("Relu", new[] { x });
            x = g.Node("MaxPool", new[] { x }, G.Attributes(Ints("kernel_shape", 2), Ints("strides", 2)));
            x = g.Node("Relu", new[] { Conv(g, x, 4, 5, new[] { 2 }, 7, attributes: new[] { Ints("strides", 2), Ints("dilations", 2) }) });
            x = g.Node("Flatten", new[] { g.Node("GlobalAveragePool", new[] { x }) });
            x = Gemm(g, x, 5, 2, 9);

            AssertConverts(Model(g, x, new long[] { -1, 3, 12 }), 3, 12);
        }

        /// <summary>
        /// A decoder: transposed convolution, nearest and bilinear upsampling, and an image as output
        /// </summary>
        [Fact]
        public void TransposedConvolutionAndUpsampling_Convert()
        {
            var g = new G();
            string x = g.Node("ConvTranspose", new[] { "input", g.FloatTensor("w", Values(1, 2 * 3 * 16, 0.5f), 2, 3, 4, 4), g.FloatTensor("b", Values(2, 3, 0.3f), 3) },
                              G.Attributes(Ints("kernel_shape", 4, 4), Ints("strides", 2, 2), Ints("pads", 1, 1, 1, 1)));
            x = g.Node("Relu", new[] { x });
            x = g.Node("Resize", new[] { x, string.Empty, g.FloatTensor("scales", new float[] { 1, 1, 2, 2 }, 4) },
                       G.Attributes(G.StringAttribute("mode", "nearest"), G.StringAttribute("coordinate_transformation_mode", "asymmetric"), G.StringAttribute("nearest_mode", "floor")));
            x = g.Node("Sigmoid", new[] { Conv(g, x, 3, 2, new[] { 3, 3 }, 3, attributes: Ints("pads", 1, 1, 1, 1)) });
            x = g.Node("Resize", new[] { x, string.Empty, g.FloatTensor("scales", new float[] { 1, 1, 2, 2 }, 4) },
                       G.Attributes(G.StringAttribute("mode", "linear"), G.StringAttribute("coordinate_transformation_mode", "pytorch_half_pixel")));
            // Keras writes "same" transposed convolutions with pads that differ at the ends
            x = g.Node("ConvTranspose", new[] { x, g.FloatTensor("w", Values(5, 2 * 2 * 9, 0.5f), 2, 2, 3, 3) },
                       G.Attributes(Ints("kernel_shape", 3, 3), Ints("strides", 2, 2), Ints("pads", 1, 1, 0, 0)));

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 3, 3 }), 2, 3, 3);
            Assert.Equal(2 * 48 * 48, network.OutputDimension);
        }

        /// <summary>
        /// tf2onnx for a Keras model in channels-first order: a convolution without bias followed by an Add, a
        /// Transpose to channels last before the flattening, MatMul with a bias Add, batch normalization of the
        /// dense outputs, global average pooling as ReduceMean, and a soft-max over the last axis
        /// </summary>
        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void KerasStyleModel_Converts(bool globalPooling)
        {
            var g = new G();
            string x = Conv(g, "input", 3, 4, new[] { 3, 3 }, 1, bias: false, attributes: Ints("pads", 1, 1, 1, 1));
            x = g.Node("Relu", new[] { g.Node("Add", new[] { x, g.FloatTensor("conv_bias", Values(2, 4, 0.3f), 1, 4, 1, 1) }) });
            int features;
            if (globalPooling)
            {
                x = g.Node("ReduceMean", new[] { x }, G.Attributes(Ints("axes", 2, 3), G.IntAttribute("keepdims", 0)));
                features = 4;
            }
            else
            {
                x = g.Node("Transpose", new[] { x }, Ints("perm", 0, 2, 3, 1));
                x = g.Node("Reshape", new[] { x, g.Int64Tensor("shape", new long[] { -1, 6 * 6 * 4 }, 2) });
                features = 6 * 6 * 4;
            }

            x = g.Node("MatMul", new[] { x, g.FloatTensor("w", Values(3, features * 5, 0.3f), features, 5) });
            x = g.Node("Add", new[] { x, g.FloatTensor("b", Values(4, 5, 0.3f), 5) });
            x = g.Node("Relu", new[] { BatchNorm(g, x, 5, 6, 1e-3f) });
            x = g.Node("Softmax", new[] { Gemm(g, x, 5, 3, 8) }, G.IntAttribute("axis", -1));

            AssertConverts(Model(g, x, new long[] { -1, 3, 6, 6 }), 3, 6, 6);
        }

        /// <summary>
        /// Two ResNet basic blocks: one as PyTorch exports it in evaluation mode, with batch normalization folded into
        /// the convolutions and the input added unchanged, one with batch normalization and a projecting shortcut
        /// </summary>
        [Fact]
        public void ResidualBlocks_ConvertToResidualBlockLayers()
        {
            var g = new G();
            string pad = "pads";
            string stem = g.Node("Relu", new[] { Conv(g, "input", 4, 4, new[] { 3, 3 }, 1, attributes: Ints(pad, 1, 1, 1, 1)) });

            string main = g.Node("Relu", new[] { Conv(g, stem, 4, 4, new[] { 3, 3 }, 3, attributes: Ints(pad, 1, 1, 1, 1)) });
            main = Conv(g, main, 4, 4, new[] { 3, 3 }, 5, attributes: Ints(pad, 1, 1, 1, 1));
            string first = g.Node("Relu", new[] { g.Node("Add", new[] { main, stem }) });

            main = g.Node("Relu", new[] { BatchNorm(g, Conv(g, first, 4, 8, new[] { 3, 3 }, 7, bias: false, attributes: new[] { Ints(pad, 1, 1, 1, 1), Ints("strides", 2, 2) }), 8, 9) });
            main = BatchNorm(g, Conv(g, main, 8, 8, new[] { 3, 3 }, 13, bias: false, attributes: Ints(pad, 1, 1, 1, 1)), 8, 15);
            string shortcut = BatchNorm(g, Conv(g, first, 4, 8, new[] { 1, 1 }, 19, bias: false, attributes: Ints("strides", 2, 2)), 8, 21, 1e-3f);
            string second = g.Node("Relu", new[] { g.Node("Add", new[] { shortcut, main }) });

            string x = g.Node("Flatten", new[] { g.Node("GlobalAveragePool", new[] { second }) });
            x = Gemm(g, x, 8, 3, 25);

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 4, 6, 6 }), 4, 6, 6);
            ResidualBlockLayer[] blocks = ((ConvolutionalNetwork)network).Layers.OfType<ResidualBlockLayer>().ToArray();
            Assert.Equal(new[] { false, true }, blocks.Select(b => b.Shortcut.Count > 0));
        }

        [Fact]
        public void ExportedResNet_ComesBackWithTheSameOutputs()
        {
            IConvolutionalNetwork original = ResNetTests.TrainedNarrowResNet18();
            original.Training = false;
            AssertRoundTrip(original, 3 * 32 * 32);
        }

        /// <summary>
        /// Every layer the exporter writes: grouped, dilated and 1-D convolutions, batch normalization, pooling,
        /// upsampling, transposed convolution, dense layers and reshapes between them, and the soft-max
        /// </summary>
        [Theory]
        [InlineData(UpsamplingMode.Nearest)]
        [InlineData(UpsamplingMode.Bilinear)]
        public void ExportedNetworkWithEveryLayer_ComesBackWithTheSameOutputs(UpsamplingMode mode)
        {
            IConvolutionalNetwork original = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 8, InputWidth = 8, Seed = 3, OutputDimension = 3, OutputApplySoftMax = true,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, Groups = 2, ActivationType = ActivationTypes.RELU },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.HyperbolicTangens, Epsilon = 1e-3f, Momentum = 0.2f },
                    new PoolingLayerSettings { Type = PoolingType.Max, Size = 2 },
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 2, Dilation = 2, ActivationType = ActivationTypes.Sigmoid, UseBias = false },
                    new UpsamplingLayerSettings { Scale = 2, Mode = mode },
                    new TransposedConvolutionLayerSettings { Filters = 3, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.LeakyRELU },
                    new PoolingLayerSettings { Type = PoolingType.Average, Size = 4, Stride = 4 },
                    new DropoutLayerSettings(0.3f),
                    new DenseLayerSettings { NeuronsCount = 10, ActivationType = ActivationTypes.SoftPlus },
                    new ReshapeLayerSettings(2, 1, 5),
                    new Convolution1DLayerSettings { Filters = 3, KernelSize = 2, Padding = 1, ActivationType = ActivationTypes.HardSigmoid },
                    new Pooling1DLayerSettings { Type = PoolingType.Max, Size = 2 },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 4, ActivationType = ActivationTypes.GELU }
                }
            });
            original.Training = false;

            AssertRoundTrip(original, 2 * 8 * 8);
        }

        private static void AssertRoundTrip(IConvolutionalNetwork original, int inputs)
        {
            IConvolutionalNetwork imported = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(OnnxExporter.Export(original)));

            Assert.Equal(original.ParameterCount, imported.ParameterCount);
            Assert.Equal(original.OutputApplySoftMax, imported.OutputApplySoftMax);
            foreach (float[] sample in Samples(20, 3, inputs))
            {
                Quad[] input = sample.Select(x => (Quad)x).ToArray();
                float[] expected = original.Propagate(input).Select(x => (float)x).ToArray();
                float[] actual = imported.Propagate(input).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected }, new[] { actual }, "the round trip", 1e-5f);
            }
        }

        [Fact]
        public void ConvertedNetwork_TrainsFurther()
        {
            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(PyTorchCnn()), OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.005f;
            network.Training = true;

            Quad[][] inputs = Samples(40, 12, 300).Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            Quad[][] targets = inputs.Select((x, i) => Enumerable.Range(0, 3).Select(c => (Quad)(c == i % 3 ? 1 : 0)).ToArray()).ToArray();

            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 60; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first / 2, $"loss went from {first} to {last}");
        }

        [Fact]
        public void ConvertedNetwork_SavesAndLoads()
        {
            byte[] model = PyTorchCnn();
            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));

            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            stream.Position = 0;
            IConvolutionalNetwork loaded = NetworkSerializer.Load<IConvolutionalNetwork>(stream);

            Assert.False(loaded.Training);
            AssertSame(model, loaded, new long[] { 3, 10, 10 });
        }

        [Fact]
        public void WrongLoss_IsRejected()
        {
            OnnxModel model = OnnxImporter.Load(PyTorchCnn());
            var exception = Assert.Throws<ArgumentException>(() => OnnxImporter.ToConvolutionalNetwork(model, OptimizerTypes.Adam, LossFunctionTypes.Squared));
            Assert.Contains("CrossEntropy", exception.Message, StringComparison.Ordinal);
        }

        public static IEnumerable<object[]> Unconvertible()
        {
            static object[] Case(string label, string expected, Func<G, string> build, long[] shape = null, long opset = 13)
            {
                var graph = new G();
                string output = build(graph);
                return new object[] { label, expected, Model(graph, output, shape ?? new long[] { -1, 2, 8, 8 }, opset) };
            }

            static string Block(G g, string x, int secondKernel, bool activateSum)
            {
                string main = g.Node("Relu", new[] { Conv(g, x, 2, 2, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1)) });
                long pad = (secondKernel - 1) / 2;
                main = Conv(g, main, 2, 2, new[] { secondKernel, secondKernel }, 2, attributes: Ints("pads", pad, pad, pad, pad));
                string sum = g.Node("Add", new[] { main, x });
                return activateSum ? g.Node("Relu", new[] { sum }) : sum;
            }

            yield return Case("non-square stride", "stride", g => Conv(g, "input", 2, 2, new[] { 3, 3 }, 1, attributes: Ints("strides", 1, 2)));
            yield return Case("asymmetric pads", "pads", g => Conv(g, "input", 2, 2, new[] { 3, 3 }, 1, attributes: new[] { Ints("pads", 0, 0, 1, 1), Ints("strides", 2, 2) }));
            yield return Case("SAME_UPPER padding only the end", "pads", g => Conv(g, "input", 2, 2, new[] { 3, 3 }, 1, attributes: new[]
            {
                G.StringAttribute("auto_pad", "SAME_UPPER"), Ints("strides", 2, 2)
            }));
            yield return Case("average pool counting the padding", "count", g => g.Node("AveragePool", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) },
                                                                                     G.Attributes(Ints("kernel_shape", 2, 2), Ints("pads", 1, 1, 1, 1), G.IntAttribute("count_include_pad", 1))));
            yield return Case("activation after average pooling", "activation", g => g.Node("Relu", new[] { g.Node("AveragePool", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) },
                                                                                                                      Ints("kernel_shape", 2, 2)) }));
            yield return Case("activation of the input", "activation", g => Conv(g, g.Node("Relu", new[] { "input" }), 2, 2, new[] { 3, 3 }, 1));
            yield return Case("two activations", "no activation", g => g.Node("Tanh", new[] { g.Node("Relu", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }) }));
            yield return Case("residual sum not activated", "Relu", g => Block(g, g.Node("Relu", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 4, attributes: Ints("pads", 1, 1, 1, 1)) }), 3, activateSum: false));
            yield return Case("other transpose", "transpose", g => g.Node("Transpose", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }, Ints("perm", 0, 1, 3, 2)));
            yield return Case("channels-last output", "channels-last", g => g.Node("Transpose", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }, Ints("perm", 0, 2, 3, 1)));
            yield return Case("log soft-max", "log soft-max", g => g.Node("LogSoftmax", new[] { g.Node("Flatten", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }) }));
            yield return Case("soft-max over the channels", "soft-max", g => g.Node("Softmax", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }, G.IntAttribute("axis", 1)));
            yield return Case("cubic resize", "cubic", g => g.Node("Resize", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1), string.Empty, g.FloatTensor("s", new float[] { 1, 1, 2, 2 }, 4) },
                                                                    G.StringAttribute("mode", "cubic")));
            yield return Case("fractional scale", "whole", g => g.Node("Resize", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1), string.Empty, g.FloatTensor("s", new float[] { 1, 1, 1.5f, 1.5f }, 4) }));
            yield return Case("grouped transposed convolution", "group", g => g.Node("ConvTranspose", new[] { "input", g.FloatTensor("w", Values(1, 2 * 1 * 9), 2, 1, 3, 3) }, G.IntAttribute("group", 2)));
            yield return Case("channels-last input", "transpose", g => Conv(g, g.Node("Transpose", new[] { "input" }, Ints("perm", 0, 3, 1, 2)), 2, 2, new[] { 3, 3 }, 1), new long[] { -1, 8, 8, 2 });
            yield return Case("global max pool of a rectangle", "square", g => g.Node("GlobalMaxPool", new[] { "input" }), new long[] { -1, 2, 4, 6 });
            yield return Case("matrix product of an image", "flattened", g => g.Node("MatMul", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1), g.FloatTensor("w", Values(1, 12), 6, 2) }));
            yield return Case("reshape of the batch", "batch", g => g.Node("Reshape", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1), g.Int64Tensor("s", new long[] { 2, -1 }, 2) }));
            yield return Case("ceil mode", "ceil_mode", g => g.Node("MaxPool", new[] { "input" }, G.Attributes(Ints("kernel_shape", 3, 3), Ints("strides", 2, 2), G.IntAttribute("ceil_mode", 1))));
            yield return Case("max pool indices", "indices", g => g.Node("MaxPool", new[] { "input" }, 2, Ints("kernel_shape", 2, 2))[0]);
            yield return Case("two inputs multiplied", "layer", g => g.Node("Mul", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1), Conv(g, "input", 2, 2, new[] { 3, 3 }, 2) }));
            yield return Case("exact GELU", "tanh", g => g.Node("Gelu", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1) }), opset: 20);
            yield return Case("training-mode batch normalization", "training", g => g.Node("BatchNormalization", new[]
            {
                "input", g.FloatTensor("s", new float[] { 1, 1 }, 2), g.FloatTensor("b", new float[] { 0, 0 }, 2), g.FloatTensor("m", new float[] { 0, 0 }, 2), g.FloatTensor("v", new float[] { 1, 1 }, 2)
            }, G.IntAttribute("training_mode", 1)), opset: 15);
        }

        [Fact]
        public void ResidualSumOfOtherKernels_ConvertsAsASkipConnection()
        {
            // 3x3 then 5x5 is no residual block layer, so the activated sum becomes convolutions and an added skip
            var g = new G();
            string main = g.Node("Relu", new[] { Conv(g, "input", 2, 2, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1)) });
            main = Conv(g, main, 2, 2, new[] { 5, 5 }, 2, attributes: Ints("pads", 2, 2, 2, 2));
            string x = g.Node("Relu", new[] { g.Node("Add", new[] { main, "input" }) });
            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 8, 8 }), 2, 8, 8);
            Assert.Contains(((ConvolutionalNetwork)network).Layers, layer => layer is SkipMergeLayer { Concatenate: false, ActivationType: ActivationTypes.RELU });
        }

        [Theory]
        [MemberData(nameof(Unconvertible))]
        public void OtherGraphs_AreRejectedWithTheReason(string label, string expected, byte[] model)
        {
            OnnxModel loaded = OnnxImporter.Load(model);
            var exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToConvolutionalNetwork(loaded));
            Assert.True(exception.Message.Contains(expected, StringComparison.OrdinalIgnoreCase), $"{label}: {exception.Message}");
        }
    }
}
