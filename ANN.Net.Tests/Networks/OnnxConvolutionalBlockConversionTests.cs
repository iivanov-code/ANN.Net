using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Onnx;
using ANN.Net.Utils;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeRunner;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Group, instance and layer normalization, squeeze-and-excitation and residual blocks with squeeze-and-excitation
    /// or on volumes, built as PyTorch exports them or exported by ANN.Net, import as trainable convolutional networks
    /// that compute what ONNX Runtime computes
    /// </summary>
    public class OnnxConvolutionalBlockConversionTests
    {
        private const int FLOAT = 1;

        private static byte[] Model(G graph, string output, long[] inputShape, long opset = 13) =>
            graph.ToModel(new[] { ("input", FLOAT, inputShape) }, new[] { (output, FLOAT) }, opset);

        private static Action<ProtoWriter> Ints(string name, params long[] values) => G.IntsAttribute(name, values);

        private static string Conv(G graph, string x, int channels, int filters, int[] kernel, int seed, bool bias = true, params Action<ProtoWriter>[] attributes)
        {
            long[] shape = new long[] { filters, channels }.Concat(kernel.Select(k => (long)k)).ToArray();
            int count = (int)shape.Aggregate(1L, (a, b) => a * b);
            var inputs = new List<string> { x, graph.FloatTensor("w", Values(seed, count, 0.6f), shape) };
            if (bias) inputs.Add(graph.FloatTensor("b", Values(seed + 1, filters, 0.3f), filters));
            return graph.Node("Conv", inputs.ToArray(), G.Attributes(attributes.Append(Ints("kernel_shape", kernel.Select(k => (long)k).ToArray())).ToArray()));
        }

        private static string BatchNorm(G graph, string x, int channels, int seed) => graph.Node("BatchNormalization", new[]
        {
            x,
            graph.FloatTensor("scale", Values(seed, channels, 0.5f, 1f), channels),
            graph.FloatTensor("bias", Values(seed + 1, channels, 0.5f), channels),
            graph.FloatTensor("mean", Values(seed + 2, channels, 0.5f), channels),
            graph.FloatTensor("var", Values(seed + 3, channels, 0.4f, 0.8f), channels)
        }, G.FloatAttribute("epsilon", 1e-5f));

        private static IConvolutionalNetwork AssertConverts(byte[] model, params long[] sampleShape)
        {
            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            int size = (int)sampleShape.Aggregate(1L, (a, b) => a * b);
            Assert.Equal(size, network.InputSize);
            float[][] samples = Samples(10, 6, size);
            float[][] expected = RunBatch(model, samples, sampleShape);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected[s] }, new[] { actual }, $"the converted network for sample {s}", 1e-5f);
            }

            return network;
        }

        private static IConvolutionalLayer[] Layers(IConvolutionalNetwork network) => ((ConvolutionalNetwork)network).Layers.ToArray();

        /// <summary>
        /// The network trains further after the import
        /// </summary>
        private static void AssertTrains(IConvolutionalNetwork network)
        {
            network.Training = true;
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            var inputs = Samples(3, 4, network.InputSize).Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            var targets = Enumerable.Range(0, 4).Select(i => Enumerable.Range(0, network.OutputDimension).Select(j => (Quad)(j == i % network.OutputDimension ? 1 : 0)).ToArray()).ToArray();
            float before = (float)network.TrainBatch(inputs, targets);
            for (int i = 0; i < 20; i++) network.TrainBatch(inputs, targets);
            Assert.True((float)network.TrainBatch(inputs, targets) < before, "the imported network learns");
        }

        public static TheoryData<int, int, int> Inputs => new TheoryData<int, int, int>
        {
            // depth, height, width: an image, a sequence and a volume
            { 1, 6, 5 },
            { 1, 1, 9 },
            { 3, 4, 4 }
        };

        /// <summary>
        /// The normalization layers and squeeze-and-excitation, alone and in residual blocks, come back from their
        /// export as the same layers with the same outputs
        /// </summary>
        [Theory]
        [MemberData(nameof(Inputs))]
        public void ExportedBlocks_ImportAsTheSameLayers(int depth, int height, int width)
        {
            bool volume = depth > 1, sequence = height == 1;
            ConvolutionalLayerSettings stem = volume
                ? new Convolution3DLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity }
                : sequence
                    ? new Convolution1DLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity }
                    : new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity };

            // residual blocks need images or volumes
            ConvolutionalLayerSettings first = volume
                ? new ResidualBlock3DSettings { Filters = 8, SqueezeExcitationReduction = 2 }
                : new ResidualBlockSettings { Filters = 8, SqueezeExcitationReduction = 2 };
            ConvolutionalLayerSettings second = volume
                ? new ResidualBlock3DSettings { Filters = 6, StrideHeight = 2, StrideWidth = 2 }
                : new ResidualBlockSettings { Filters = 6, Stride = 2 };
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputDepth = depth, InputHeight = height, InputWidth = width, OutputDimension = 3, OutputApplySoftMax = true,
                OptimizerType = OptimizerTypes.Adam, Seed = 4,
                Layers =
                {
                    stem,
                    new GroupNormalizationLayerSettings { Groups = 4, ActivationType = ActivationTypes.SWISH },
                    new SqueezeExcitationLayerSettings { Reduction = 4 },
                    sequence ? new SqueezeExcitationLayerSettings { Reduction = 2 } : first,
                    new LayerNormalizationLayerSettings(),
                    sequence ? new Convolution1DLayerSettings { Filters = 6, KernelSize = 3, Stride = 2, ActivationType = ActivationTypes.Identity } : second,
                    new InstanceNormalizationLayerSettings { ActivationType = ActivationTypes.GELU },
                    new LayerNormalizationLayerSettings { Mode = LayerNormalizationMode.AllFeatures, ActivationType = ActivationTypes.HyperbolicTangens },
                    new SqueezeExcitationLayerSettings { HiddenChannels = 3, ActivationType = ActivationTypes.SWISH },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            };

            IConvolutionalNetwork original = NetworkFactory.BuildConvolutional(settings);
            foreach (LearningRateOptimizer optimizer in original.Optimizers) optimizer.LearningRate = 0.02f;
            var inputs = Samples(8, 6, original.InputSize).Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            var targets = Enumerable.Range(0, 6).Select(i => Enumerable.Range(0, 3).Select(j => (Quad)(j == i % 3 ? 1 : 0)).ToArray()).ToArray();

            // the scales and shifts move away from one and zero
            for (int i = 0; i < 3; i++) original.TrainBatch(inputs, targets);
            original.Training = false;

            byte[] model = OnnxExporter.Export(original);
            IConvolutionalNetwork imported = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            foreach (Quad[] input in inputs)
            {
                float[] expected = original.Propagate(input).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(expected, imported.Propagate(input).Select(x => (float)x).ToArray(), "the imported network", 1e-5f);
            }

            IConvolutionalLayer[] layers = Layers(imported);
            Assert.Equal(2, layers.OfType<GroupNormalizationLayer>().Count());
            Assert.Equal(new[] { 4, 6 }, layers.OfType<GroupNormalizationLayer>().Select(x => x.Groups));
            Assert.Equal(new[] { LayerNormalizationMode.Channels, LayerNormalizationMode.AllFeatures }, layers.OfType<LayerNormalizationLayer>().Select(x => x.Mode));
            Assert.Equal(sequence ? new[] { 2, 4, 3 } : new[] { 2, 3 }, layers.OfType<SqueezeExcitationLayer>().Select(x => x.HiddenChannels));
            ResidualBlockLayer[] blocks = layers.OfType<ResidualBlockLayer>().ToArray();
            Assert.Equal(sequence ? Array.Empty<int>() : new[] { 2, 0 }, blocks.Select(x => x.SqueezeExcitationReduction));
            Assert.All(blocks, x => Assert.Equal(volume, x.IsThreeDimensional));
            Assert.Equal(original.ParameterCount, imported.ParameterCount);

            // the reshapes around the normalization of the channels go away again
            Assert.Equal(Layers(original).Length, layers.Length);
            Assert.Empty(layers.OfType<ReshapeLayer>());
            AssertTrains(imported);
        }

        /// <summary>
        /// nn.InstanceNorm2d(affine=True) and nn.GroupNorm as PyTorch exports them before opset 18: Reshape to
        /// [batch, groups, -1] with the shape of the input read by Shape → InstanceNormalization with ones and zeros
        /// → Reshape back → Mul by the weight → Add the bias
        /// </summary>
        [Fact]
        public void PyTorchInstanceAndGroupNorm_Convert()
        {
            var g = new G();
            string x = Conv(g, "input", 2, 4, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1));
            x = g.Node("InstanceNormalization", new[] { x, g.FloatTensor("in_scale", Values(3, 4, 0.5f, 1f), 4), g.FloatTensor("in_bias", Values(4, 4, 0.3f), 4) },
                       G.FloatAttribute("epsilon", 1e-5f));
            x = Conv(g, g.Node("Relu", new[] { x }), 4, 6, new[] { 3, 3 }, 5);

            string shape = g.Node("Shape", new[] { x });
            string grouped = g.Node("Reshape", new[] { x, g.Int64Tensor("groups", new long[] { 0, 3, -1 }, 3) });
            grouped = g.Node("InstanceNormalization", new[] { grouped, g.FloatTensor("ones", new float[] { 1, 1, 1 }, 3), g.FloatTensor("zeros", new float[3], 3) },
                             G.FloatAttribute("epsilon", 1e-5f));
            x = g.Node("Reshape", new[] { grouped, shape });
            x = g.Node("Mul", new[] { x, g.FloatTensor("gn_weight", Values(7, 6, 0.5f, 1f), 6, 1, 1) });
            x = g.Node("Add", new[] { x, g.FloatTensor("gn_bias", Values(8, 6, 0.3f), 6, 1, 1) });
            x = g.Node("Flatten", new[] { g.Node("Sigmoid", new[] { x }) }, G.IntAttribute("axis", 1));

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 6, 5 }), 2, 6, 5);
            Assert.Equal(new[] { 4, 3 }, Layers(network).OfType<GroupNormalizationLayer>().Select(l => l.Groups));
            Assert.Equal(ActivationTypes.Sigmoid, Layers(network).OfType<GroupNormalizationLayer>().Last().ActivationType);
            AssertTrains(network);
        }

        /// <summary>
        /// The ConvNeXt layer norm: permute to channels last → LayerNormalization over the channels → permute back
        /// (opset 17), and nn.LayerNorm([C, H, W]) over all values of a sample
        /// </summary>
        [Fact]
        public void PyTorchLayerNorms_Convert()
        {
            var g = new G();
            string x = Conv(g, "input", 2, 4, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1));
            x = g.Node("Transpose", new[] { x }, Ints("perm", 0, 2, 3, 1));
            x = g.Node("LayerNormalization", new[] { x, g.FloatTensor("ln_scale", Values(3, 4, 0.5f, 1f), 4), g.FloatTensor("ln_bias", Values(4, 4, 0.3f), 4) },
                       G.Attributes(G.IntAttribute("axis", -1), G.FloatAttribute("epsilon", 1e-6f)));
            x = g.Node("Transpose", new[] { x }, Ints("perm", 0, 3, 1, 2));
            x = Conv(g, g.Node("Relu", new[] { x }), 4, 3, new[] { 1, 1 }, 5);
            x = g.Node("LayerNormalization", new[] { x, g.FloatTensor("all_scale", Values(7, 3 * 4 * 5, 0.5f, 1f), 3, 4, 5), g.FloatTensor("all_bias", Values(8, 3 * 4 * 5, 0.3f), 3, 4, 5) },
                       G.Attributes(G.IntAttribute("axis", 1), G.FloatAttribute("epsilon", 1e-5f)));
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 4, 5 }, 17), 2, 4, 5);
            LayerNormalizationLayer[] norms = Layers(network).OfType<LayerNormalizationLayer>().ToArray();
            Assert.Equal(new[] { LayerNormalizationMode.Channels, LayerNormalizationMode.AllFeatures }, norms.Select(l => l.Mode));
            Assert.Equal(new[] { 1e-6f, 1e-5f }, norms.Select(l => l.Epsilon));
            AssertTrains(network);
        }

        /// <summary>
        /// GroupNormalization itself: one scale per group in opset 18, one per channel in opset 21
        /// </summary>
        [Theory]
        [InlineData(18)]
        [InlineData(21)]
        public void GroupNormalizationOperator_Converts(int opset)
        {
            var g = new G();
            int count = opset >= 21 ? 6 : 2;
            string x = Conv(g, "input", 2, 6, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1));
            x = g.Node("GroupNormalization", new[] { x, g.FloatTensor("scale", Values(3, count, 0.5f, 1f), count), g.FloatTensor("bias", Values(4, count, 0.3f), count) },
                       G.Attributes(G.IntAttribute("num_groups", 2), G.FloatAttribute("epsilon", 1e-5f)));
            x = g.Node("Flatten", new[] { g.Node("Relu", new[] { x }) }, G.IntAttribute("axis", 1));
            byte[] model = Model(g, x, new long[] { -1, 2, 4, 3 }, opset);

            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            Assert.Equal(2, Layers(network).OfType<GroupNormalizationLayer>().Single().Groups);

            // the in-house interpreter runs the operator as well
            float[][] samples = Samples(5, 2, 24);
            float[][] expected = OnnxImporter.Load(model).PropagateBatch(samples);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(v => (Quad)v).ToArray()).Select(v => (float)v).ToArray();
                OnnxExportTests.AssertClose(expected[s], actual, "the converted network", 1e-5f);
            }

            float[][] runtime = RunBatch(model, samples, 2, 4, 3);
            for (int s = 0; s < samples.Length; s++) OnnxExportTests.AssertClose(runtime[s], expected[s], "the interpreter against ONNX Runtime", 1e-5f);
        }

        /// <summary>
        /// torchvision's SqueezeExcitation: x * sigmoid(fc2(relu(fc1(avgpool(x))))) with 1x1 convolutions, and the
        /// same with linear layers on the flattened pooling as in many reference implementations
        /// </summary>
        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void PyTorchSqueezeExcitation_Converts(bool linear)
        {
            var g = new G();
            string x = g.Node("Relu", new[] { Conv(g, "input", 2, 8, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1)) });
            string scale = g.Node("GlobalAveragePool", new[] { x });
            if (linear)
            {
                scale = g.Node("Flatten", new[] { scale }, G.IntAttribute("axis", 1));
                scale = g.Node("Gemm", new[] { scale, g.FloatTensor("fc1", Values(3, 16, 0.5f), 2, 8), g.FloatTensor("fc1b", Values(4, 2, 0.3f), 2) }, G.IntAttribute("transB", 1));
                scale = g.Node("Relu", new[] { scale });
                scale = g.Node("Gemm", new[] { scale, g.FloatTensor("fc2", Values(5, 16, 0.5f), 8, 2), g.FloatTensor("fc2b", Values(6, 8, 0.3f), 8) }, G.IntAttribute("transB", 1));
                scale = g.Node("Sigmoid", new[] { scale });
                scale = g.Node("Reshape", new[] { scale, g.Int64Tensor("view", new long[] { -1, 8, 1, 1 }, 4) });
            }
            else
            {
                scale = g.Node("Relu", new[] { Conv(g, scale, 8, 2, new[] { 1, 1 }, 3) });
                scale = g.Node("Sigmoid", new[] { Conv(g, scale, 2, 8, new[] { 1, 1 }, 5) });
            }

            x = g.Node("Mul", new[] { scale, x });
            x = g.Node("Flatten", new[] { g.Node("GlobalMaxPool", new[] { x }) }, G.IntAttribute("axis", 1));

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 4, 4 }), 2, 4, 4);
            SqueezeExcitationLayer excitation = Layers(network).OfType<SqueezeExcitationLayer>().Single();
            Assert.Equal(2, excitation.HiddenChannels);
            Assert.Equal(ActivationTypes.RELU, excitation.ActivationType);
            AssertTrains(network);
        }

        /// <summary>
        /// A ResNet basic block with squeeze-and-excitation before the sum (SE-ResNet), and 3-D basic blocks as
        /// torchvision's r3d_18 has them: conv 3x3x3 → batch norm → relu → conv 3x3x3 → batch norm, with a strided
        /// 1x1x1 projection in the shortcut
        /// </summary>
        [Fact]
        public void SqueezeExcitationAndVolumeResidualBlocks_Convert()
        {
            var g = new G();
            string pads = "pads";
            string main = g.Node("Relu", new[] { BatchNorm(g, Conv(g, "input", 4, 4, new[] { 3, 3 }, 1, bias: false, Ints(pads, 1, 1, 1, 1)), 4, 2) });
            main = BatchNorm(g, Conv(g, main, 4, 4, new[] { 3, 3 }, 7, bias: false, Ints(pads, 1, 1, 1, 1)), 4, 8);
            string scale = g.Node("Relu", new[] { Conv(g, g.Node("GlobalAveragePool", new[] { main }), 4, 2, new[] { 1, 1 }, 13) });
            scale = g.Node("Sigmoid", new[] { Conv(g, scale, 2, 4, new[] { 1, 1 }, 15) });
            main = g.Node("Mul", new[] { main, scale });
            string x = g.Node("Relu", new[] { g.Node("Add", new[] { main, "input" }) });
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));

            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 4, 4, 4 }), 4, 4, 4);
            Assert.Equal(2, Layers(network).OfType<ResidualBlockLayer>().Single().SqueezeExcitationReduction);
            AssertTrains(network);

            g = new G();
            main = g.Node("Relu", new[] { BatchNorm(g, Conv(g, "input", 2, 4, new[] { 3, 3, 3 }, 1, bias: false, Ints(pads, 1, 1, 1, 1, 1, 1), Ints("strides", 1, 2, 2)), 4, 2) });
            main = BatchNorm(g, Conv(g, main, 4, 4, new[] { 3, 3, 3 }, 7, bias: false, Ints(pads, 1, 1, 1, 1, 1, 1)), 4, 8);
            string shortcut = BatchNorm(g, Conv(g, "input", 2, 4, new[] { 1, 1, 1 }, 13, bias: false, Ints("strides", 1, 2, 2)), 4, 14);
            string first = g.Node("Relu", new[] { g.Node("Add", new[] { main, shortcut }) });
            main = g.Node("Relu", new[] { Conv(g, first, 4, 4, new[] { 3, 3, 3 }, 19, attributes: Ints(pads, 1, 1, 1, 1, 1, 1)) });
            main = Conv(g, main, 4, 4, new[] { 3, 3, 3 }, 21, attributes: Ints(pads, 1, 1, 1, 1, 1, 1));
            x = g.Node("Relu", new[] { g.Node("Add", new[] { first, main }) });
            x = g.Node("Flatten", new[] { g.Node("GlobalAveragePool", new[] { x }) }, G.IntAttribute("axis", 1));

            network = AssertConverts(Model(g, x, new long[] { -1, 2, 3, 4, 4 }), 2, 3, 4, 4);
            ResidualBlockLayer[] blocks = Layers(network).OfType<ResidualBlockLayer>().ToArray();
            Assert.All(blocks, b => Assert.True(b.IsThreeDimensional));
            Assert.Equal(new Triple(1, 2, 2), blocks[0].Strides);
            Assert.Equal(new[] { true, false }, blocks.Select(b => b.Shortcut.Count > 0));
            AssertTrains(network);
        }

        [Fact]
        public void UnsupportedNormalizationsAndProducts_AreRefused()
        {
            // a scale per position of channels-last values
            var g = new G();
            string x = g.Node("Transpose", new[] { Conv(g, "input", 2, 3, new[] { 1, 1 }, 1) }, Ints("perm", 0, 2, 3, 1));
            x = g.Node("Reshape", new[] { x, g.Int64Tensor("rows", new long[] { 0, 4, 3 }, 3) });
            x = g.Node("InstanceNormalization", new[] { x, g.FloatTensor("scale", Values(2, 4, 1f), 4), g.FloatTensor("bias", new float[4], 4) });
            AssertRefused(Model(g, x, new long[] { -1, 2, 2, 2 }), "channels-last");

            // layer normalization over the last axis of channels-first values
            g = new G();
            x = g.Node("LayerNormalization", new[] { Conv(g, "input", 2, 3, new[] { 1, 1 }, 1), g.FloatTensor("scale", Values(2, 2, 1f), 2) }, G.IntAttribute("axis", -1));
            AssertRefused(Model(g, x, new long[] { -1, 2, 2, 2 }, 17), "only the normalization of all values");

            // a product of two branches that is no squeeze-and-excitation
            g = new G();
            string a = Conv(g, "input", 2, 3, new[] { 1, 1 }, 1), b = Conv(g, "input", 2, 3, new[] { 1, 1 }, 3);
            AssertRefused(Model(g, g.Node("Mul", new[] { a, b }), new long[] { -1, 2, 2, 2 }), "squeeze-and-excitation");
        }

        [Fact]
        public void ResidualSumWithATanhSqueezeExcitation_ConvertsAsASkipConnection()
        {
            // no residual block layer (its squeeze-and-excitation has a ReLU hidden layer), so the layers convert one by
            // one and the activated sum becomes a skip connection from the input
            var g = new G();
            string main = g.Node("Relu", new[] { Conv(g, "input", 4, 4, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1)) });
            main = Conv(g, main, 4, 4, new[] { 3, 3 }, 3, attributes: Ints("pads", 1, 1, 1, 1));
            string scale = g.Node("Tanh", new[] { Conv(g, g.Node("GlobalAveragePool", new[] { main }), 4, 2, new[] { 1, 1 }, 5) });
            scale = g.Node("Sigmoid", new[] { Conv(g, scale, 2, 4, new[] { 1, 1 }, 7) });
            string x = g.Node("Relu", new[] { g.Node("Add", new[] { g.Node("Mul", new[] { main, scale }), "input" }) });
            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 4, 3, 3 }), 4, 3, 3);
            Assert.Contains(Layers(network), layer => layer is SkipMergeLayer { Concatenate: false });
        }

        private static void AssertRefused(byte[] model, string reason)
        {
            NotSupportedException exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model)));
            Assert.Contains(reason, exception.Message, StringComparison.Ordinal);
        }

        [Fact]
        public void ImportedNormalizations_KeepTheirSeedIndependentWeights()
        {
            // the import loads every weight, so two imports with different random state agree exactly
            var g = new G();
            string x = Conv(g, "input", 2, 4, new[] { 3, 3 }, 1, attributes: Ints("pads", 1, 1, 1, 1));
            x = g.Node("InstanceNormalization", new[] { x, g.FloatTensor("scale", Values(3, 4, 0.5f, 1f), 4), g.FloatTensor("bias", Values(4, 4, 0.3f), 4) });
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));
            byte[] model = Model(g, x, new long[] { -1, 2, 3, 3 });

            IConvolutionalNetwork first, second;
            using (NetworkUtils.SeedRandom(1)) first = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            using (NetworkUtils.SeedRandom(2)) second = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            Quad[] input = Values(9, 18).Select(v => (Quad)v).ToArray();
            Assert.Equal(first.Propagate(input), second.Propagate(input));
        }
    }
}
