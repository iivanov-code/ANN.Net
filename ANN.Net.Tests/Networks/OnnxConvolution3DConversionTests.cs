using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Convolutional;
using ANN.Net.Onnx;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeRunner;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// 3-D models in NCDHW layout, built here as PyTorch exports Conv3d, MaxPool3d, AvgPool3d, ConvTranspose3d,
    /// BatchNorm3d and trilinear upsampling, become convolutional networks that compute what ONNX Runtime computes
    /// </summary>
    public class OnnxConvolution3DConversionTests
    {
        private const int FLOAT = 1;

        private static Action<ProtoWriter> Ints(string name, params long[] values) => G.IntsAttribute(name, values);

        private static byte[] Model(G graph, string output, long[] inputShape) => graph.ToModel(new[] { ("input", FLOAT, inputShape) }, new[] { (output, FLOAT) }, 13);

        private static string Conv(G graph, string x, long[] weightShape, int seed, params Action<ProtoWriter>[] attributes)
        {
            int count = (int)weightShape.Aggregate(1L, (a, b) => a * b);
            var inputs = new[] { x, graph.FloatTensor("w", Values(seed, count, 0.5f), weightShape), graph.FloatTensor("b", Values(seed + 1, (int)weightShape[0], 0.3f), weightShape[0]) };
            return graph.Node("Conv", inputs, G.Attributes(attributes.Append(Ints("kernel_shape", weightShape.Skip(2).ToArray())).ToArray()));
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
            float[][] samples = Samples(20, 4, size);
            float[][] expected = RunBatch(model, samples, sampleShape);
            for (int s = 0; s < samples.Length; s++)
            {
                float[] actual = network.Propagate(samples[s].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                OnnxExportTests.AssertClose(new[] { expected[s] }, new[] { actual }, $"the converted network for sample {s}", 1e-5f);
            }

            return network;
        }

        /// <summary>
        /// conv 3 x 1 x 3 (frame padding, column stride) → batch norm → relu → depthwise dilated conv 1 x 3 x 3 → max pool
        /// 2 x 2 x 1 with frame padding → conv transpose 2 x 2 x 2 with stride (2, 1, 2), row padding and frame output
        /// padding → trilinear upsampling of the rows → average pool 3 x 2 x 2 with padding → global average → linear →
        /// soft-max
        /// </summary>
        private static byte[] PyTorch3DCnn()
        {
            var g = new G();
            string x = Conv(g, "input", new long[] { 4, 2, 3, 1, 3 }, 1, Ints("pads", 1, 0, 1, 1, 0, 1), Ints("strides", 1, 1, 2));
            x = g.Node("Relu", new[] { BatchNorm(g, x, 4, 3) });
            x = Conv(g, x, new long[] { 4, 1, 1, 3, 3 }, 7, Ints("pads", 0, 2, 1, 0, 2, 1), Ints("dilations", 1, 2, 1), G.IntAttribute("group", 4));
            x = g.Node("MaxPool", new[] { x }, G.Attributes(Ints("kernel_shape", 2, 2, 1), Ints("strides", 2, 2, 1), Ints("pads", 1, 0, 0, 1, 0, 0)));
            x = g.Node("ConvTranspose", new[] { x, g.FloatTensor("wt", Values(9, 4 * 2 * 8, 0.5f), 4, 2, 2, 2, 2), g.FloatTensor("bt", Values(10, 2, 0.2f), 2) },
                       G.Attributes(Ints("strides", 2, 1, 2), Ints("pads", 0, 1, 0, 0, 1, 0), Ints("output_padding", 1, 0, 0)));
            x = g.Node("Tanh", new[] { x });
            x = g.Node("Resize", new[] { x, string.Empty, g.FloatTensor("scales", new float[] { 1, 1, 1, 2, 1 }, 5) },
                       G.Attributes(G.StringAttribute("mode", "linear"), G.StringAttribute("coordinate_transformation_mode", "pytorch_half_pixel")));
            x = g.Node("AveragePool", new[] { x }, G.Attributes(Ints("kernel_shape", 3, 2, 2), Ints("strides", 1, 1, 1), Ints("pads", 1, 0, 1, 1, 0, 1)));
            x = g.Node("GlobalAveragePool", new[] { x });
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));
            x = g.Node("Gemm", new[] { x, g.FloatTensor("wd", Values(11, 3 * 2, 0.5f), 3, 2), g.FloatTensor("bd", Values(12, 3, 0.2f), 3) }, G.IntAttribute("transB", 1));
            x = g.Node("Softmax", new[] { x }, G.IntAttribute("axis", 1));
            return Model(g, x, new long[] { -1, 2, 5, 6, 6 });
        }

        [Fact]
        public void PyTorch3DCnn_ComputesWhatTheGraphComputes()
        {
            IConvolutionalNetwork network = AssertConverts(PyTorch3DCnn(), 2, 5, 6, 6);

            Assert.Equal(5, network.InputDepth);
            Assert.True(network.OutputApplySoftMax);
            var layers = ((ConvolutionalNetwork)network).Layers;
            Assert.Equal(new[]
            {
                new Shape(4, 5, 6, 3), new Shape(4, 5, 6, 3), new Shape(4, 5, 6, 3), new Shape(4, 3, 3, 3), new Shape(2, 7, 2, 6), new Shape(2, 7, 4, 6),
                new Shape(2, 7, 3, 7), new Shape(2, 1, 1), new Shape(3, 1, 1)
            }, layers.Select(x => x.OutputShape));

            var first = (ConvolutionLayer)layers[0];
            Assert.Equal(new Triple(3, 1, 3), first.Kernel);
            Assert.Equal(new Triple(1, 1, 2), first.Stride);
            Assert.Equal(new Triple(1, 0, 1), first.Padding);
            var depthwise = (ConvolutionLayer)layers[2];
            Assert.Equal((4, new Triple(1, 2, 1)), (depthwise.Groups, depthwise.Dilation));
            var transposed = (TransposedConvolutionLayer)layers[4];
            Assert.Equal((new Triple(2, 1, 2), new Triple(0, 1, 0), new Triple(1, 0, 0)), (transposed.Stride, transposed.Padding, transposed.OutputPadding));
            Assert.Equal(UpsamplingMode.Trilinear, ((UpsamplingLayer)layers[5]).Mode);

        }

        [Fact]
        public void PyTorch3DCnn_TrainsFurther()
        {
            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(PyTorch3DCnn()), OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            network.Training = true;

            Quad[][] inputs = Samples(40, 6, network.InputSize).Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            Quad[][] targets = inputs.Select((x, i) => Enumerable.Range(0, 3).Select(c => (Quad)(c == i % 3 ? 1 : 0)).ToArray()).ToArray();

            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 60; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first / 2, $"loss went from {first} to {last}");
        }

        [Fact]
        public void GlobalMaxPoolAndNearestUpsamplingOfAVolume_Convert()
        {
            var g = new G();
            string x = g.Node("Resize", new[] { "input", string.Empty, g.FloatTensor("scales", new float[] { 1, 1, 2, 1, 3 }, 5) },
                              G.Attributes(G.StringAttribute("mode", "nearest"), G.StringAttribute("coordinate_transformation_mode", "asymmetric"),
                                           G.StringAttribute("nearest_mode", "floor")));
            x = Conv(g, x, new long[] { 3, 2, 2, 2, 1 }, 5);
            x = g.Node("GlobalMaxPool", new[] { x });
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));
            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 2, 3, 2, 2 }), 2, 3, 2, 2);
            Assert.Equal(new Shape(3, 1, 1, 1), ((ConvolutionalNetwork)network).Layers[^1].OutputShape);
        }

        [Fact]
        public void ChannelsLastVolume_FlattensInTheRightOrder()
        {
            // Keras writes [batch, depth, height, width, channels] before its dense layers
            var g = new G();
            string x = Conv(g, "input", new long[] { 3, 2, 1, 2, 2 }, 5);
            x = g.Node("Transpose", new[] { x }, Ints("perm", 0, 2, 3, 4, 1));
            x = g.Node("Flatten", new[] { x }, G.IntAttribute("axis", 1));
            x = g.Node("MatMul", new[] { x, g.FloatTensor("w", Values(3, 3 * 2 * 2 * 3 * 2, 0.5f), 3 * 2 * 2 * 3, 2) });
            AssertConverts(Model(g, x, new long[] { -1, 2, 2, 3, 4 }), 2, 2, 3, 4);
        }

        [Fact]
        public void AddOfAVolumeAndTheInput_ConvertsAsASkipConnection()
        {
            // no residual block (one convolution), so the sum becomes a skip connection from the input
            var g = new G();
            string a = Conv(g, "input", new long[] { 1, 1, 1, 1, 1 }, 1);
            string x = g.Node("Add", new[] { a, "input" });
            IConvolutionalNetwork network = AssertConverts(Model(g, x, new long[] { -1, 1, 2, 2, 2 }), 1, 2, 2, 2);
            Assert.Contains(((ConvolutionalNetwork)network).Layers, layer => layer is SkipMergeLayer { Concatenate: false });
        }

        [Fact]
        public void Unsupported3DNodes_AreRefused()
        {
            // average pooling that counts the padding
            var g = new G();
            string x = g.Node("AveragePool", new[] { "input" }, G.Attributes(Ints("kernel_shape", 2, 2, 2), Ints("pads", 1, 1, 1, 1, 1, 1), G.IntAttribute("count_include_pad", 1)));
            NotSupportedException exception = Assert.Throws<NotSupportedException>(() => OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(Model(g, x, new long[] { -1, 1, 3, 3, 3 }))));
            Assert.Contains("counts the padding", exception.Message, StringComparison.Ordinal);

            // more than three spatial axes
            g = new G();
            x = g.Node("Relu", new[] { "input" });
            Assert.Throws<NotSupportedException>(() => OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(Model(g, x, new long[] { -1, 1, 2, 2, 2, 2 }))));
        }
    }
}
