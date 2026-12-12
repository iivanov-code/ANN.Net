using System;
using System.Collections.Generic;
using ANN.Net.Onnx;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeReference;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The importer's convolutions and pools of three spatial axes compute what ONNX Runtime computes
    /// </summary>
    public class OnnxVolumeImportTests
    {
        private static Action<ProtoWriter> A(params Action<ProtoWriter>[] attributes) => G.Attributes(attributes);

        private static Action<ProtoWriter> I(string name, long value) => G.IntAttribute(name, value);

        private static Action<ProtoWriter> Is(string name, params long[] values) => G.IntsAttribute(name, values);

        private static Action<ProtoWriter> S(string name, string value) => G.StringAttribute(name, value);

        public static IEnumerable<object[]> Convolutions() => new[]
        {
            new object[] { "plain", new[] { 1, 2, 5, 6, 4 }, new[] { 3, 2, 3, 3, 2 }, A() },
            new object[] { "padded and strided", new[] { 2, 3, 7, 6, 5 }, new[] { 4, 3, 3, 2, 3 }, A(Is("pads", 1, 0, 2, 2, 1, 0), Is("strides", 2, 3, 1)) },
            new object[] { "dilated", new[] { 1, 2, 7, 7, 6 }, new[] { 3, 2, 3, 2, 2 }, A(Is("dilations", 2, 3, 1), Is("pads", 2, 1, 0, 1, 2, 1)) },
            new object[] { "grouped", new[] { 1, 4, 5, 4, 4 }, new[] { 6, 2, 3, 3, 3 }, A(I("group", 2), Is("pads", 1, 1, 1, 1, 1, 1), Is("strides", 1, 2, 1)) },
            new object[] { "depthwise", new[] { 1, 3, 4, 5, 4 }, new[] { 3, 1, 2, 3, 2 }, A(I("group", 3)) },
            new object[] { "same upper", new[] { 1, 2, 5, 6, 7 }, new[] { 3, 2, 3, 4, 2 }, A(S("auto_pad", "SAME_UPPER"), Is("strides", 2, 2, 3)) },
            new object[] { "same lower", new[] { 1, 2, 5, 6, 7 }, new[] { 3, 2, 3, 4, 2 }, A(S("auto_pad", "SAME_LOWER"), Is("strides", 2, 1, 2)) },
            new object[] { "valid", new[] { 1, 2, 6, 5, 7 }, new[] { 3, 2, 2, 2, 3 }, A(S("auto_pad", "VALID"), Is("strides", 2, 2, 2)) },
        };

        [Theory]
        [MemberData(nameof(Convolutions))]
        public void Conv3D_MatchesOnnxRuntime(string label, int[] input, int[] weights, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            Check(label, 13, (g, n) => g.Node("Conv", new[] { n[0], n[1], g.FloatTensor("b", Random(4, -1, 1, weights[0]).Data, weights[0]) }, attributes),
                  Random(1, -2, 2, input), Random(3, -1, 1, weights));
            Check(label + " without bias", 13, (g, n) => g.Node("Conv", n, attributes), Random(1, -2, 2, input), Random(3, -1, 1, weights));
        }

        public static IEnumerable<object[]> TransposedConvolutions() => new[]
        {
            new object[] { "plain", new[] { 1, 3, 3, 4, 2 }, new[] { 3, 2, 3, 2, 3 }, 1, A() },
            new object[] { "strided", new[] { 2, 2, 3, 4, 3 }, new[] { 2, 2, 3, 2, 2 }, 1, A(Is("strides", 2, 3, 1), Is("pads", 1, 0, 0, 0, 1, 1), Is("output_padding", 1, 2, 0)) },
            new object[] { "grouped and dilated", new[] { 1, 4, 3, 3, 3 }, new[] { 4, 3, 2, 2, 2 }, 2, A(I("group", 2), Is("dilations", 2, 1, 2), Is("strides", 2, 2, 1)) },
            new object[] { "output shape", new[] { 1, 2, 3, 3, 2 }, new[] { 2, 2, 3, 3, 2 }, 1, A(Is("strides", 2, 2, 2), Is("output_shape", 6, 7, 4)) },
            new object[] { "same upper", new[] { 1, 2, 3, 4, 2 }, new[] { 2, 3, 3, 3, 2 }, 1, A(Is("strides", 2, 2, 2), S("auto_pad", "SAME_UPPER")) },
        };

        [Theory]
        [MemberData(nameof(TransposedConvolutions))]
        public void ConvTranspose3D_MatchesOnnxRuntime(string label, int[] input, int[] weights, int groups, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            int filters = weights[1] * groups;
            Check(label, 13, (g, n) => g.Node("ConvTranspose", new[] { n[0], n[1], g.FloatTensor("b", Random(4, -1, 1, filters).Data, filters) }, attributes),
                  Random(1, -2, 2, input), Random(3, -1, 1, weights));
            Check(label + " without bias", 13, (g, n) => g.Node("ConvTranspose", n, attributes), Random(1, -2, 2, input), Random(3, -1, 1, weights));
        }

        public static IEnumerable<object[]> Pools() => new[]
        {
            new object[] { "plain", new[] { 1, 2, 4, 6, 5 }, A(Is("kernel_shape", 2, 2, 2)) },
            new object[] { "strided and padded", new[] { 2, 2, 7, 6, 5 }, A(Is("kernel_shape", 3, 2, 3), Is("strides", 2, 2, 1), Is("pads", 1, 0, 1, 0, 1, 1)) },
            new object[] { "ceil mode", new[] { 1, 2, 7, 6, 5 }, A(Is("kernel_shape", 3, 3, 2), Is("strides", 2, 2, 2), I("ceil_mode", 1)) },
            new object[] { "ceil mode padded", new[] { 1, 1, 6, 5, 6 }, A(Is("kernel_shape", 3, 2, 3), Is("strides", 2, 2, 2), Is("pads", 1, 1, 0, 1, 0, 1), I("ceil_mode", 1)) },
            new object[] { "same upper", new[] { 1, 2, 7, 6, 4 }, A(Is("kernel_shape", 3, 2, 2), Is("strides", 2, 2, 3), S("auto_pad", "SAME_UPPER")) },
            new object[] { "same lower", new[] { 1, 2, 5, 6, 4 }, A(Is("kernel_shape", 2, 3, 2), Is("strides", 2, 1, 3), S("auto_pad", "SAME_LOWER")) },
        };

        [Theory]
        [MemberData(nameof(Pools))]
        public void Pools3D_MatchOnnxRuntime(string label, int[] input, object attributeWriter)
        {
            var attributes = (Action<ProtoWriter>)attributeWriter;
            Check("MaxPool " + label, 13, (g, n) => g.Node("MaxPool", n, attributes), Random(1, -2, 2, input));
            Check("AveragePool " + label, 13, (g, n) => g.Node("AveragePool", n, attributes), Random(1, -2, 2, input));
            Check("AveragePool counting padding " + label, 13, (g, n) => g.Node("AveragePool", n, A(attributes, I("count_include_pad", 1))), Random(1, -2, 2, input));
        }

        [Fact]
        public void DilatedAndGlobalPools3D_MatchOnnxRuntime()
        {
            Check("MaxPool dilated", 13, (g, n) => g.Node("MaxPool", n, A(Is("kernel_shape", 2, 2, 2), Is("dilations", 2, 1, 2), Is("pads", 1, 0, 1, 0, 1, 1))), Random(1, -2, 2, 1, 2, 6, 5, 6));
            Check("AveragePool dilated", 19, (g, n) => g.Node("AveragePool", n, A(Is("kernel_shape", 2, 2, 2), Is("dilations", 1, 2, 2), Is("strides", 1, 1, 2))), Random(1, -2, 2, 1, 2, 5, 6, 6));
            Check("Conv 4-D", 13, (g, n) => g.Node("Conv", n, A(Is("pads", 1, 0, 0, 1, 0, 1, 1, 0), Is("strides", 1, 2, 1, 1))), Random(1, -2, 2, 1, 2, 4, 3, 4, 5), Random(3, -1, 1, 3, 2, 2, 2, 3, 2));
            Check("ConvTranspose 4-D", 13, (g, n) => g.Node("ConvTranspose", n, A(Is("pads", 1, 0, 0, 1, 0, 1, 1, 0), Is("strides", 1, 2, 1, 2))), Random(1, -2, 2, 1, 2, 3, 3, 2, 3), Random(3, -1, 1, 2, 3, 2, 2, 3, 2));
            Check("GlobalAveragePool", 13, (g, n) => g.Node("GlobalAveragePool", n), Random(1, -2, 2, 2, 3, 4, 5, 3));
            Check("GlobalMaxPool", 13, (g, n) => g.Node("GlobalMaxPool", n), Random(1, -2, 2, 2, 3, 4, 5, 3));
            Check("Conv into pools", 13, (g, n) => g.Node("GlobalAveragePool", new[] { g.Node("MaxPool", new[] { g.Node("Relu", new[] { g.Node("Conv", n, Is("pads", 1, 1, 1, 1, 1, 1)) }) }, Is("kernel_shape", 2, 2, 2)) }),
                  Random(1, -2, 2, 1, 2, 6, 6, 6), Random(3, -1, 1, 4, 2, 3, 3, 3));
        }
    }
}
