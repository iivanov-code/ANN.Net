using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Skip connections: a Concat along the channels, or an Add that is no residual block, of a value and one computed
    /// before it on the same chain (or the input) becomes a skip merge of the earlier value, which the layer that
    /// computed it saves, as the decoder of a U-Net reads the encoder levels. The two values must have the same depth,
    /// height and width; crops, channel slices and pooling of the earlier value are not converted
    /// </summary>
    internal sealed partial class OnnxConvolutionalConverter
    {
        /// <summary>
        /// The skip merge of the two operands of a Concat or Add, or null when neither is computed before the other
        /// </summary>
        private Tensor SkipMerge(OnnxNode node, Tensor[] operands, bool concatenate)
        {
            if (operands.Length != 2) throw Unsupported(node, "only two values can be merged");
            if (operands.Any(o => o.Layout != Layout.Spatial || o.Columns != null) || operands[0].Rank != operands[1].Rank)
                throw Unsupported(node, "only values of shape [batch, channels, ...] of the same rank can be merged");

            Tensor first = operands[0], second = operands[1];
            int skip;
            if (ReferenceEquals(first.Chain, second.Chain) || Precedes(second.Chain, first.Chain)) skip = 1;
            else if (Precedes(first.Chain, second.Chain)) skip = 0;
            else return null;

            Tensor main = operands[1 - skip], saved = operands[skip];
            Shape shape = Shape(main), savedShape = Shape(saved);
            if (savedShape.Depth != shape.Depth || savedShape.Height != shape.Height || savedShape.Width != shape.Width)
                throw Unsupported(node, $"the merged values {savedShape} and {shape} must have the same depth, height and width");
            if (!concatenate && savedShape.Channels != shape.Channels) throw Unsupported(node, $"the added values {savedShape} and {shape} must have as many channels");
            if (DenseMode(main.Chain)) throw Unsupported(node, "the merge follows a fully connected layer without a Reshape to an image");

            Shape output = concatenate ? new Shape(shape.Channels + savedShape.Channels, shape.Depth, shape.Height, shape.Width) : shape;
            return Append(main, new SkipMergeSpec(node.Name, shape, output, saved.Chain, concatenate, skip == 0), main.Rank);
        }

        private Tensor Concatenate(OnnxNode node, Tensor[] operands)
        {
            int rank = operands[0].Rank;
            if (OnnxConversion.Axis((int)OnnxConversion.Int(node, "axis", 1), rank, clamp: false) != 1) throw Unsupported(node, "only the concatenation of channels is supported");
            return SkipMerge(node, operands, concatenate: true)
                   ?? throw Unsupported(node, "its two inputs must be a value and one computed before it on the same path, as the skip connections of a U-Net");
        }

        /// <summary>
        /// Whether <paramref name="earlier"/> (null for the input) is <paramref name="later"/> or comes before it
        /// </summary>
        private static bool Precedes(Chain earlier, Chain later)
        {
            if (earlier == null) return true;
            for (Chain c = later; c != null; c = c.Previous)
            {
                if (ReferenceEquals(c, earlier)) return true;
            }

            return false;
        }

        /// <summary>
        /// Names the values the skip merges of <paramref name="path"/> read, sets them on the merges and returns the name
        /// of every layer's saved output (null for none) and of the saved input
        /// </summary>
        private static (string[] Layers, string Input) SkipNames(List<Chain> path)
        {
            var names = new Dictionary<Chain, string>();
            string input = null;
            var layers = new string[path.Count];
            foreach (SkipMergeSpec merge in path.Select(x => x.Layer).OfType<SkipMergeSpec>())
            {
                if (merge.Source == null)
                {
                    input ??= "input";
                    merge.From = input;
                    continue;
                }

                int index = path.FindIndex(c => ReferenceEquals(c, merge.Source));
                if (index < 0)
                {
                    throw new System.NotSupportedException($"The node {merge.Node} (merge) does not convert to {Target}: the value it reads became part of another layer, "
                                                         + "such as a residual block or an activation moved before a pooling");
                }

                if (!names.TryGetValue(merge.Source, out string name))
                {
                    name = "skip" + names.Count.ToString(CultureInfo.InvariantCulture);
                    names[merge.Source] = name;
                    layers[index] = name;
                }

                merge.From = name;
            }

            return (layers, input);
        }

        private sealed class SkipMergeSpec : LayerSpec
        {
            public SkipMergeSpec(string node, Shape input, Shape output, Chain source, bool concatenate, bool skipFirst)
                : base(node, input, output)
            {
                Source = source;
                Concatenate = concatenate;
                SkipFirst = skipFirst;
            }

            /// <summary>
            /// The chain of the merged value; null for the input
            /// </summary>
            public Chain Source { get; }

            public bool Concatenate { get; }

            public bool SkipFirst { get; }

            /// <summary>
            /// The name of the saved value, once the path is known
            /// </summary>
            public string From { get; set; }

            public override bool Activatable => true;

            public override ConvolutionalLayerSettings Settings() => Concatenate
                ? new ConcatenateSkipSettings { From = From, SkipFirst = SkipFirst, ActivationType = ActivationType }
                : new AddSkipSettings { From = From, ActivationType = ActivationType };

            public override void Load(IConvolutionalLayer layer)
            {
                // no weights
            }
        }
    }
}
