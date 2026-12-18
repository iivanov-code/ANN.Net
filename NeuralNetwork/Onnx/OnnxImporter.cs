using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Onnx;

namespace ANN.Net
{
    /// <summary>
    /// Loads ONNX models, such as those exported from PyTorch, TensorFlow, scikit-learn or <see cref="OnnxExporter"/>,
    /// and runs them as <see cref="OnnxModel"/>s without ONNX Runtime or any other library. It reads every opset of the
    /// default domain and the operators of <see cref="SupportedOperators"/>: among them the recurrent LSTM, GRU and RNN
    /// with all their attributes, the control flow of If, Loop and Scan (opset 9 on) with subgraphs that read the values
    /// around them, and convolutions and pools of one, two, three or more spatial axes. Tensors kept in external files
    /// are read from the directory of the model. A model with other operators fails to load with
    /// <see cref="NotSupportedException"/>, a malformed one or one whose external data cannot be read safely with
    /// <see cref="InvalidDataException"/>
    /// </summary>
    public static class OnnxImporter
    {
        /// <summary>
        /// The operators of the default ONNX domain that imported models may use, in ordinal order
        /// </summary>
        public static IReadOnlyList<string> SupportedOperators { get; } = OnnxOperators.Supported.ToList();

        /// <summary>
        /// Loads a model file. Tensors whose data_location is EXTERNAL are read from the files their location names,
        /// relative to the directory of the model file, which they must not leave (no absolute paths, no "..", no symbolic
        /// links out of it), and from the offset and length they give, which must lie inside the file
        /// </summary>
        public static OnnxModel Load(string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);
            string fullPath = Path.GetFullPath(filePath);
            return new OnnxModel(OnnxModelReader.Read(File.ReadAllBytes(fullPath), Path.GetDirectoryName(fullPath)));
        }

        /// <summary>
        /// Loads a model from a stream; a model with external data needs the overload that names its directory
        /// </summary>
        public static OnnxModel Load(Stream stream)
        {
            ArgumentNullException.ThrowIfNull(stream);
            return Load(ReadAll(stream));
        }

        /// <summary>
        /// Loads a model from a stream, with its external data read from files of
        /// <paramref name="externalDataDirectory"/> as <see cref="Load(string)"/> reads them from the model's directory
        /// </summary>
        public static OnnxModel Load(Stream stream, string externalDataDirectory)
        {
            ArgumentNullException.ThrowIfNull(stream);
            return Load(ReadAll(stream), externalDataDirectory);
        }

        /// <summary>
        /// Loads a model from its bytes; a model with external data needs the overload that names its directory
        /// </summary>
        public static OnnxModel Load(byte[] model)
        {
            ArgumentNullException.ThrowIfNull(model);
            return new OnnxModel(OnnxModelReader.Read(model));
        }

        /// <summary>
        /// Loads a model from its bytes, with its external data read from files of <paramref name="externalDataDirectory"/>
        /// as <see cref="Load(string)"/> reads them from the model's directory
        /// </summary>
        public static OnnxModel Load(byte[] model, string externalDataDirectory)
        {
            ArgumentNullException.ThrowIfNull(model);
            ArgumentException.ThrowIfNullOrEmpty(externalDataDirectory);
            string directory = Path.GetFullPath(externalDataDirectory);
            if (!Directory.Exists(directory)) throw new DirectoryNotFoundException($"The directory of the external data {directory} does not exist");
            return new OnnxModel(OnnxModelReader.Read(model, directory));
        }

        private static byte[] ReadAll(Stream stream)
        {
            using var copy = new MemoryStream();
            stream.CopyTo(copy);
            return copy.ToArray();
        }

        /// <summary>
        /// Converts an imported multilayer perceptron, as PyTorch and Keras export it, into a matrix network that can be
        /// trained further: a chain of Gemm layers, or MatMul layers with an optional bias Add, each followed by an
        /// optional BatchNormalization (folded into the layer's weights) and an optional activation, with an optional
        /// Softmax at the end and Flatten, Identity or Dropout anywhere. Reshape and Squeeze convert where they only
        /// flatten to [batch, features], also with shapes computed from Shape nodes as x.view(x.size(0), -1) exports.
        /// The activations are Relu, Sigmoid, Tanh, Softplus, Softsign, Atan, Sin, LeakyRelu and PRelu (slope 0.01 or
        /// 0.25), HardSigmoid (alpha 1/6), Gelu with the tanh approximation and Shrink, or any graph of elementwise nodes
        /// that computes an activation of ANN.Net, such as x * Sigmoid(x) for SWISH. Other graphs throw
        /// <see cref="NotSupportedException"/>
        /// </summary>
        public static IMatrixNetwork ToMatrixNetwork(OnnxModel model, OptimizerTypes optimizer = OptimizerTypes.Adam,
                                                     LossFunctionTypes lossType = LossFunctionTypes.Squared)
        {
            ArgumentNullException.ThrowIfNull(model);
            return OnnxDenseConverter.Convert(model, optimizer, lossType);
        }

        /// <summary>
        /// Converts an imported convolutional network, as PyTorch and Keras (tf2onnx) export it in NCHW layout, into a
        /// convolutional network that can be trained further. The input is [batch, channels, height, width],
        /// [batch, channels, length] for 1-D convolutions, or [batch, values] reshaped to an image (as
        /// <see cref="OnnxExporter"/> writes it). These convert:
        /// <list type="bullet">
        /// <item>Conv with an optional bias, also grouped, dilated and 1-D, with the same stride, padding and dilation for
        /// rows and columns (1-D convolutions may differ); ConvTranspose without groups and dilation</item>
        /// <item>BatchNormalization with its scale, bias, running mean and variance, epsilon and momentum; after a fully
        /// connected layer it is folded into the weights</item>
        /// <item>MaxPool and AveragePool (count_include_pad only without padding), GlobalAveragePool, GlobalMaxPool over a
        /// square image, ReduceMean and ReduceMax over all positions, Resize and Upsample by whole factors (nearest, or
        /// linear with half-pixel centers)</item>
        /// <item>Asymmetric pads and auto_pad where they give the same windows as equal padding at both ends</item>
        /// <item>Flatten, and Reshape, Squeeze and Unsqueeze that keep the batch first, also with shapes computed from
        /// Shape nodes; a Reshape from flat values to an image becomes a reshape layer. A Transpose to channels last
        /// followed by a flattening, as Keras flattens, reorders the weights of the next layer</item>
        /// <item>Gemm, or MatMul with an optional bias Add, on flattened values</item>
        /// <item>The activations of <see cref="ToMatrixNetwork"/> plus HardSigmoid, Gelu with the tanh approximation,
        /// PRelu with one slope and Shrink, each after a layer with weights, a batch normalization or a residual
        /// block; an activation that never decreases may also follow max pooling</item>
        /// <item>A residual Add whose branches are what <c>ResidualBlockSettings</c> builds: conv 3x3 → batch norm →
        /// activation → conv 3x3 → batch norm, added to the input or to conv 1x1 → batch norm, then the same activation.
        /// Convolutions with a bias instead of batch normalization, as PyTorch exports them, convert as well. On volumes the
        /// convolutions are 3x3x3 and 1x1x1 (<c>ResidualBlock3DSettings</c>), and a squeeze-and-excitation before the Add
        /// becomes the block's <c>SqueezeExcitationReduction</c></item>
        /// <item>InstanceNormalization (instance normalization; between a Reshape to [batch, groups, -1] and back, group
        /// normalization; on channels-last values, layer normalization of the channels), GroupNormalization, and
        /// LayerNormalization over all values after the batch or over the channels of channels-last values; a Mul and an
        /// Add of constants right after one become its scale and shift</item>
        /// <item>The product of a value with the sigmoid of its global average pooling through two 1x1 convolutions or
        /// fully connected layers, which becomes squeeze-and-excitation</item>
        /// <item>Dropout, which becomes a dropout layer, Identity, and Softmax over all values at the end</item>
        /// </list>
        /// Anything else throws <see cref="NotSupportedException"/> naming the node. The network starts with
        /// <see cref="ITrainingMode.Training"/> false, so batch normalization uses its running averages as the model
        /// does; set it to true to train with the statistics of every image
        /// </summary>
        /// <param name="optimizer">The optimizer of every weight</param>
        /// <param name="lossType">Convolutional networks train soft-max outputs with <see cref="LossFunctionTypes.CrossEntropy"/>
        /// and other outputs with <see cref="LossFunctionTypes.Squared"/>; null takes the one that fits the model, another
        /// value throws <see cref="ArgumentException"/></param>
        public static IConvolutionalNetwork ToConvolutionalNetwork(OnnxModel model, OptimizerTypes optimizer = OptimizerTypes.Adam, LossFunctionTypes? lossType = null)
        {
            ArgumentNullException.ThrowIfNull(model);
            return OnnxConvolutionalConverter.Convert(model, optimizer, lossType);
        }

        /// <summary>
        /// Converts an imported recurrent network, as PyTorch and Keras (tf2onnx) export it, into a recurrent network
        /// that can be trained further. The input is [steps, batch, features], or [batch, steps, features] with a
        /// Transpose in front of the first layer; the network reads one sequence at a time. These convert:
        /// <list type="bullet">
        /// <item>LSTM (also with peepholes), GRU and RNN with Tanh, forward, reverse or
        /// bidirectional, with their default activations, and with zero or no initial states (also zeros built with
        /// Shape and ConstantOfShape for the batch size)</item>
        /// <item>Stacks of them with the same cell, direction and hidden size, joined by the Squeeze, Transpose and
        /// Reshape nodes that keep every step's hidden vectors together (both directions side by side)</item>
        /// <item>An output layer at every step: MatMul with an optional bias Add, or Gemm, then an optional Softmax over
        /// the outputs. A model that ends with its recurrent layers gets an output layer that passes them on</item>
        /// </list>
        /// The gates are mapped from the ONNX order (LSTM i, o, f, c; GRU z, r, h) and the two ONNX biases are added.
        /// A GRU with linear_before_reset 1, as PyTorch's nn.GRU and Keras's GRU with reset_after (their default) export
        /// it, becomes a GRU with <see cref="Abstractions.Settings.RecurrentNetworkSettings.GruResetAfter"/>, whose candidate keeps Rb_h apart
        /// as the bias inside the reset gate; all layers of a stack must agree on it.
        /// Anything else throws <see cref="NotSupportedException"/> naming the node, among them other activations, clip,
        /// input_forget, sequence_lens, non-zero initial states, and reading the last hidden or cell state
        /// </summary>
        /// <param name="optimizer">The optimizer of every weight</param>
        /// <param name="lossType">Recurrent networks train soft-max outputs with <see cref="LossFunctionTypes.CrossEntropy"/>
        /// and other outputs with <see cref="LossFunctionTypes.Squared"/>; null takes the one that fits the model, another
        /// value throws <see cref="ArgumentException"/></param>
        public static IRecurrentNetwork ToRecurrentNetwork(OnnxModel model, OptimizerTypes optimizer = OptimizerTypes.Adam, LossFunctionTypes? lossType = null)
        {
            ArgumentNullException.ThrowIfNull(model);
            return OnnxRecurrentConverter.Convert(model, optimizer, lossType);
        }
    }
}
