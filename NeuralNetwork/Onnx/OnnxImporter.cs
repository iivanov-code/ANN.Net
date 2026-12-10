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
    /// default domain and the operators of <see cref="SupportedOperators"/>, in 1-D and 2-D for convolutions and pools;
    /// a model with other operators, subgraphs or external data fails to load with <see cref="NotSupportedException"/>
    /// </summary>
    public static class OnnxImporter
    {
        public static IReadOnlyList<string> SupportedOperators { get; } = OnnxOperators.Supported.ToList();

        public static OnnxModel Load(string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);
            return Load(File.ReadAllBytes(filePath));
        }

        public static OnnxModel Load(Stream stream)
        {
            ArgumentNullException.ThrowIfNull(stream);
            using var copy = new MemoryStream();
            stream.CopyTo(copy);
            return Load(copy.ToArray());
        }

        public static OnnxModel Load(byte[] model)
        {
            ArgumentNullException.ThrowIfNull(model);
            return new OnnxModel(OnnxModelReader.Read(model));
        }

        /// <summary>
        /// Converts an imported multilayer perceptron, as PyTorch and Keras export it, into a matrix network that can be
        /// trained further: a chain of Gemm layers, or MatMul layers with an optional bias Add, each followed by an
        /// optional Relu, Sigmoid, Tanh, Softplus, Softsign, Atan, Sin or LeakyRelu (slope 0.01 or 0.25), with an optional
        /// Softmax at the end and Flatten, Identity or Dropout anywhere. Other graphs throw <see cref="NotSupportedException"/>
        /// </summary>
        public static IMatrixNetwork ToMatrixNetwork(OnnxModel model, OptimizerTypes optimizer = OptimizerTypes.Adam,
                                                     LossFunctionTypes lossType = LossFunctionTypes.Squared)
        {
            ArgumentNullException.ThrowIfNull(model);
            return OnnxDenseConverter.Convert(model, optimizer, lossType);
        }
    }
}
