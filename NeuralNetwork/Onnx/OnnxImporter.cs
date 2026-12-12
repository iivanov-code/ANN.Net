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
