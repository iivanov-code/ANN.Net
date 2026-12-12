using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using ANN.Net.Onnx;
using Microsoft.ML.OnnxRuntime;
using Xunit;
using static ANN.Net.Tests.Networks.OnnxRuntimeReference;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Tensors kept in external files load from the model's directory, at their offset and length, and locations that
    /// leave the directory or bytes outside the file are refused
    /// </summary>
    public sealed class OnnxExternalDataTests : IDisposable
    {
        private readonly string root;
        private readonly string directory;
        private readonly List<string> links = new List<string>();

        public OnnxExternalDataTests()
        {
            this.root = Path.Combine(Path.GetTempPath(), $"onnx-external-{Guid.NewGuid():N}");
            this.directory = Path.Combine(this.root, "model");
            Directory.CreateDirectory(Path.Combine(this.directory, "data"));
            File.WriteAllBytes(Path.Combine(this.root, "outside.bin"), new byte[64]);
        }

        public void Dispose()
        {
            // links go first, so that deleting the directory cannot follow one out of it
            foreach (string link in this.links)
            {
                if (Directory.Exists(link)) Directory.Delete(link);
                else File.Delete(link);
            }

            Directory.Delete(this.root, recursive: true);
        }

        private static readonly float[] Weights = Random(5, -1, 1, 3, 4).Data;
        private static readonly float[] Bias = { 0.5f, -0.25f, 1, 2 };

        private static byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

        /// <summary>
        /// x · W + B with W at bytes 16 to 64 of weights.bin and B, the whole of data/bias.bin
        /// </summary>
        private byte[] WriteModel(string weightsLocation = "weights.bin", string offset = "16", string length = "48", string biasLocation = "data/bias.bin")
        {
            File.WriteAllBytes(Path.Combine(this.directory, "weights.bin"), new byte[16].Concat(Bytes(Weights)).Concat(new byte[8]).ToArray());
            File.WriteAllBytes(Path.Combine(this.directory, "data", "bias.bin"), Bytes(Bias));

            var g = new G();
            var entries = new List<KeyValuePair<string, string>> { new("location", weightsLocation) };
            if (offset != null) entries.Add(new("offset", offset));
            if (length != null) entries.Add(new("length", length));
            string w = g.ExternalTensor("W", FLOAT, entries, 3, 4);
            string b = g.ExternalTensor("B", FLOAT, new[] { new KeyValuePair<string, string>("location", biasLocation) }, 4);
            string output = g.Node("Add", new[] { g.Node("MatMul", new[] { "x", w }), b });
            byte[] model = g.ToModel(new[] { ("x", FLOAT, new long[] { 2, 3 }) }, new[] { (output, FLOAT) }, 13);
            File.WriteAllBytes(Path.Combine(this.directory, "model.onnx"), model);
            return model;
        }

        [Fact]
        public void Load_ReadsExternalDataRelativeToTheModel()
        {
            byte[] model = this.WriteModel();
            string path = Path.Combine(this.directory, "model.onnx");
            OnnxTensor x = Random(6, -1, 1, 2, 3);

            using var session = new InferenceSession(path);
            string output = session.OutputMetadata.Keys.Single();
            var expected = RunSession(session, new[] { "x" }, new[] { x }, new[] { output });
            var inputs = new Dictionary<string, OnnxTensor> { ["x"] = x };

            AssertSame("Load(path)", expected, OnnxImporter.Load(path).Run(inputs), new[] { output });
            AssertSame("Load(bytes, directory)", expected, OnnxImporter.Load(model, this.directory).Run(inputs), new[] { output });
            using (var stream = new MemoryStream(model))
            {
                AssertSame("Load(stream, directory)", expected, OnnxImporter.Load(stream, this.directory).Run(inputs), new[] { output });
            }

            // the tensors hold the bytes at their offsets
            OnnxModel imported = OnnxImporter.Load(path);
            Assert.Equal(Weights, imported.Constants.Values.First(t => t.Length == 12).Data);
            Assert.Equal(16, imported.ParameterCount);

            // without the length the tensor runs to the end of the file, which here is 8 bytes too long
            this.WriteModel(length: null);
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(path));
        }

        [Fact]
        public void Load_NeedsTheDirectoryOfExternalData()
        {
            byte[] model = this.WriteModel();
            InvalidDataException exception = Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(model));
            Assert.Contains("weights.bin", exception.Message, StringComparison.Ordinal);
            Assert.Throws<DirectoryNotFoundException>(() => OnnxImporter.Load(model, Path.Combine(this.root, "missing")));
        }

        [Theory]
        [InlineData("../outside.bin")]
        [InlineData("data/../../outside.bin")]
        [InlineData("..\\outside.bin")]
        [InlineData("./../model/../outside.bin")]
        [InlineData("missing.bin")]
        [InlineData("data")]
        [InlineData("")]
        [InlineData("C:outside.bin")]
        public void Load_RefusesLocationsOutsideTheDirectory(string location)
        {
            byte[] model = this.WriteModel(weightsLocation: location);
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(model, this.directory));
        }

        [Fact]
        public void Load_RefusesAbsoluteLocations()
        {
            byte[] model = this.WriteModel(weightsLocation: Path.Combine(this.root, "outside.bin"));
            InvalidDataException exception = Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(model, this.directory));
            Assert.Contains("absolute", exception.Message, StringComparison.Ordinal);

            // even one inside the directory
            model = this.WriteModel(weightsLocation: Path.Combine(this.directory, "weights.bin"));
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(model, this.directory));
        }

        [Theory]
        [InlineData("100000", "48")]
        [InlineData("16", "64")]
        [InlineData("72", "48")]
        [InlineData("-4", "48")]
        [InlineData("16", "-48")]
        [InlineData("sixteen", "48")]
        [InlineData("16", "40")]
        public void Load_RefusesBytesOutsideTheFile(string offset, string length)
        {
            byte[] model = this.WriteModel(offset: offset, length: length);
            InvalidDataException exception = Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(model, this.directory));

            // refused before anything is read
            Assert.Null(exception.InnerException);
        }

        [Fact]
        public void Load_RefusesSymbolicLinksOutOfTheDirectory()
        {
            string fileLink = Path.Combine(this.directory, "link.bin");
            string directoryLink = Path.Combine(this.directory, "up");
            string insideLink = Path.Combine(this.directory, "inside.bin");
            try
            {
                File.CreateSymbolicLink(fileLink, Path.Combine(this.root, "outside.bin"));
                this.links.Add(fileLink);
                Directory.CreateSymbolicLink(directoryLink, this.root);
                this.links.Add(directoryLink);
                File.CreateSymbolicLink(insideLink, Path.Combine("data", "..", "weights.bin"));
                this.links.Add(insideLink);
            }
            catch (Exception exception) when (OperatingSystem.IsWindows() && exception is IOException or UnauthorizedAccessException)
            {
                // creating symbolic links needs privileges on Windows
                return;
            }

            InvalidDataException refused = Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(this.WriteModel(weightsLocation: "link.bin"), this.directory));
            Assert.Contains("symbolic link", refused.Message, StringComparison.Ordinal);
            Assert.Throws<InvalidDataException>(() => OnnxImporter.Load(this.WriteModel(weightsLocation: "up/outside.bin"), this.directory));

            // a link that stays inside the directory is followed, also when the directory is reached through a link, and
            // so is a path through a link out that comes back in
            OnnxModel model = OnnxImporter.Load(this.WriteModel(weightsLocation: "inside.bin"), this.directory);
            Assert.Equal(Weights, model.Constants.Values.First(t => t.Length == 12).Data);
            model = OnnxImporter.Load(this.WriteModel(weightsLocation: "up/model/weights.bin"), this.directory);
            Assert.Equal(Weights, model.Constants.Values.First(t => t.Length == 12).Data);
            model = OnnxImporter.Load(this.WriteModel(weightsLocation: "weights.bin"), Path.Combine(directoryLink, "model"));
            Assert.Equal(Weights, model.Constants.Values.First(t => t.Length == 12).Data);
        }
    }
}
