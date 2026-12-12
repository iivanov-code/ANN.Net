using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using Microsoft.ML.OnnxRuntime;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Networks exported by <see cref="OnnxExporter"/> and run in ONNX Runtime compute the same values as <see cref="INetwork.Propagate"/>
    /// </summary>
    public class OnnxExportTests
    {
        private static float[][] Samples(int width)
        {
            var random = new Random(1);
            return Enumerable.Range(0, 8)
                             .Select(i => Enumerable.Range(0, width).Select(_ => i == 0 ? 0f : (float)((random.NextDouble() * 6) - 3)).ToArray())
                             .ToArray();
        }

        /// <param name="optimize">False runs the graph as written; ONNX Runtime otherwise may replace dequantized int8
        /// weights followed by a matrix product with an integer product that also quantizes the inputs</param>
        internal static float[][] Run(byte[] model, float[][] samples, string inputName = "input", bool optimize = true)
        {
            float[][] results = RunSession(model, samples, inputName, optimize);

            // every exported model also imports and computes what ONNX Runtime computes for the graph as written
            AssertClose(optimize ? RunSession(model, samples, inputName, false) : results, OnnxImporter.Load(model).PropagateBatch(samples), "the imported model");
            return results;
        }

        private static float[][] RunSession(byte[] model, float[][] samples, string inputName, bool optimize)
        {
            using var sessionOptions = new SessionOptions();
            if (!optimize) sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            using var session = new InferenceSession(model, sessionOptions);
            int width = samples[0].Length;
            float[] data = samples.SelectMany(x => x).ToArray();

            using OrtValue input = OrtValue.CreateTensorValueFromMemory(data, new long[] { samples.Length, width });
            using var runOptions = new RunOptions();
            using var results = session.Run(runOptions, new[] { inputName }, new[] { input }, session.OutputNames);

            float[] output = results[0].GetTensorDataAsSpan<float>().ToArray();
            int outputs = output.Length / samples.Length;
            return Enumerable.Range(0, samples.Length).Select(i => output.Skip(i * outputs).Take(outputs).ToArray()).ToArray();
        }

        /// <summary>
        /// Runs a model with any number of float inputs of any shape in ONNX Runtime and returns its first output
        /// </summary>
        internal static OnnxTensor RunSession(byte[] model, IReadOnlyDictionary<string, OnnxTensor> inputs, bool optimize = true)
        {
            using var sessionOptions = new SessionOptions();
            if (!optimize) sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            using var session = new InferenceSession(model, sessionOptions);
            string[] names = inputs.Keys.ToArray();
            var values = names.Select(x => OrtValue.CreateTensorValueFromMemory(inputs[x].Data, inputs[x].Shape.Select(d => (long)d).ToArray())).ToArray();
            try
            {
                using var runOptions = new RunOptions();
                using var results = session.Run(runOptions, names, values, session.OutputNames);
                int[] shape = results[0].GetTensorTypeAndShape().Shape.Select(d => (int)d).ToArray();
                return new OnnxTensor(results[0].GetTensorDataAsSpan<float>().ToArray(), shape);
            }
            finally
            {
                foreach (OrtValue value in values) value.Dispose();
            }
        }

        /// <summary>
        /// Operators the ANN.Net interpreter may not run yet; a model that needs one it lacks is only run in ONNX Runtime
        /// </summary>
        private static readonly string[] PendingOperators = { "LSTM", "GRU", "RNN" };

        /// <summary>
        /// Runs a model with several inputs in ONNX Runtime, with and without its graph optimizations, and in the ANN.Net
        /// interpreter when it has every operator of the model; all must agree. Returns what ONNX Runtime gives
        /// </summary>
        internal static OnnxTensor RunModel(byte[] model, IReadOnlyDictionary<string, OnnxTensor> inputs)
        {
            OnnxTensor result = RunSession(model, inputs);
            OnnxTensor plain = RunSession(model, inputs, optimize: false);
            Assert.Equal(result.Shape, plain.Shape);
            AssertClose(plain.Data, result.Data, "ONNX Runtime with optimizations");

            OnnxModel imported;
            try
            {
                imported = OnnxImporter.Load(model);
            }
            catch (NotSupportedException exception) when (PendingOperators.Any(x => !Onnx.OnnxOperators.IsSupported(x) && exception.Message.Contains(x, StringComparison.Ordinal)))
            {
                return result;
            }

            OnnxTensor interpreted = imported.Run(inputs).Values.First();
            Assert.Equal(result.Shape, interpreted.Shape);
            AssertClose(plain.Data, interpreted.Data, "the imported model");
            return result;
        }

        /// <summary>
        /// Equal up to float rounding, relative to the larger of 1 and the value
        /// </summary>
        internal static void AssertClose(float[] expected, float[] actual, string what, float tolerance = 1e-5f)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1f, Math.Abs(expected[i])),
                            $"Value {i}: expected {expected[i]}, {what} gave {actual[i]}");
            }
        }

        /// <summary>
        /// Equal up to float rounding, relative to the largest value of every sample
        /// </summary>
        internal static void AssertClose(float[][] expected, float[][] actual, string what, float tolerance = 1e-4f)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Equal(expected[i].Length, actual[i].Length);
                float scale = Math.Max(1f, expected[i].Max(Math.Abs));
                for (int j = 0; j < expected[i].Length; j++)
                {
                    Assert.True(Math.Abs(expected[i][j] - actual[i][j]) <= tolerance * scale,
                                $"Sample {i}, value {j}: ONNX Runtime gave {expected[i][j]}, {what} {actual[i][j]}");
                }
            }
        }

        private static void AssertSameAsNetwork(INetwork network, int inputs, OnnxExportOptions options = null)
        {
            float[][] samples = Samples(inputs);
            float[][] actual = Run(OnnxExporter.Export(network, options), samples, options?.InputName ?? "input");

            for (int i = 0; i < samples.Length; i++)
            {
                float[] expected = network.Propagate(samples[i].Select(x => (Quad)x).ToArray()).Select(x => (float)x).ToArray();
                Assert.Equal(expected.Length, actual[i].Length);
                for (int j = 0; j < expected.Length; j++)
                {
                    // relative, and scaled by Σ|outputs|: the network's soft-max divides by the sum of the outputs,
                    // which can be close to zero for random weights, and then magnifies float rounding by that factor
                    float condition = Math.Max(1f, expected.Sum(Math.Abs));
                    float tolerance = 1e-5f * Math.Max(1f, Math.Abs(expected[j])) * condition;
                    Assert.True(Math.Abs(expected[j] - actual[i][j]) <= tolerance, $"Expected {expected[j]} but ONNX gave {actual[i][j]}");
                }
            }
        }

        [Theory]
        [InlineData(KanBasisTypes.BSpline)]
        [InlineData(KanBasisTypes.Gaussian)]
        public void KolmogorovArnoldNetwork_GivesTheSameOutputs(KanBasisTypes basis)
        {
            INetwork network = NetworkFactory.BuildKan(new KanSettings { LayerSizes = new[] { 3, 4, 2 }, Basis = basis, SplineInitScale = 0.5f, Seed = 4 });

            AssertSameAsNetwork(network, 3);
        }

        private static INetwork Layered(bool normalize = false, bool softMax = false, ActivationTypes inputActivation = ActivationTypes.Identity)
        {
            return NetworkFactory.BuildFFN(new NetworkSettings
            {
                IdentityGenerator = new IncrementalGenerator(),
                LossType = LossFunctionTypes.Squared,
                ShouldNormalize = normalize,
                MinMaxValues = normalize
                    ? new List<Tuple<Quad, Quad>> { Tuple.Create<Quad, Quad>(-5, 5), Tuple.Create<Quad, Quad>(-4, 6), Tuple.Create<Quad, Quad>(0, 2) }
                    : null,
                OutputApplySoftMax = softMax,
                InputSettings = new InputLayerSettings { NeuronsCount = 3, ActivationType = inputActivation, HasBiasNeuron = true },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid }
            },
            new RecurrentLayerSettings
            {
                NeuronsCount = 5,
                LayersCount = 2,
                CellType = NeuronType.Normal,
                PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens,
                HasBiasNeuron = true
            });
        }

        [Fact]
        public void Layered_MatchesPropagate()
        {
            AssertSameAsNetwork(Layered(), 3);
        }

        [Fact]
        public void Layered_WithNormalizationSoftMaxAndActivatedInputs_MatchesPropagate()
        {
            AssertSameAsNetwork(Layered(normalize: true, softMax: true, inputActivation: ActivationTypes.Sigmoid), 3);
        }

        [Fact]
        public void Graph_WithEveryActivationAndSkipConnections_MatchesPropagate()
        {
            IGraphNetwork network = NetworkFactory.BuildGraph(new GraphNetworkSettings
            {
                Nodes =
                {
                    new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.INPUT), new GraphNode(2, NodeType.INPUT, ActivationTypes.ArcusTangens),
                    new GraphNode(3, NodeType.BIAS),
                    new GraphNode(10, NodeType.HIDDEN, ActivationTypes.RELU), new GraphNode(11, NodeType.HIDDEN, ActivationTypes.LeakyRELU),
                    new GraphNode(12, NodeType.HIDDEN, ActivationTypes.BinaryRELU), new GraphNode(13, NodeType.HIDDEN),
                    new GraphNode(14, NodeType.HIDDEN, ActivationTypes.Identity), // fed only by the bias
                    new GraphNode(20, NodeType.OUTPUT), new GraphNode(21, NodeType.OUTPUT, ActivationTypes.ArcusTangens),
                    new GraphNode(22, NodeType.OUTPUT) // not connected: stays 0
                },
                Connections =
                {
                    new GraphConnection(1, 0, 10, 1.5f), new GraphConnection(2, 1, 11, -2f), new GraphConnection(3, 2, 12, 0.7f),
                    new GraphConnection(4, 10, 13, 0.3f), new GraphConnection(5, 11, 13, -0.4f), new GraphConnection(6, 13, 20, 1.1f),
                    new GraphConnection(7, 0, 20, -0.6f), new GraphConnection(8, 12, 21, 2f), new GraphConnection(9, 3, 21, -1f),
                    new GraphConnection(10, 3, 14, 0.5f), new GraphConnection(11, 14, 20, 0.9f), new GraphConnection(12, 1, 21, 0.25f),
                    new GraphConnection(13, 3, 13, 0.2f)
                }
            });

            AssertSameAsNetwork(network, 3);
        }

        [Fact]
        public void Export_ToFileWithCustomNames()
        {
            INetwork network = Layered();
            var options = new OnnxExportOptions { InputName = "features", OutputName = "scores", GraphName = "classifier" };
            string file = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".onnx");

            try
            {
                OnnxExporter.Export(network, file, options);

                using var session = new InferenceSession(file);
                Assert.Equal(new[] { "features" }, session.InputNames);
                Assert.Equal(new[] { "scores" }, session.OutputNames);
                Assert.Equal(new[] { -1, 3 }, session.InputMetadata["features"].Dimensions);
                Assert.Equal(new[] { -1, 2 }, session.OutputMetadata["scores"].Dimensions);
            }
            finally
            {
                File.Delete(file);
            }

            AssertSameAsNetwork(network, 3, options);
        }

        [Fact]
        public void Export_RejectsNetworksItDoesNotKnow()
        {
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(new UnknownNetwork()));
        }

        private sealed class UnknownNetwork : INetwork
        {
            public Quad[] Values => Array.Empty<Quad>();
            public Quad[] Errors => Array.Empty<Quad>();
            public Quad[] InputGradients => Array.Empty<Quad>();
            public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;
            public Quad Backpropagate(params Quad[] targets) => 0;
            public Quad[] Propagate(params Quad[] values) => values;
            public void Save(string fullDirPath, string fileName) => throw new NotSupportedException();
        }
    }
}
