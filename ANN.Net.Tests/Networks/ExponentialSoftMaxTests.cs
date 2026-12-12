using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Abstractions.Spiking;
using ANN.Net.IdentityGenerators;
using ANN.Net.Tests.Transformers;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The exponential soft-max of matrix and neuron-graph networks, saved, compacted and exported to ONNX
    /// </summary>
    public class ExponentialSoftMaxTests
    {
        private static NetworkSettings Settings(SoftMaxType type = SoftMaxType.Exponential, LossFunctionTypes loss = LossFunctionTypes.CrossEntropy) => new NetworkSettings
        {
            Seed = 2,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = loss,
            OutputApplySoftMax = true,
            SoftMaxType = type,
            InputSettings = new InputLayerSettings { NeuronsCount = 4, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Normal }
        };

        private static RecurrentLayerSettings Hidden() => new RecurrentLayerSettings
        {
            NeuronsCount = 5, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Normal
        };

        private static IMatrixNetwork Matrix(SoftMaxType type = SoftMaxType.Exponential) => NetworkFactory.BuildMatrixFFN(Settings(type), Hidden());

        private static Quad[] Sample(int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, 4).Select(_ => (Quad)((random.NextDouble() * 4) - 2)).ToArray();
        }

        private static int[] Bits(Quad[] values) => values.Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        [Fact]
        public void Matrix_OutputsTheSoftMaxOfTheWeightedSums()
        {
            IMatrixNetwork exponential = Matrix();
            IMatrixNetwork divided = Matrix(SoftMaxType.DivideBySum);

            for (int s = 0; s < 5; s++)
            {
                Quad[] outputs = exponential.Propagate(Sample(s));
                Quad[] byTheSum = divided.Propagate(Sample(s));

                // the same weights: the weighted sums z come back from the division by their sum only up to a factor, so
                // compare the ratios exp(zᵢ - zⱼ) with the ratios of the divided outputs through the logits of a third
                double[] z = ((Matrix.MatrixNetwork)exponential).Layers[^1].Values.Select(x => (double)(float)x).ToArray();
                double total = z.Sum(Math.Exp);
                for (int i = 0; i < 3; i++) Assert.Equal(Math.Exp(z[i]) / total, (float)outputs[i], 6);
                Assert.Equal(1, outputs.Sum(x => (float)x), 5);
                Assert.All(outputs, x => Assert.True((float)x > 0));
                Assert.NotEqual(Bits(outputs), Bits(byTheSum));
            }
        }

        [Fact]
        public void Matrix_InputGradientsMatchFiniteDifferences()
        {
            IMatrixNetwork network = Matrix();
            Quad[] weights = { 0.3f, -1.2f, 0.7f };
            double Objective(Quad[] input) => network.Propagate(input).Select((y, i) => (float)y * (float)weights[i]).Sum();

            Quad[] sample = Sample(3);
            network.Propagate(sample);
            Quad[] analytic = network.BackpropagateGradient(weights);

            for (int i = 0; i < sample.Length; i++)
            {
                Quad[] plus = (Quad[])sample.Clone(), minus = (Quad[])sample.Clone();
                plus[i] += (Quad)GradientChecker.EPSILON;
                minus[i] -= (Quad)GradientChecker.EPSILON;
                double numeric = (Objective(plus) - Objective(minus)) / (2 * GradientChecker.EPSILON);
                GradientChecker.AssertClose(numeric, analytic[i], $"input {i}");
            }
        }

        [Fact]
        public void CrossEntropy_GivesTheLastLayerTheOutputMinusTheTarget()
        {
            // with plain gradient descent at rate 1, the output biases move by exactly y - t
            var network = (Matrix.MatrixNetwork)Matrix();
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 1;
            Quad[] bias = (Quad[])network.Layers[^1].Bias.Clone();
            Quad[] target = { 0, 1, 0 };

            Quad[] outputs = network.Propagate(Sample(4));
            network.Backpropagate(target);

            for (int i = 0; i < 3; i++) Assert.Equal((float)(outputs[i] - target[i]), (float)(bias[i] - network.Layers[^1].Bias[i]), 5);
        }

        [Fact]
        public void NeuronGraphNetwork_TrainsAsTheMatrixNetworkDoes()
        {
            INetwork graph = NetworkFactory.BuildFFN(Settings(), Hidden());
            IMatrixNetwork matrix = NetworkFactory.BuildMatrixFFN(Settings(), Hidden());
            IMatrixNetwork converted = NetworkFactory.ToMatrix(graph);

            for (int step = 0; step < 4; step++)
            {
                Quad[] sample = Sample(10 + step);
                Quad[] target = { step % 3 == 0 ? 1 : 0, step % 3 == 1 ? 1 : 0, step % 3 == 2 ? 1 : 0 };
                Quad[] fromGraph = graph.Propagate(sample);
                Quad[] fromMatrix = matrix.Propagate(sample);
                for (int i = 0; i < 3; i++) Assert.Equal((float)fromGraph[i], (float)fromMatrix[i], 5);
                Assert.Equal(1, fromGraph.Sum(x => (float)x), 5);

                graph.Backpropagate(target);
                matrix.Backpropagate(target);
            }

            Quad[] probe = Sample(99);
            Quad[] expected = graph.Propagate(probe);
            Quad[] actual = matrix.Propagate(probe);
            for (int i = 0; i < 3; i++) Assert.Equal((float)expected[i], (float)actual[i], 4);
            Assert.Equal(1, converted.Propagate(probe).Sum(x => (float)x), 5);
        }

        [Fact]
        public void SavesAndLoads()
        {
            foreach (INetwork network in new INetwork[] { Matrix(), NetworkFactory.BuildFFN(Settings(), Hidden()) })
            {
                using var stream = new MemoryStream();
                NetworkSerializer.Save(network, stream);
                stream.Position = 0;
                INetwork loaded = NetworkSerializer.Load(stream);

                Quad[] sample = Sample(7);
                Assert.Equal(Bits(network.Propagate(sample)), Bits(loaded.Propagate(sample)));
            }
        }

        [Fact]
        public void CompactNetworkComputesTheSame()
        {
            IMatrixNetwork network = Matrix();
            ICompactNetwork compact = NetworkCompactor.Compact(network);
            using var stream = new MemoryStream();
            CompactNetworkSerializer.Save(compact, stream);
            stream.Position = 0;
            ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);

            for (int s = 0; s < 4; s++)
            {
                Quad[] expected = network.Propagate(Sample(s));
                Quad[] actual = compact.Propagate(Sample(s));
                Quad[] reloaded = loaded.Propagate(Sample(s));
                for (int i = 0; i < 3; i++)
                {
                    Assert.Equal((float)expected[i], (float)actual[i], 5);
                    Assert.Equal((float)actual[i], (float)reloaded[i]);
                }
            }
        }

        [Fact]
        public void ExportsToOnnxAndConvertsBack()
        {
            IMatrixNetwork network = Matrix();
            float[][] samples = Enumerable.Range(0, 5).Select(s => Sample(s).Select(x => (float)x).ToArray()).ToArray();
            byte[] model = OnnxExporter.Export(network);

            float[][] onnx = OnnxExportTests.Run(model, samples);
            float[][] expected = samples.Select(x => network.Propagate(x.Select(v => (Quad)v).ToArray()).Select(v => (float)v).ToArray()).ToArray();
            OnnxExportTests.AssertClose(onnx, expected, "the network", 1e-5f);
            Assert.Contains("Softmax", OnnxImporter.Load(model).Operators);

            IMatrixNetwork converted = OnnxImporter.ToMatrixNetwork(OnnxImporter.Load(model), OptimizerTypes.Normal, LossFunctionTypes.CrossEntropy);
            float[][] back = samples.Select(x => converted.Propagate(x.Select(v => (Quad)v).ToArray()).Select(v => (float)v).ToArray()).ToArray();
            OnnxExportTests.AssertClose(expected, back, "the converted network", 1e-5f);
        }

        [Fact]
        public void SpikingConversionRejectsIt()
        {
            var options = new SpikingConversionOptions { CalibrationInputs = Enumerable.Range(0, 4).Select(s => Sample(s).Select(x => (float)x).ToArray()).ToArray() };
            Assert.Throws<NotSupportedException>(() => SpikingNetworkConverter.Convert(Matrix(), options));
            Assert.Throws<NotSupportedException>(() => SpikingNetworkConverter.ConvertToFirstSpike(Matrix(), options));
        }

        [Fact]
        public void RejectsAnUnknownType()
        {
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildMatrixFFN(Settings((SoftMaxType)5), Hidden()));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildFFN(Settings((SoftMaxType)5), Hidden()));
        }
    }
}
