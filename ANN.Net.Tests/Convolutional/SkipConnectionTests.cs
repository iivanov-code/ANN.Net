using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Onnx;
using ANN.Net.Tests.Networks;
using ANN.Net.Tests.Transformers;
using Xunit;
using G = ANN.Net.Onnx.OnnxGraph;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// Skip connections: saved layer outputs merged deeper by concatenation or addition. Gradients through the merges
    /// against finite differences on 1-D, 2-D and 3-D networks, the shape checks, saving with checkpoints, compaction and
    /// ONNX export and import
    /// </summary>
    public class SkipConnectionTests
    {
        private static Quad[] RandomValues(Random random, int count) => Enumerable.Range(0, count).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

        private static float[] Outputs(INetwork network, Quad[] input) => network.Propagate(input).Select(x => (float)x).ToArray();

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        private static void AssertClose(float[] expected, float[] actual, double tolerance, string what)
        {
            Assert.Equal(expected.Length, actual.Length);
            double worst = expected.Zip(actual, (a, b) => Math.Abs(a - b) / Math.Max(1, Math.Abs(a))).Max();
            Assert.True(worst <= tolerance, $"{what}: outputs differ by {worst}");
        }

        private static double Loss(Quad[] outputs, Quad[] upstream) => outputs.Zip(upstream, (o, u) => (double)(float)o * (float)u).Sum();

        /// <summary>
        /// The weights of every convolution and transposed convolution of the network
        /// </summary>
        private static IEnumerable<Parameters> Weights(ConvolutionalNetwork network) => network.Layers.Select(x => x switch
        {
            ConvolutionLayer convolution => convolution.Weights,
            TransposedConvolutionLayer transposed => transposed.Weights,
            DenseLayer dense => dense.Weights,
            _ => null
        }).Where(x => x != null);

        /// <summary>
        /// The input gradient and the gradient of every weight of the network against central differences of
        /// L = Σ outputs * upstream. With learning rate 0 a step changes nothing; with rate 1 for one tensor, a plain step
        /// changes every value by exactly its gradient
        /// </summary>
        /// <param name="perTensor">Values checked per weight tensor, spread evenly over it</param>
        internal static void AssertNetworkGradients(ConvolutionalNetwork network, int seed, int perTensor = int.MaxValue)
        {
            var random = new Random(seed);
            Quad[] input = RandomValues(random, network.InputSize);
            Quad[] upstream = RandomValues(random, network.OutputDimension);
            double Measure() => Loss(network.Propagate(input), upstream);

            network.Propagate(input);
            Quad[] analytic = network.BackpropagateGradient(upstream);
            for (int i = 0; i < input.Length; i++)
            {
                Quad original = input[i];
                input[i] = original + (Quad)GradientChecker.EPSILON;
                double plus = Measure();
                input[i] = original - (Quad)GradientChecker.EPSILON;
                double minus = Measure();
                input[i] = original;
                GradientChecker.AssertClose((plus - minus) / (2 * GradientChecker.EPSILON), (float)analytic[i], $"input gradient [{i}]");
            }

            foreach (Parameters parameters in Weights(network))
            {
                var numeric = new double[parameters.Values.Length];
                int step = Math.Max(1, numeric.Length / Math.Min(perTensor, numeric.Length));
                int[] checkedValues = Enumerable.Range(0, numeric.Length).Where(i => i % step == 0).ToArray();
                foreach (int i in checkedValues)
                {
                    Quad original = parameters.Values[i];
                    parameters.Values[i] = original + (Quad)GradientChecker.EPSILON;
                    double plus = Measure();
                    parameters.Values[i] = original - (Quad)GradientChecker.EPSILON;
                    double minus = Measure();
                    parameters.Values[i] = original;
                    numeric[i] = (plus - minus) / (2 * GradientChecker.EPSILON);
                }

                Quad[] before = (Quad[])parameters.Values.Clone();
                parameters.LearningRate = 1;
                network.Propagate(input);
                network.BackpropagateGradient(upstream);
                parameters.LearningRate = 0;
                foreach (int i in checkedValues)
                {
                    GradientChecker.AssertClose(numeric[i], (float)before[i] - (float)parameters.Values[i], $"weight gradient [{i}]");
                }

                before.CopyTo(parameters.Values, 0);
            }
        }

        /// <summary>
        /// A small encoder and decoder on images with every kind of merge: the input saved and pooled into the second
        /// level, one saved value read by two merges (a concatenation with its channels first and an addition), a center
        /// crop of an unpadded convolution and a merge with its own activation
        /// </summary>
        internal static ConvolutionalNetworkSettings Images(OptimizerTypes optimizer = OptimizerTypes.Normal, int seed = 1, PoolingType pooling = PoolingType.Average) => new ConvolutionalNetworkSettings
        {
            InputChannels = 2, InputHeight = 6, InputWidth = 6, OptimizerType = optimizer, Seed = seed, SaveInputAs = "input",
            Layers =
            {
                new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens, SaveAs = "level0" },
                new PoolingLayerSettings { Type = pooling, Size = 2 },
                new ConcatenateSkipSettings { From = "input", FirstChannel = 1, Channels = 1, Alignment = SkipAlignment.AveragePool },
                new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens, SaveAs = "level1" },
                new UpsamplingLayerSettings { Mode = UpsamplingMode.Bilinear },
                new ConcatenateSkipSettings { From = "level0", SkipFirst = true },
                new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                new AddSkipSettings { From = "level0", ActivationType = ActivationTypes.SoftSign, SaveAs = "sum" },
                new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, ActivationType = ActivationTypes.HyperbolicTangens },
                new ConcatenateSkipSettings { From = "sum", Alignment = SkipAlignment.CenterCrop },
                new ConcatenateSkipSettings { From = "level0", Channels = 2, FirstChannel = 1, Alignment = SkipAlignment.CenterCrop },
                new ConvolutionLayerSettings { Filters = 1, KernelSize = 1, ActivationType = ActivationTypes.Identity }
            }
        };

        /// <summary>
        /// A 1-D encoder and decoder over sequences, ending with a dense layer
        /// </summary>
        internal static ConvolutionalNetworkSettings Sequences(OptimizerTypes optimizer = OptimizerTypes.Normal, int seed = 2) => new ConvolutionalNetworkSettings
        {
            InputChannels = 2, InputHeight = 1, InputWidth = 8, OptimizerType = optimizer, Seed = seed, OutputDimension = 3,
            Layers =
            {
                new Convolution1DLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens, SaveAs = "a" },
                new Pooling1DLayerSettings { Type = PoolingType.Average, Size = 2 },
                new Convolution1DLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                new AddSkipSettings { From = "a", Alignment = SkipAlignment.AveragePool },
                new TransposedConvolutionLayerSettings { Filters = 2, KernelHeight = 1, KernelWidth = 2, Stride = 2, ActivationType = ActivationTypes.Identity },
                new ConcatenateSkipSettings { From = "a", ActivationType = ActivationTypes.HyperbolicTangens },
                new ConcatenateSkipSettings { From = "a", SkipFirst = true, Channels = 1 }
            }
        };

        /// <summary>
        /// A 3-D encoder and decoder over volumes
        /// </summary>
        internal static ConvolutionalNetworkSettings Volumes(OptimizerTypes optimizer = OptimizerTypes.Normal, int seed = 3) => new ConvolutionalNetworkSettings
        {
            InputChannels = 1, InputDepth = 4, InputHeight = 4, InputWidth = 2, OptimizerType = optimizer, Seed = seed, SaveInputAs = "volume",
            Layers =
            {
                new Convolution3DLayerSettings { Filters = 2, PaddingDepth = 1, PaddingHeight = 1, PaddingWidth = 1, ActivationType = ActivationTypes.HyperbolicTangens, SaveAs = "a" },
                new Pooling3DLayerSettings { Type = PoolingType.Average, SizeWidth = 1 },
                new Convolution3DLayerSettings { Filters = 2, KernelDepth = 1, KernelWidth = 1, PaddingHeight = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                new ConcatenateSkipSettings { From = "volume", Alignment = SkipAlignment.AveragePool },
                new TransposedConvolution3DLayerSettings { Filters = 2, KernelWidth = 1, StrideWidth = 1, ActivationType = ActivationTypes.Identity },
                new AddSkipSettings { From = "a" },
                new ConcatenateSkipSettings { From = "volume", SkipFirst = true },
                new Convolution3DLayerSettings { Filters = 1, KernelDepth = 1, KernelHeight = 1, KernelWidth = 1, ActivationType = ActivationTypes.Identity }
            }
        };

        public static TheoryData<int> Dimensions() => new TheoryData<int> { 1, 2, 3 };

        private static ConvolutionalNetworkSettings Build(int dimensions, OptimizerTypes optimizer = OptimizerTypes.Normal) => dimensions switch
        {
            1 => Sequences(optimizer),
            2 => Images(optimizer),
            _ => Volumes(optimizer)
        };

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void Gradients_ThroughEveryMerge_MatchFiniteDifferences(int dimensions)
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(Build(dimensions));
            AssertNetworkGradients(network, dimensions);
        }

        [Fact]
        public void Gradients_ThroughMaxPoolingAndBatchNormalization_MatchFiniteDifferences()
        {
            ConvolutionalNetworkSettings settings = Images(pooling: PoolingType.Max);
            settings.Layers.Insert(1, new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.SoftSign, SaveAs = "normalized" });
            settings.Layers.Insert(settings.Layers.Count - 1, new ConcatenateSkipSettings { From = "normalized", Alignment = SkipAlignment.CenterCrop });
            AssertNetworkGradients((ConvolutionalNetwork)NetworkFactory.BuildConvolutional(settings), 4);
        }

        [Fact]
        public void Merges_HaveTheShapesOfTheirSettings()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(Images());
            Assert.Equal(new[] { "input", "level0", "level1", "sum" }, network.Skips.Names);
            Assert.Equal(0, network.Skips.InputSlot);
            Assert.Equal(new Shape(4, 3, 3), network.Layers[2].OutputShape);   // 3 filters and the second input channel, pooled
            Assert.Equal(new Shape(7, 6, 6), network.Layers[5].OutputShape);   // 3 saved channels before 4 upsampled
            Assert.Equal(new Shape(3, 6, 6), network.Layers[7].OutputShape);
            Assert.Equal(new Shape(7, 4, 4), network.Layers[10].OutputShape);  // 2 + 3 cropped + 2 cropped
            Assert.Equal(16, network.OutputDimension);

            // the merges have no weights
            long weights = (3 * 2 * 9) + 3 + (4 * 4 * 9) + 4 + (3 * 7 * 9) + 3 + (2 * 3 * 9) + 2 + (1 * 7) + 1;
            Assert.Equal(weights, network.ParameterCount);
        }

        [Fact]
        public void Merges_ComputeTheirDefinitions()
        {
            // a 1x2x4 input saved; the merge after an identity 1x1 convolution and average pooling to 1x1x2
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 2, InputWidth = 4, SaveInputAs = "x", Seed = 1,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 1, KernelSize = 1, ActivationType = ActivationTypes.Identity, SaveAs = "y" },
                    new PoolingLayerSettings { Type = PoolingType.Average, Size = 2 },
                    new ConcatenateSkipSettings { From = "x", Alignment = SkipAlignment.AveragePool, SkipFirst = true },
                    new AddSkipSettings { From = "y", Alignment = SkipAlignment.CenterCrop, FirstChannel = 0, Channels = 0 }
                }
            };
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));   // three channels plus one

            settings.Layers.RemoveAt(3);
            settings.Layers.Add(new ConcatenateSkipSettings { From = "y", Alignment = SkipAlignment.CenterCrop });
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(settings);
            var convolution = (ConvolutionLayer)network.Layers[0];
            convolution.Weights.Values[0] = 1;
            convolution.Weights.Values[1] = 2;
            convolution.Biases.Values[0] = 0;

            Quad[] input = Enumerable.Range(0, 16).Select(i => (Quad)i).ToArray();
            float[] output = Outputs(network, input);

            // y = x0 + 2 x1; pooled y over 2x2 blocks; the pooled x channels first; then the middle 1x2 of y (rows 0, columns 1 and 2)
            float[] x0 = Enumerable.Range(0, 8).Select(i => (float)i).ToArray(), x1 = x0.Select(v => v + 8).ToArray();
            float[] y = x0.Zip(x1, (a, b) => a + (2 * b)).ToArray();
            float Block(float[] values, int column) => (values[column] + values[column + 1] + values[4 + column] + values[5 + column]) / 4;
            float[] expected = { Block(x0, 0), Block(x0, 2), Block(x1, 0), Block(x1, 2), Block(y, 0), Block(y, 2), y[1], y[2] };
            Assert.Equal(expected, output);
        }

        [Theory]
        [InlineData(0, "differ")]
        [InlineData(1, "at least as large")]
        [InlineData(2, "whole multiples")]
        [InlineData(3, "No layer before")]
        [InlineData(4, "unique")]
        [InlineData(5, "as many channels")]
        [InlineData(6, "channels 2 to")]
        [InlineData(7, "needs the name")]
        public void InvalidMerges_AreRejectedWithClearMessages(int index, string message)
        {
            // a is 2x4x4, b 2x2x2, and the merge follows values of 2x4x4
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 6, InputWidth = 6,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, SaveAs = "a" },
                    new PoolingLayerSettings { Size = 2, SaveAs = "b" },
                    new UpsamplingLayerSettings()
                }
            };

            settings.Layers.Add(index switch
            {
                0 => new ConcatenateSkipSettings { From = "b" },
                1 => new ConcatenateSkipSettings { From = "b", Alignment = SkipAlignment.CenterCrop },
                2 => new ConcatenateSkipSettings { From = "b", Alignment = SkipAlignment.AveragePool },
                3 => new ConcatenateSkipSettings { From = "later" },
                4 => new DropoutLayerSettings(0.1f) { SaveAs = "a" },
                5 => new AddSkipSettings { From = "a", Channels = 1 },
                6 => new ConcatenateSkipSettings { From = "a", FirstChannel = 2 },
                _ => new AddSkipSettings()
            });
            if (index == 3) settings.Layers.Add(new ConvolutionLayerSettings { Filters = 1, KernelSize = 1, SaveAs = "later" });

            ArgumentException exception = Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            Assert.Contains(message, exception.Message, StringComparison.Ordinal);
        }

        private static Quad[][] Samples(int count, int seed, int size) => Enumerable.Range(0, count).Select(i => RandomValues(new Random(seed + i), size)).ToArray();

        private static IConvolutionalNetwork RoundTrip(IConvolutionalNetwork network, SaveOptions options = null)
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream, options);
            stream.Position = 0;
            return NetworkSerializer.Load<IConvolutionalNetwork>(stream);
        }

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void TrainBatch_MatchesSingleSteps_AndDoesNotDependOnTheThreads(int dimensions)
        {
            IConvolutionalNetwork batched = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            IConvolutionalNetwork single = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            IConvolutionalNetwork threaded = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            Rate(batched.Optimizers.Concat(single.Optimizers).Concat(threaded.Optimizers), 0.01f);
            Quad[][] inputs = Samples(6, 5, batched.InputSize), targets = Samples(6, 50, batched.OutputDimension);

            for (int step = 0; step < 3; step++)
            {
                batched.TrainBatch(new[] { inputs[step] }, new[] { targets[step] });
                single.Propagate(inputs[step]);
                single.Backpropagate(targets[step]);
            }

            Assert.Equal(Outputs(single, inputs[0]), Outputs(batched, inputs[0]));

            for (int step = 0; step < 3; step++)
            {
                batched.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = 1, ChunkSize = 2 });
                threaded.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = 4, ChunkSize = 2 });
            }

            Assert.NotEqual(Outputs(single, inputs[0]), Outputs(batched, inputs[0]));
            IConvolutionalNetwork reference = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            Rate(reference.Optimizers, 0.01f);
            for (int step = 0; step < 3; step++) reference.TrainBatch(new[] { inputs[step] }, new[] { targets[step] });
            for (int step = 0; step < 3; step++) reference.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = 4, ChunkSize = 2 });
            Assert.Equal(Outputs(reference, inputs[1]), Outputs(batched, inputs[1]));
        }

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void Checkpoint_SavesTheSkipConnectionsAndResumesTrainingExactly(int dimensions)
        {
            IConvolutionalNetwork original = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            Rate(original.Optimizers, 0.01f);
            Quad[][] inputs = Samples(4, 6, original.InputSize), targets = Samples(4, 60, original.OutputDimension);
            for (int step = 0; step < 2; step++) original.TrainBatch(inputs, targets);

            IConvolutionalNetwork resumed = RoundTrip(original, new SaveOptions { OptimizerState = true });
            var loaded = (ConvolutionalNetwork)resumed;
            Assert.Equal(((ConvolutionalNetwork)original).Skips.Names, loaded.Skips.Names);
            Assert.Equal(((ConvolutionalNetwork)original).Skips.LayerSlots, loaded.Skips.LayerSlots);
            Assert.Equal(original.ParameterCount, resumed.ParameterCount);
            foreach (Quad[] input in inputs) Assert.Equal(Outputs(original, input), Outputs(resumed, input));

            for (int step = 0; step < 2; step++)
            {
                original.TrainBatch(inputs, targets);
                resumed.TrainBatch(inputs, targets);
            }

            foreach (Quad[] input in inputs) Assert.Equal(Outputs(original, input), Outputs(resumed, input));
        }

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void Compaction_ComputesWhatTheNetworkComputes(int dimensions)
        {
            ConvolutionalNetworkSettings settings = Build(dimensions, OptimizerTypes.Adam);
            if (dimensions == 2)
            {
                // a saved convolution before a batch normalization is not folded into it
                settings.Layers[0].SaveAs = null;
                settings.Layers[0] = new ConvolutionLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity, SaveAs = "raw" };
                settings.Layers.Insert(1, new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.HyperbolicTangens, SaveAs = "level0" });
                settings.Layers.Insert(settings.Layers.Count - 1, new ConcatenateSkipSettings { From = "raw", Alignment = SkipAlignment.CenterCrop });
            }

            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = Samples(4, 8, network.InputSize);
            network.TrainBatch(inputs, Samples(4, 80, network.OutputDimension));
            network.Training = false;

            foreach (WeightPrecision precision in new[] { WeightPrecision.Single, WeightPrecision.Half })
            {
                ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
                using var stream = new MemoryStream();
                CompactNetworkSerializer.Save(compact, stream);
                stream.Position = 0;
                ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);
                Assert.Equal(compact.ParameterCount, loaded.ParameterCount);
                Assert.Equal(network.ParameterCount, compact.ParameterCount);   // the batch normalization after the saved convolution stays

                double tolerance = precision == WeightPrecision.Single ? 1e-5 : 1e-2;
                float[][] batch = loaded.PropagateBatch(inputs.Select(x => x.Select(v => (float)v).ToArray()).ToList());
                for (int i = 0; i < inputs.Length; i++)
                {
                    float[] expected = Outputs(network, inputs[i]);
                    AssertClose(expected, compact.Propagate(inputs[i]).Select(x => (float)x).ToArray(), tolerance, $"{precision} compact network");
                    AssertClose(expected, loaded.Propagate(inputs[i]).Select(x => (float)x).ToArray(), tolerance, $"{precision} loaded compact network");
                    AssertClose(expected, batch[i], tolerance, $"{precision} compact batch");
                }
            }
        }

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void OnnxExport_MatchesOnnxRuntime_AndImportsAsTheSameNetwork(int dimensions)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Build(dimensions, OptimizerTypes.Adam));
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = Samples(3, 10, network.InputSize);
            network.TrainBatch(inputs, Samples(3, 100, network.OutputDimension));
            network.Training = false;

            // ONNX Runtime and the in-house interpreter (which OnnxExportTests.Run also checks) compute the network
            byte[] model = OnnxExporter.Export(network);
            float[][] samples = inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray();
            float[][] runtime = OnnxExportTests.Run(model, samples);
            for (int i = 0; i < inputs.Length; i++) AssertClose(Outputs(network, inputs[i]), runtime[i], 1e-5, "ONNX Runtime");
        }

        /// <summary>
        /// Merges of whole saved values of the same positions, which ONNX import converts back: both orders of
        /// concatenation, addition, the input and a value read twice
        /// </summary>
        private static ConvolutionalNetworkSettings Importable(int dimensions)
        {
            ConvolutionalNetworkSettings settings = Build(dimensions, OptimizerTypes.Adam);
            settings.OutputDimension = 0;
            var layers = settings.Layers.Where(x => x is not SkipMergeSettings { Alignment: not SkipAlignment.Exact } and not SkipMergeSettings { FirstChannel: > 0 }
                                                    and not SkipMergeSettings { Channels: > 0 } and not ConvolutionLayerSettings { KernelHeight: 3, Padding: 0 }).ToList();
            if (dimensions == 1)
            {
                layers.Add(new Convolution1DLayerSettings { Filters = 3, KernelSize = 1, ActivationType = ActivationTypes.Identity });
                layers.Add(new AddSkipSettings { From = "a", ActivationType = ActivationTypes.RELU });
            }

            // values no merge reads any more are not saved: an imported network only saves what it merges
            var read = layers.OfType<SkipMergeSettings>().Select(x => x.From).ToHashSet();
            foreach (ConvolutionalLayerSettings layer in layers.Where(x => x.SaveAs != null && !read.Contains(x.SaveAs))) layer.SaveAs = null;
            if (!read.Contains(settings.SaveInputAs ?? string.Empty)) settings.SaveInputAs = null;
            settings.Layers = layers;
            return settings;
        }

        [Theory]
        [MemberData(nameof(Dimensions))]
        public void OnnxImport_OfAnExportedNetwork_RebuildsItsSkipConnections(int dimensions)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Importable(dimensions));
            var trainable = (ConvolutionalNetwork)network;
            Assert.Contains(trainable.Layers, x => x is SkipMergeLayer { Concatenate: true });
            Assert.Contains(trainable.Layers, x => x is SkipMergeLayer { Concatenate: false });
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = Samples(3, 11, network.InputSize);
            network.TrainBatch(inputs, Samples(3, 110, network.OutputDimension));
            network.Training = false;

            var imported = (ConvolutionalNetwork)OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(OnnxExporter.Export(network)));
            Assert.Equal(trainable.Layers.Select(x => x.GetType()), imported.Layers.Select(x => x.GetType()));
            Assert.Equal(trainable.Skips.LayerSlots.Select(x => x >= 0), imported.Skips.LayerSlots.Select(x => x >= 0));
            Assert.Equal(trainable.Skips.InputSlot >= 0, imported.Skips.InputSlot >= 0);
            foreach (Quad[] input in inputs) AssertClose(Outputs(network, input), Outputs(imported, input), 1e-5, "the imported network");
        }

        private static float[] Values(int seed, int count, float scale) => OnnxRuntimeRunner.Values(seed, count, scale);

        private static string Conv(G graph, string x, int channels, int filters, int[] kernel, int seed, bool bias)
        {
            long[] shape = new long[] { filters, channels }.Concat(kernel.Select(k => (long)k)).ToArray();
            int count = (int)shape.Aggregate(1L, (a, b) => a * b);
            var inputs = new List<string> { x, graph.FloatTensor("w", Values(seed, count, 0.6f), shape) };
            if (bias) inputs.Add(graph.FloatTensor("b", Values(seed + 1, filters, 0.3f), filters));
            long[] pads = kernel.Select(k => (long)(k / 2)).ToArray();
            return graph.Node("Conv", inputs.ToArray(), G.Attributes(G.IntsAttribute("kernel_shape", kernel.Select(k => (long)k).ToArray()), G.IntsAttribute("pads", pads.Concat(pads).ToArray())));
        }

        private static string Unit(G graph, string x, int channels, int filters, int seed, int axes)
        {
            x = Conv(graph, x, channels, filters, Enumerable.Repeat(3, axes).ToArray(), seed, bias: false);
            x = graph.Node("BatchNormalization", new[]
            {
                x,
                graph.FloatTensor("scale", Values(seed + 2, filters, 0.5f).Select(v => v + 1).ToArray(), filters),
                graph.FloatTensor("bias", Values(seed + 3, filters, 0.5f), filters),
                graph.FloatTensor("mean", Values(seed + 4, filters, 0.5f), filters),
                graph.FloatTensor("var", Values(seed + 5, filters, 0.2f).Select(v => v + 0.6f).ToArray(), filters)
            }, G.FloatAttribute("epsilon", 1e-5f));
            return graph.Node("Relu", new[] { x });
        }

        private static string Pool(G graph, string x, int axes) => graph.Node("MaxPool", new[] { x }, G.Attributes(G.IntsAttribute("kernel_shape", Enumerable.Repeat(2L, axes).ToArray()),
                                                                                                                 G.IntsAttribute("strides", Enumerable.Repeat(2L, axes).ToArray())));

        private static string Up(G graph, string x, int channels, int filters, int seed, int axes) =>
            graph.Node("ConvTranspose", new[]
            {
                x,
                graph.FloatTensor("wt", Values(seed, channels * filters * (1 << axes), 0.5f), new long[] { channels, filters }.Concat(Enumerable.Repeat(2L, axes)).ToArray()),
                graph.FloatTensor("bt", Values(seed + 1, filters, 0.2f), filters)
            }, G.Attributes(G.IntsAttribute("kernel_shape", Enumerable.Repeat(2L, axes).ToArray()), G.IntsAttribute("strides", Enumerable.Repeat(2L, axes).ToArray())));

        /// <summary>
        /// A U-Net as PyTorch exports it: conv → batch norm → ReLU units, MaxPool, ConvTranspose and torch.cat([skip, x], 1)
        /// on a [batch, channels, ...] input; the 1-D one adds one level (LinkNet) and concatenates the input
        /// </summary>
        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void OnnxImport_OfAPyTorchUNet_ComputesWhatOnnxRuntimeComputes(int axes)
        {
            var g = new G();
            int[] size = Enumerable.Repeat(4, axes).ToArray();
            string e1 = Unit(g, "input", 2, 3, 10, axes);
            string e2 = Unit(g, Pool(g, e1, axes), 3, 4, 20, axes);
            string bottom = g.Node("Relu", new[] { Conv(g, Pool(g, e2, axes), 4, 4, Enumerable.Repeat(3, axes).ToArray(), 30, bias: true) });
            string d2 = Unit(g, g.Node("Concat", new[] { e2, Up(g, bottom, 4, 4, 40, axes) }, G.IntAttribute("axis", 1)), 8, 4, 50, axes);
            string up = Up(g, d2, 4, 3, 60, axes);
            string d1 = axes == 1
                ? g.Node("Concat", new[] { "input", g.Node("Relu", new[] { g.Node("Add", new[] { up, e1 }) }) }, G.IntAttribute("axis", 1))
                : Unit(g, g.Node("Concat", new[] { e1, up }, G.IntAttribute("axis", 1)), 6, 3, 70, axes);
            string output = Conv(g, d1, axes == 1 ? 5 : 3, 2, Enumerable.Repeat(1, axes).ToArray(), 80, bias: true);
            long[] sampleShape = new long[] { 2 }.Concat(size.Select(x => (long)x * (axes == 1 ? 2 : 1))).ToArray();
            byte[] model = g.ToModel(new[] { ("input", 1, new long[] { -1 }.Concat(sampleShape).ToArray()) }, new[] { (output, 1) }, 13);

            var network = (ConvolutionalNetwork)OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            Assert.Equal(axes == 1 ? 3 : 2, network.Layers.OfType<SkipMergeLayer>().Count());
            Assert.Equal(axes == 1, network.Skips.InputSlot >= 0);

            float[][] samples = OnnxRuntimeRunner.Samples(5, 3, network.InputSize);
            float[][] expected = OnnxRuntimeRunner.RunBatch(model, samples, sampleShape);
            for (int i = 0; i < samples.Length; i++) AssertClose(expected[i], Outputs(network, samples[i].Select(x => (Quad)x).ToArray()), 1e-5, "the imported U-Net");

            // and it trains further
            network.Training = true;
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = samples.Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();
            Quad[][] targets = Samples(3, 90, network.OutputDimension);
            Quad first = network.TrainBatch(inputs, targets), last = first;
            for (int step = 0; step < 20; step++) last = network.TrainBatch(inputs, targets);
            Assert.True(last < first, $"the loss went from {first} to {last}");
        }
    }
}
