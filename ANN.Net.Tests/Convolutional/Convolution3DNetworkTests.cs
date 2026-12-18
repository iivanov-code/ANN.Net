using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Optimizers;
using ANN.Net.Tests.Networks;
using Xunit;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// Convolutional networks of volumes (InputDepth above 1) with 3-D layers: shapes, rejected settings, batch training,
    /// saving and checkpoints, quantization-aware training, compaction, ONNX export and a task only motion reveals
    /// </summary>
    public class Convolution3DNetworkTests
    {
        private const int Channels = 2, Depth = 4, Height = 6, Width = 5, Size = Channels * Depth * Height * Width;

        /// <summary>
        /// Every 3-D layer and the layers that work on volumes alike, between a volume input and a soft-max output
        /// </summary>
        internal static ConvolutionalNetworkSettings Volume(OptimizerTypes optimizer = OptimizerTypes.Normal, bool dropout = true, int seed = 1)
        {
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = Channels, InputDepth = Depth, InputHeight = Height, InputWidth = Width, OutputDimension = 3, OutputApplySoftMax = true,
                OptimizerType = optimizer, Seed = seed,
                Layers =
                {
                    new Convolution3DLayerSettings { Filters = 4, KernelDepth = 3, KernelHeight = 1, KernelWidth = 1, PaddingDepth = 1, ActivationType = ActivationTypes.Identity, UseBias = false },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                    new Convolution3DLayerSettings { Filters = 4, KernelDepth = 1, KernelHeight = 3, KernelWidth = 3, PaddingHeight = 1, PaddingWidth = 1, StrideHeight = 2, Groups = 2,
                                                     ActivationType = ActivationTypes.HyperbolicTangens },
                    new Pooling3DLayerSettings { Type = PoolingType.Max, SizeDepth = 2, SizeHeight = 1, SizeWidth = 2, PaddingWidth = 1 },
                    new TransposedConvolution3DLayerSettings { Filters = 3, KernelDepth = 2, KernelHeight = 3, KernelWidth = 2, StrideDepth = 2, StrideHeight = 1, StrideWidth = 2,
                                                               PaddingHeight = 1, OutputPaddingDepth = 1, OutputPaddingWidth = 1, ActivationType = ActivationTypes.SoftSign },
                    new Upsampling3DLayerSettings { ScaleDepth = 1, ScaleHeight = 2, ScaleWidth = 1, Mode = UpsamplingMode.Trilinear },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.HyperbolicTangens },
                    new Pooling3DLayerSettings { Type = PoolingType.Average, Size = 2, Stride = 1, PaddingDepth = 1 },
                    new Convolution3DLayerSettings { Filters = 3, KernelSize = 3, Padding = 1, Dilation = 2, PaddingDepth = 2, StrideWidth = 2, Groups = 3,
                                                     ActivationType = ActivationTypes.RELU },
                    new Upsampling3DLayerSettings { ScaleDepth = 2, ScaleHeight = 1, ScaleWidth = 1 },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 6, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            };

            if (dropout) settings.Layers.Insert(4, new DropoutLayerSettings(0.1f));
            return settings;
        }

        private static Quad[][] Samples(int count, int seed, int size = Size)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static Quad[][] Targets(int count) => Enumerable.Range(0, count).Select(i => Enumerable.Range(0, 3).Select(j => (Quad)(j == i % 3 ? 1 : 0)).ToArray()).ToArray();

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        private static float[] Outputs(INetwork network, Quad[] input) => network.Propagate(input).Select(x => (float)x).ToArray();

        private static void AssertClose(float[] expected, float[] actual, double tolerance, string what)
        {
            Assert.Equal(expected.Length, actual.Length);
            double worst = expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max();
            Assert.True(worst <= tolerance, $"{what}: outputs differ by {worst}");
        }

        [Fact]
        public void Layers_HaveTheShapesOfTheirSettings()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(Volume());

            Assert.Equal(1, NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputHeight = 2, InputWidth = 2, OutputDimension = 1 }).InputDepth);
            Assert.Equal(Depth, network.InputDepth);
            Assert.Equal(Size, network.InputSize);
            Assert.Equal(new[]
            {
                new Shape(4, 4, 6, 5),   // 3 x 1 x 1 kernel with a frame of padding
                new Shape(4, 4, 6, 5),
                new Shape(4, 4, 3, 5),   // 1 x 3 x 3, stride 2 along the rows
                new Shape(4, 2, 3, 3),   // windows 2 x 1 x 2, a column of padding
                new Shape(4, 2, 3, 3),
                new Shape(3, 5, 3, 7),   // (2 - 1) · 2 + 2 + 1 frames, (3 - 1) - 2 + 3 rows, (3 - 1) · 2 + 2 + 1 columns
                new Shape(3, 5, 6, 7),
                new Shape(3, 5, 6, 7),
                new Shape(3, 6, 5, 6),
                new Shape(3, 6, 3, 2),   // dilation 2 covers 5 along every axis; padding 2, 1, 1; stride 2 along the columns
                new Shape(3, 12, 3, 2),
                new Shape(3, 1, 1),
                new Shape(6, 1, 1),
                new Shape(3, 1, 1)
            }, network.Layers.Select(x => x.OutputShape));
            Assert.Equal((4 * 2 * 3) + (4 + 4) + (4 * 2 * 9) + 4 + (4 * 3 * 12) + 3 + (3 + 3) + (3 * 27) + 3 + (3 * 6) + 6 + (6 * 3) + 3, network.ParameterCount);
        }

        public static TheoryData<int> Rejections() => new TheoryData<int>(Enumerable.Range(0, 24));

        [Fact]
        public void ReadmeVideoClassifier_HasTheShapesItsCommentsGive()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 3, InputDepth = 8, InputHeight = 32, InputWidth = 32,
                Layers =
                {
                    new Convolution3DLayerSettings { Filters = 16, KernelSize = 3, Padding = 1 },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                    new Pooling3DLayerSettings { Type = PoolingType.Max, SizeDepth = 1, SizeHeight = 2, SizeWidth = 2 },
                    new Convolution3DLayerSettings { Filters = 32, KernelSize = 3, Padding = 1, StrideDepth = 2 },
                    new Pooling3DLayerSettings { Size = 2 },
                    new GlobalAveragePoolingLayerSettings(),
                },
                OutputDimension = 5,
                OutputApplySoftMax = true,
                OptimizerType = OptimizerTypes.Adam,
                Seed = 3,
            });

            Assert.Equal(new[] { new Shape(16, 8, 32, 32), new Shape(16, 8, 32, 32), new Shape(16, 8, 16, 16), new Shape(32, 4, 16, 16), new Shape(32, 2, 8, 8), new Shape(32, 1, 1) },
                         network.Layers.Take(6).Select(x => x.OutputShape));
            Assert.Equal(3 * 8 * 32 * 32, network.InputSize);
            Assert.Equal(5, network.Propagate(new Quad[network.InputSize]).Length);
        }

        [Theory]
        [MemberData(nameof(Rejections))]
        public void InvalidSettings_AreRejectedWhenTheNetworkIsBuilt(int index)
        {
            var settings = new ConvolutionalNetworkSettings { InputChannels = 2, InputDepth = 4, InputHeight = 5, InputWidth = 5, OutputDimension = 2 };
            ConvolutionalLayerSettings layer = index switch
            {
                // 2-D layers do not take volumes
                0 => new ConvolutionLayerSettings(),
                1 => new PoolingLayerSettings(),
                2 => new TransposedConvolutionLayerSettings(),
                3 => new UpsamplingLayerSettings(),
                4 => new ResidualBlockSettings { Filters = 2 },
                5 => new Convolution1DLayerSettings(),
                6 => new Pooling1DLayerSettings(),
                // invalid 3-D layers
                7 => new Convolution3DLayerSettings { KernelDepth = 3, PaddingDepth = 3 },
                8 => new Convolution3DLayerSettings { Filters = 3, Groups = 3 },
                9 => new Convolution3DLayerSettings { StrideDepth = 0 },
                10 => new Convolution3DLayerSettings { DilationHeight = 0 },
                11 => new Convolution3DLayerSettings { KernelDepth = 5 },
                12 => new Convolution3DLayerSettings { KernelWidth = 0 },
                13 => new Pooling3DLayerSettings { SizeWidth = 2, PaddingWidth = 2 },
                14 => new Pooling3DLayerSettings { SizeDepth = 5 },
                15 => new TransposedConvolution3DLayerSettings { StrideDepth = 2, OutputPaddingDepth = 2 },
                16 => new TransposedConvolution3DLayerSettings { KernelHeight = 2, PaddingHeight = 2 },
                17 => new Upsampling3DLayerSettings { Mode = UpsamplingMode.Bilinear },
                18 => new Upsampling3DLayerSettings { ScaleDepth = 0 },
                19 => new ReshapeLayerSettings(2, 0, 10, 10),
                20 => new Convolution3DLayerSettings { Filters = 0 },
                21 => new Pooling3DLayerSettings { StrideHeight = -1 },
                22 => new TransposedConvolution3DLayerSettings { PaddingDepth = -1 },
                _ => new Convolution3DLayerSettings { PaddingWidth = -1 }
            };
            settings.Layers.Add(layer);

            ArgumentException exception = Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            if (index <= 6) Assert.Contains("2x4x5x5", exception.Message, StringComparison.Ordinal);
        }

        [Fact]
        public void TwoDimensionalLayers_OnVolumes_AskForTheThreeDimensionalOnes()
        {
            var settings = new ConvolutionalNetworkSettings { InputChannels = 1, InputDepth = 3, InputHeight = 4, InputWidth = 4, OutputDimension = 2 };
            settings.Layers.Add(new ConvolutionLayerSettings());
            ArgumentException exception = Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            Assert.Contains("use 3-D layers for volumes", exception.Message, StringComparison.Ordinal);

            settings.Layers[0] = new ResidualBlockSettings { Filters = 2 };
            exception = Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            Assert.Contains("use ResidualBlock3DSettings for volumes", exception.Message, StringComparison.Ordinal);

            var upsampling = new ConvolutionalNetworkSettings { InputHeight = 4, InputWidth = 4, Layers = { new UpsamplingLayerSettings { Mode = UpsamplingMode.Trilinear } } };
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(upsampling));

            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputDepth = 0, InputHeight = 4, InputWidth = 4, OutputDimension = 1 }));
        }

        [Theory]
        [InlineData(0)]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void ThreeDimensionalLayers_AfterADenseLayer_NeedAReshape(int index)
        {
            ConvolutionalLayerSettings layer = index switch
            {
                0 => new Convolution3DLayerSettings { KernelSize = 1 },
                1 => new Pooling3DLayerSettings { Size = 1 },
                2 => new TransposedConvolution3DLayerSettings(),
                _ => new Upsampling3DLayerSettings()
            };
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputDepth = 2, InputHeight = 2, InputWidth = 2, OutputDimension = 1,
                Layers = { new DenseLayerSettings { NeuronsCount = 8 }, layer }
            };
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));

            // a reshape to a volume makes them work again
            settings.Layers.Insert(1, new ReshapeLayerSettings(1, 2, 2, 2));
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(settings);
            Assert.Equal(new Shape(1, 2, 2, 2), network.Layers[1].OutputShape);
        }

        [Fact]
        public void ImageNetwork_WithKernelsOneFrameDeep_IsTheTwoDimensionalNetwork()
        {
            ConvolutionalNetworkSettings Build(bool volume) => new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 7, InputWidth = 6, OutputDimension = 3, OutputApplySoftMax = true, Seed = 5, OptimizerType = OptimizerTypes.Adam,
                Layers =
                {
                    volume
                        ? new Convolution3DLayerSettings { Filters = 4, KernelDepth = 1, KernelHeight = 3, KernelWidth = 3, PaddingHeight = 1, PaddingWidth = 1, StrideHeight = 2, StrideWidth = 2 }
                        : new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, Stride = 2 },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                    volume ? new Pooling3DLayerSettings { Type = PoolingType.Average, SizeDepth = 1, SizeHeight = 2, SizeWidth = 2, StrideDepth = 1, StrideHeight = 1, StrideWidth = 1 }
                           : new PoolingLayerSettings { Type = PoolingType.Average, Size = 2, Stride = 1 },
                    volume ? new TransposedConvolution3DLayerSettings { Filters = 2, KernelDepth = 1, KernelHeight = 3, KernelWidth = 3, StrideDepth = 1, StrideHeight = 2, StrideWidth = 2,
                                                                        PaddingHeight = 1, PaddingWidth = 1, OutputPaddingHeight = 1, OutputPaddingWidth = 1 }
                           : new TransposedConvolutionLayerSettings { Filters = 2, KernelSize = 3, Stride = 2, Padding = 1, OutputPadding = 1 },
                    volume ? new Upsampling3DLayerSettings { ScaleDepth = 1, ScaleHeight = 2, ScaleWidth = 1 } : new UpsamplingLayerSettings { ScaleHeight = 2, ScaleWidth = 1 },
                    new DenseLayerSettings { NeuronsCount = 5 }
                }
            };

            IConvolutionalNetwork plane = NetworkFactory.BuildConvolutional(Build(false)), volume = NetworkFactory.BuildConvolutional(Build(true));
            Rate(plane.Optimizers.Concat(volume.Optimizers), 0.01f);
            Quad[][] inputs = Samples(4, 3, 2 * 7 * 6);
            Quad[][] targets = Targets(4);

            for (int step = 0; step < 3; step++)
            {
                plane.TrainBatch(inputs, targets);
                volume.TrainBatch(inputs, targets);
            }

            foreach (Quad[] input in inputs) Assert.Equal(Outputs(plane, input), Outputs(volume, input));
        }

        [Fact]
        public void TrainBatch_OfOneSample_TrainsAsPropagateAndBackpropagate()
        {
            IConvolutionalNetwork batched = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam, dropout: false));
            IConvolutionalNetwork single = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam, dropout: false));
            Rate(batched.Optimizers.Concat(single.Optimizers), 0.01f);
            Quad[] input = Samples(1, 4)[0], target = Targets(1)[0];

            for (int i = 0; i < 3; i++)
            {
                batched.TrainBatch(new[] { input }, new[] { target });
                single.Propagate(input);
                single.Backpropagate(target);
            }

            Assert.Equal(Outputs(single, input), Outputs(batched, input));
        }

        [Fact]
        public void TrainBatch_DoesNotDependOnTheNumberOfThreads()
        {
            Quad[][] inputs = Samples(10, 5), targets = Targets(10);

            float[] Trained(int threads)
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam));
                Rate(network.Optimizers, 0.01f);
                for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = threads, ChunkSize = 2 });
                network.Training = false;
                return Outputs(network, inputs[0]);
            }

            float[] one = Trained(1);
            Assert.Equal(one, Trained(4));
            Assert.NotEqual(Outputs(NetworkFactory.BuildConvolutional(Volume()), inputs[0]), one);
        }

        private static IConvolutionalNetwork RoundTrip(IConvolutionalNetwork network, SaveOptions options = null)
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream, options);
            stream.Position = 0;
            return NetworkSerializer.Load<IConvolutionalNetwork>(stream);
        }

        [Fact]
        public void Checkpoint_ResumesTrainingExactly()
        {
            IConvolutionalNetwork original = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam, dropout: false));
            Rate(original.Optimizers, 0.01f);
            Quad[][] inputs = Samples(6, 6), targets = Targets(6);
            for (int step = 0; step < 3; step++) original.TrainBatch(inputs, targets);

            IConvolutionalNetwork resumed = RoundTrip(original, new SaveOptions { OptimizerState = true });
            IConvolutionalNetwork restarted = RoundTrip(original);
            Assert.Equal(Depth, resumed.InputDepth);
            original.Training = resumed.Training = restarted.Training = false;
            foreach (Quad[] input in inputs) Assert.Equal(Outputs(original, input), Outputs(resumed, input));
            Assert.Equal(Outputs(original, inputs[0]), Outputs(restarted, inputs[0]));

            original.Training = resumed.Training = restarted.Training = true;
            for (int step = 0; step < 3; step++)
            {
                original.TrainBatch(inputs, targets);
                resumed.TrainBatch(inputs, targets);
                restarted.TrainBatch(inputs, targets);
            }

            original.Training = resumed.Training = restarted.Training = false;
            foreach (Quad[] input in inputs) Assert.Equal(Outputs(original, input), Outputs(resumed, input));

            // without the optimizer state Adam starts afresh, so the copy drifts apart
            Assert.NotEqual(Outputs(original, inputs[0]), Outputs(restarted, inputs[0]));
        }

        [Fact]
        public void Load_RejectsThreeDimensionalLayersWithoutThreeAxes()
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(NetworkFactory.BuildConvolutional(Volume()), stream);
            string json = Encoding.UTF8.GetString(stream.ToArray());
            Assert.Contains("\"inputDepth\": 4", json, StringComparison.Ordinal);

            foreach (string property in new[] { "kernel", "strides", "pads", "scales" })
            {
                string damaged = json.Replace($"\"{property}\": [", $"\"{property}\": [ 7, ", StringComparison.Ordinal);
                Assert.NotEqual(json, damaged);
                InvalidDataException exception = Assert.Throws<InvalidDataException>(() => NetworkSerializer.Load(new MemoryStream(Encoding.UTF8.GetBytes(damaged))));
                Assert.Contains("three values", exception.Message, StringComparison.Ordinal);
            }
        }

        [Fact]
        public void ImageNetworks_SaveNoDepth()
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputHeight = 3, InputWidth = 3, OutputDimension = 2 }), stream);
            Assert.DoesNotContain("Depth", Encoding.UTF8.GetString(stream.ToArray()), StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void QuantizationAwareTraining_ResumesFromACheckpoint()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam, dropout: false));
            Rate(network.Optimizers, 0.01f);
            Assert.True(QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8) > 0);
            Quad[][] inputs = Samples(4, 7), targets = Targets(4);
            for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets);

            IConvolutionalNetwork loaded = RoundTrip(network, new SaveOptions { OptimizerState = true });
            Assert.Equal(QuantizationFormat.Int8, QuantizationAwareTraining.FormatOf(loaded.Optimizers));
            for (int step = 0; step < 3; step++)
            {
                network.TrainBatch(inputs, targets);
                loaded.TrainBatch(inputs, targets);
            }

            network.Training = loaded.Training = false;
            Assert.Equal(Outputs(network, inputs[1]), Outputs(loaded, inputs[1]));

            // the 3-D convolutions keep one int8 scale per filter: every filter's weights are multiples of one step
            var convolution = ((ConvolutionalNetwork)network).Layers.OfType<ConvolutionLayer>().First(x => x.Kernel.Volume > 1 && x.Groups == 2);
            int perFilter = convolution.Weights.Values.Length / convolution.OutputShape.Channels;
            for (int f = 0; f < convolution.OutputShape.Channels; f++)
            {
                float[] weights = convolution.Weights.Values.Skip(f * perFilter).Take(perFilter).Select(x => (float)x).ToArray();
                float step = weights.Max(Math.Abs) / 127;
                Assert.All(weights, w => Assert.Equal(Math.Round(w / step), w / step, 2));
            }
        }

        [Fact]
        public void Compaction_ComputesWhatTheNetworkComputes()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam));
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = Samples(4, 8);
            network.TrainBatch(inputs, Targets(4));
            network.Training = false;

            foreach (WeightPrecision precision in new[] { WeightPrecision.Single, WeightPrecision.Half, WeightPrecision.Int8 })
            {
                ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
                using var stream = new MemoryStream();
                CompactNetworkSerializer.Save(compact, stream);
                stream.Position = 0;
                ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);

                double tolerance = precision == WeightPrecision.Single ? 1e-5 : precision == WeightPrecision.Half ? 5e-3 : 5e-2;
                float[][] batch = loaded.PropagateBatch(inputs.Select(x => x.Select(v => (float)v).ToArray()).ToList());
                for (int i = 0; i < inputs.Length; i++)
                {
                    float[] expected = Outputs(network, inputs[i]);
                    AssertClose(expected, compact.Propagate(inputs[i]).Select(x => (float)x).ToArray(), tolerance, $"{precision} compact network");
                    AssertClose(expected, loaded.Propagate(inputs[i]).Select(x => (float)x).ToArray(), tolerance, $"{precision} loaded compact network");
                    AssertClose(expected, batch[i], tolerance, $"{precision} compact batch");
                }
            }

            // the first convolution has no activation, so its batch normalization is folded into it
            var compactNetwork = (ANN.Net.Compact.CompactConvolutionalNetwork)NetworkCompactor.Compact(network);
            Assert.Equal(((ConvolutionalNetwork)network).Layers.Count - 2, compactNetwork.OperationCount);
        }

        [Fact]
        public void LargeConvolution_CompactsOnSeveralThreads()
        {
            // enough work for the compact convolution to spread its rows over the processors
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 8, InputDepth = 8, InputHeight = 16, InputWidth = 16, Seed = 3,
                Layers = { new Convolution3DLayerSettings { Filters = 16, KernelSize = 3, Padding = 1, StrideDepth = 2 }, new GlobalAveragePoolingLayerSettings() }
            };
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            Quad[] input = Samples(1, 9, 8 * 8 * 16 * 16)[0];
            AssertClose(Outputs(network, input), NetworkCompactor.Compact(network).Propagate(input).Select(x => (float)x).ToArray(), 1e-5, "compact network");
        }

        [Fact]
        public void OnnxExport_MatchesOnnxRuntime_AndConvertsBack()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Volume(OptimizerTypes.Adam));
            Rate(network.Optimizers, 0.01f);
            Quad[][] inputs = Samples(5, 10);
            network.TrainBatch(inputs, Targets(5));
            network.Training = false;

            byte[] model = OnnxExporter.Export(network);
            float[][] samples = inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray();
            float[][] runtime = OnnxExportTests.Run(model, samples);
            IConvolutionalNetwork converted = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(model));
            Assert.Equal(Depth, converted.InputDepth);

            for (int i = 0; i < inputs.Length; i++)
            {
                float[] expected = Outputs(network, inputs[i]);
                AssertClose(expected, runtime[i], 1e-5, "ONNX Runtime");
                AssertClose(expected, Outputs(converted, inputs[i]), 1e-5, "the converted network");
            }

            // the converted network has the 3-D layers, without the dropout that export leaves out
            var layers = ((ConvolutionalNetwork)converted).Layers;
            Assert.Equal(((ConvolutionalNetwork)network).Layers.Where(x => x is not DropoutLayer).Select(x => (x.GetType(), x.OutputShape)), layers.Select(x => (x.GetType(), x.OutputShape)));
            Assert.All(layers.OfType<ConvolutionLayer>(), x => Assert.True(x.IsThreeDimensional));
            Assert.Equal(UpsamplingMode.Trilinear, layers.OfType<UpsamplingLayer>().First().Mode);
        }

        [Fact]
        public void OnnxExport_OfAVolumeWithoutOutputLayer_GivesTheVolume()
        {
            // a 3-D decoder: the outputs are the values of the last layer in channel, frame, row, column order
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputDepth = 2, InputHeight = 3, InputWidth = 3, Seed = 4,
                Layers =
                {
                    new TransposedConvolution3DLayerSettings { Filters = 3, KernelSize = 2, Stride = 2, ActivationType = ActivationTypes.HyperbolicTangens },
                    new Pooling3DLayerSettings { Type = PoolingType.Average, SizeDepth = 3, SizeHeight = 1, SizeWidth = 2, StrideDepth = 1, StrideHeight = 1, StrideWidth = 1, PaddingDepth = 1 },
                    new ConvolutionLayerSettings { Filters = 1, KernelSize = 1 }   // a 2-D layer on the output, which is one frame deep after this
                }
            };
            settings.Layers.Insert(2, new Convolution3DLayerSettings { Filters = 2, KernelDepth = 4, KernelHeight = 1, KernelWidth = 1, ActivationType = ActivationTypes.Identity });
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            Assert.Equal(1 * 6 * 5, network.OutputDimension);

            Quad[][] inputs = Samples(3, 11, 2 * 2 * 3 * 3);
            float[][] runtime = OnnxExportTests.Run(OnnxExporter.Export(network), inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray());
            IConvolutionalNetwork converted = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(OnnxExporter.Export(network)));
            for (int i = 0; i < inputs.Length; i++)
            {
                AssertClose(Outputs(network, inputs[i]), runtime[i], 1e-5, "ONNX Runtime");
                AssertClose(Outputs(network, inputs[i]), Outputs(converted, inputs[i]), 1e-5, "the converted network");
            }
        }

        /// <summary>
        /// Frames of a bright vertical bar that moves one column per frame to the right (label 0) or to the left (label 1),
        /// with noise. Every single frame looks alike for both directions; only the order of the frames tells them apart
        /// </summary>
        internal static (Quad[] Volume, int Label) MovingBar(Random random, int depth = 4, int height = 5, int width = 8)
        {
            int label = random.Next(2), direction = label == 0 ? 1 : -1;
            int start = label == 0 ? random.Next(width - depth + 1) : depth - 1 + random.Next(width - depth + 1);
            float brightness = 0.6f + (0.4f * (float)random.NextDouble());
            var volume = new Quad[depth * height * width];
            for (int z = 0; z < depth; z++)
            {
                int column = start + (z * direction);
                for (int y = 0; y < height; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        double noise = 0.1 * ((random.NextDouble() * 2) - 1);
                        volume[(((z * height) + y) * width) + x] = (Quad)((x == column ? brightness : 0) + noise);
                    }
                }
            }

            return (volume, label);
        }

        /// <summary>
        /// Held-out accuracy of a small network trained with <see cref="NetworkTrainer.Fit"/> on moving bars, whose first
        /// convolution is <paramref name="kernelDepth"/> frames deep
        /// </summary>
        private static double MovingBarAccuracy(int kernelDepth)
        {
            var random = new Random(12);
            var train = Enumerable.Range(0, 160).Select(_ => MovingBar(random)).ToArray();
            var test = Enumerable.Range(0, 100).Select(_ => MovingBar(random)).ToArray();
            Quad[] OneHot(int label) => new Quad[] { label == 0 ? 1 : 0, label == 1 ? 1 : 0 };

            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputDepth = 4, InputHeight = 5, InputWidth = 8, OutputDimension = 2, OutputApplySoftMax = true, Seed = 7, OptimizerType = OptimizerTypes.Adam,
                Layers =
                {
                    new Convolution3DLayerSettings { Filters = 4, KernelDepth = kernelDepth, KernelHeight = 1, KernelWidth = 3, PaddingWidth = 1, ActivationType = ActivationTypes.RELU },
                    new Pooling3DLayerSettings { Type = PoolingType.Max, SizeDepth = 1, SizeHeight = 5, SizeWidth = 2 },
                    new GlobalAveragePoolingLayerSettings()
                }
            });
            Rate(network.Optimizers, 0.02f);

            TrainingResult<IConvolutionalNetwork> result = NetworkTrainer.Fit(network, train.Select(x => x.Volume).ToList(), train.Select(x => OneHot(x.Label)).ToList(), new TrainingOptions
            {
                Epochs = 40, BatchSize = 8, Seed = 1, Accuracy = true,
                ValidationInputs = test.Select(x => x.Volume).ToList(), ValidationTargets = test.Select(x => OneHot(x.Label)).ToList()
            });

            IConvolutionalNetwork best = result.BestNetwork;
            best.Training = false;
            return test.Count(x => (best.Propagate(x.Volume)[1] > best.Propagate(x.Volume)[0] ? 1 : 0) == x.Label) / (double)test.Length;
        }

        [Fact]
        public void SmallNetwork_LearnsTheDirectionOfAMovingBar()
        {
            // a 2 x 1 x 3 kernel sees a column in two consecutive frames, which is where motion shows
            double accuracy = MovingBarAccuracy(2);
            Assert.True(accuracy >= 0.95, $"accuracy on held-out clips {accuracy}");
        }

        [Fact]
        public void FrameByFrameNetwork_CannotTellTheDirection()
        {
            // kernels one frame deep, pooling within frames and the average over all frames do not depend on the order of
            // the frames, and the frames of a bar moving right are those of a bar moving left in reverse order
            double accuracy = MovingBarAccuracy(1);
            Assert.True(accuracy < 0.75, $"accuracy on held-out clips {accuracy}");
        }
    }
}
