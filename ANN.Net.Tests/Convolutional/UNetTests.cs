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
using ANN.Net.Tests.Networks;
using Xunit;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// U-Nets built by <see cref="NetworkFactory.BuildUNet"/>: their layers, gradients, a segmentation that trains,
    /// freezing the encoder, saving, compaction, ONNX export and a diffusion model with a U-Net denoiser
    /// </summary>
    public class UNetTests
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

        /// <summary>
        /// A small U-Net with every option that is not the default
        /// </summary>
        private static UNetSettings Small(int seed = 1) => new UNetSettings
        {
            InputChannels = 3, ConditioningChannels = 2, InputHeight = 8, InputWidth = 4, OutputChannels = 2,
            BaseFilters = 4, Depth = 2, ConvolutionsPerLevel = 1, Normalization = UNetNormalization.Group, NormalizationGroups = 2,
            ActivationType = ActivationTypes.SWISH, Downsampling = UNetDownsampling.StridedConvolution, Upsampling = UNetUpsampling.UpsampleConvolution,
            UpsamplingMode = UpsamplingMode.Bilinear, AttentionLevels = 2, AttentionHeads = 2, DropoutRate = 0.1f, Seed = seed
        };

        [Fact]
        public void Layout_HasTheLevelsAndSkipConnectionsOfItsSettings()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildUNet(new UNetSettings { InputChannels = 3, InputHeight = 16, InputWidth = 16, OutputChannels = 2, BaseFilters = 4, Seed = 1 });
            Assert.Equal(2 * 16 * 16, network.OutputDimension);
            Assert.Equal(3 * 16 * 16, network.InputSize);
            Assert.Equal(new[] { "down0", "down1", "down2" }, network.Skips.Names);
            Assert.All(network.Layers.OfType<SkipMergeLayer>(), x => Assert.True(x.Concatenate && x.SkipFirst));
            Assert.Equal(new Shape(4 + 4, 16, 16), network.Layers.OfType<SkipMergeLayer>().Last().OutputShape);
            Assert.Equal(new Shape(16 + 16, 4, 4), network.Layers.OfType<SkipMergeLayer>().First().OutputShape);
            Assert.Equal(new Shape(16, 2, 2), network.Layers.OfType<PoolingLayer>().Last().OutputShape);

            // levels of 4, 8, 16 and 32 filters with two 3x3 convolutions without bias and batch normalization each
            long Unit(int input, int filters) => (input * filters * 9) + (2 * filters);
            long expected = Unit(3, 4) + Unit(4, 4) + Unit(4, 8) + Unit(8, 8) + Unit(8, 16) + Unit(16, 16) + Unit(16, 32) + Unit(32, 32)
                            + (32 * 16 * 4) + 16 + Unit(32, 16) + Unit(16, 16)       // up to the third level and its convolutions
                            + (16 * 8 * 4) + 8 + Unit(16, 8) + Unit(8, 8)
                            + (8 * 4 * 4) + 4 + Unit(8, 4) + Unit(4, 4)
                            + (4 * 2) + 2;                                         // the 1x1 output convolution
            Assert.Equal(expected, network.ParameterCount);

            ConvolutionalNetworkSettings layout = NetworkFactory.UNetLayout(Small());
            Assert.Equal("input", layout.SaveInputAs);

            // the conditioning channel reaches the deeper encoder level, the bottleneck and both decoder levels
            Assert.Equal(4, layout.Layers.OfType<ConcatenateSkipSettings>().Count(x => x.From == "input" && x.Alignment == SkipAlignment.AveragePool && x.FirstChannel == 1));
            Assert.Equal(3, layout.Layers.OfType<SelfAttentionLayerSettings>().Count());
            Assert.Single(layout.Layers.OfType<DropoutLayerSettings>());
            Assert.Equal(2 * 8 * 4, NetworkFactory.BuildConvolutional(layout).OutputDimension);
        }

        [Theory]
        [InlineData(1, UNetSkipMerge.Concatenate, UNetUpsampling.TransposedConvolution)]
        [InlineData(1, UNetSkipMerge.Add, UNetUpsampling.UpsampleConvolution)]
        [InlineData(3, UNetSkipMerge.Concatenate, UNetUpsampling.UpsampleConvolution)]
        [InlineData(3, UNetSkipMerge.Add, UNetUpsampling.TransposedConvolution)]
        public void OneAndThreeDimensionalUNets_GiveAValueForEveryPosition(int dimensions, UNetSkipMerge merge, UNetUpsampling upsampling)
        {
            var settings = new UNetSettings
            {
                InputChannels = 2, ConditioningChannels = 1, InputDepth = dimensions == 3 ? 4 : 1, InputHeight = dimensions == 3 ? 4 : 1, InputWidth = 8,
                BaseFilters = 2, Depth = 2, ConvolutionsPerLevel = 1, SkipMerge = merge, Upsampling = upsampling, UpsamplingMode = UpsamplingMode.Bilinear,
                Downsampling = dimensions == 1 ? UNetDownsampling.StridedConvolution : UNetDownsampling.MaxPooling, Seed = 2
            };
            var network = (ConvolutionalNetwork)NetworkFactory.BuildUNet(settings);
            Assert.Equal(network.InputSize / 2, network.OutputDimension);
            Assert.Equal(dimensions == 3, network.Layers.OfType<ConvolutionLayer>().All(x => x.IsThreeDimensional));
            Assert.Equal(merge == UNetSkipMerge.Add ? 2 : 0, network.Layers.OfType<SkipMergeLayer>().Count(x => !x.Concatenate));

            Rate(network.Optimizers, 0.01f);
            var random = new Random(3);
            Quad[][] inputs = Enumerable.Range(0, 4).Select(_ => RandomValues(random, network.InputSize)).ToArray();
            Quad[][] targets = Enumerable.Range(0, 4).Select(_ => RandomValues(random, network.OutputDimension)).ToArray();
            Quad first = network.TrainBatch(inputs, targets), last = first;
            for (int step = 0; step < 10; step++) last = network.TrainBatch(inputs, targets);
            Assert.True(last < first, $"the loss went from {first} to {last}");
        }

        [Theory]
        [InlineData(0, "multiple of 2^2")]
        [InlineData(1, "conditioning channels")]
        [InlineData(2, "odd")]
        [InlineData(3, "Attention")]
        public void InvalidSettings_AreRejected(int index, string message)
        {
            UNetSettings settings = Small();
            switch (index)
            {
                case 0: settings.InputWidth = 6; break;
                case 1: settings.ConditioningChannels = 3; break;
                case 2: settings.KernelSize = 2; break;
                default: settings.AttentionLevels = 4; break;
            }

            ArgumentException exception = Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUNet(settings));
            Assert.Contains(message, exception.Message, StringComparison.Ordinal);
        }

        [Fact]
        public void Gradients_OfAUNetWithEveryOption_MatchFiniteDifferences()
        {
            UNetSettings settings = Small();
            settings.DropoutRate = 0;
            settings.InputHeight = 4;
            settings.OptimizerType = OptimizerTypes.Normal;
            var network = (ConvolutionalNetwork)NetworkFactory.BuildUNet(settings);
            Rate(network.Optimizers, 0);
            SkipConnectionTests.AssertNetworkGradients(network, 5, perTensor: 5);
        }

        /// <summary>
        /// Dark noisy images with a few bright pixels, and the mask of the bright pixels
        /// </summary>
        private static (Quad[] Image, Quad[] Mask) Bright(Random random)
        {
            var image = new Quad[64];
            var mask = new Quad[64];
            for (int i = 0; i < image.Length; i++) image[i] = (Quad)(random.NextDouble() * 0.3);
            for (int k = 0; k < 6; k++)
            {
                int i = random.Next(64);
                image[i] = (Quad)(0.7 + (random.NextDouble() * 0.3));
                mask[i] = 1;
            }

            return (image, mask);
        }

        private static IConvolutionalNetwork Segmenter() => NetworkFactory.BuildUNet(new UNetSettings
        {
            InputHeight = 8, InputWidth = 8, BaseFilters = 4, Depth = 2, ConvolutionsPerLevel = 1, OutputActivationType = ActivationTypes.Sigmoid, Seed = 4
        });

        private static double Accuracy(IConvolutionalNetwork network, (Quad[] Image, Quad[] Mask)[] test)
        {
            network.Training = false;
            double accuracy = test.Average(x => network.Propagate(x.Image).Zip(x.Mask, (o, m) => (float)o > 0.5f == (float)m > 0.5f ? 1.0 : 0).Average());
            network.Training = true;
            return accuracy;
        }

        [Fact]
        public void Segmentation_LearnsTheMaskOfTheBrightPixels()
        {
            IConvolutionalNetwork network = Segmenter();
            Rate(network.Optimizers, 0.02f);
            var random = new Random(6);
            (Quad[] Image, Quad[] Mask)[] test = Enumerable.Range(0, 20).Select(_ => Bright(random)).ToArray();

            for (int step = 0; step < 60; step++)
            {
                (Quad[] Image, Quad[] Mask)[] batch = Enumerable.Range(0, 8).Select(_ => Bright(random)).ToArray();
                network.TrainBatch(batch.Select(x => x.Image).ToArray(), batch.Select(x => x.Mask).ToArray());
            }

            double accuracy = Accuracy(network, test);
            Assert.True(accuracy > 0.98, $"{accuracy:P1} of the pixels are right");
        }

        [Fact]
        public void FrozenEncoder_KeepsItsWeightsWhileTheDecoderLearns()
        {
            IConvolutionalNetwork network = Segmenter();
            var trainable = (ConvolutionalNetwork)network;
            int decoder = trainable.Layers.ToList().FindIndex(x => x is TransposedConvolutionLayer);
            network.FreezeFirst(decoder);
            Assert.All(network.Tensors, x => Assert.Equal(x.Layer >= decoder, x.Trainable));
            Assert.Equal(network.Tensors.Count, network.Tensors.Select(x => x.Name).Distinct().Count());

            Quad[][] encoder = trainable.Layers.Take(decoder).OfType<ConvolutionLayer>().Select(x => (Quad[])x.Weights.Values.Clone()).ToArray();
            var output = (ConvolutionLayer)trainable.Layers[^1];
            Quad[] head = (Quad[])output.Weights.Values.Clone();

            Rate(network.Optimizers, 0.02f);
            var random = new Random(7);
            for (int step = 0; step < 5; step++)
            {
                (Quad[] Image, Quad[] Mask)[] batch = Enumerable.Range(0, 4).Select(_ => Bright(random)).ToArray();
                network.TrainBatch(batch.Select(x => x.Image).ToArray(), batch.Select(x => x.Mask).ToArray());
            }

            Assert.Equal(encoder, trainable.Layers.Take(decoder).OfType<ConvolutionLayer>().Select(x => x.Weights.Values).ToArray());
            Assert.NotEqual(head, output.Weights.Values);

            // the frozen tensors are saved as frozen
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            stream.Position = 0;
            IConvolutionalNetwork loaded = NetworkSerializer.Load<IConvolutionalNetwork>(stream);
            Assert.Equal(network.Tensors.Select(x => (x.Name, x.Trainable)), loaded.Tensors.Select(x => (x.Name, x.Trainable)));
        }

        [Fact]
        public void SavingCompactionAndOnnxExport_ComputeWhatTheUNetComputes()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildUNet(Small());
            Rate(network.Optimizers, 0.01f);
            var random = new Random(8);
            Quad[][] inputs = Enumerable.Range(0, 3).Select(_ => RandomValues(random, network.InputSize)).ToArray();
            network.TrainBatch(inputs, inputs.Select(_ => RandomValues(random, network.OutputDimension)).ToArray());
            network.Training = false;

            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream, new SaveOptions { OptimizerState = true });
            stream.Position = 0;
            IConvolutionalNetwork loaded = NetworkSerializer.Load<IConvolutionalNetwork>(stream);
            Assert.Equal(network.ParameterCount, loaded.ParameterCount);

            ICompactNetwork compact = NetworkCompactor.Compact(network);
            float[][] runtime = OnnxExportTests.Run(OnnxExporter.Export(network), inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray());
            for (int i = 0; i < inputs.Length; i++)
            {
                float[] expected = Outputs(network, inputs[i]);
                Assert.Equal(expected, Outputs(loaded, inputs[i]));
                AssertClose(expected, compact.Propagate(inputs[i]).Select(x => (float)x).ToArray(), 1e-5, "the compact U-Net");
                AssertClose(expected, runtime[i], 1e-5, "ONNX Runtime");
            }
        }

        [Fact]
        public void Diffusion_WithAUNetDenoiser_LearnsAndSamplesTinyImages()
        {
            // 8 x 8 images of a bright square in the top left or bottom right corner, in [-1, 1]; the 4 values of the
            // step embedding are 4 constant input channels, which every level of the U-Net reads again
            IConvolutionalNetwork denoiser = NetworkFactory.BuildUNet(new UNetSettings
            {
                InputChannels = 1 + 4, ConditioningChannels = 4, InputHeight = 8, InputWidth = 8, OutputChannels = 1,
                BaseFilters = 4, Depth = 2, ConvolutionsPerLevel = 1, Normalization = UNetNormalization.Group, NormalizationGroups = 2,
                ActivationType = ActivationTypes.SWISH, AttentionLevels = 1, Seed = 9
            });
            Rate(denoiser.Optimizers, 0.02f);

            IDiffusionModel model = NetworkFactory.BuildDiffusion(new DiffusionSettings
            {
                Denoiser = denoiser, Steps = 50, BetaEnd = 0.2f, TimeEmbeddingSize = 4, SampleClip = 1, Prediction = DiffusionPrediction.Sample, Seed = 10
            });
            Assert.Equal(64, model.SampleSize);

            static Quad[] Square(int corner) => Enumerable.Range(0, 64).Select(p =>
            {
                int row = p / 8, column = p % 8;
                bool inside = corner == 0 ? row < 4 && column < 4 : row >= 4 && column >= 4;
                return (Quad)(inside ? 1 : -1);
            }).ToArray();

            Quad[][] images = Enumerable.Range(0, 32).Select(i => Square(i % 2)).ToArray();
            IReadOnlyList<DiffusionEpochResult> history = model.Fit(images, new DiffusionTrainingOptions { Epochs = 15, BatchSize = 16 });
            double early = history.Take(3).Average(x => x.Loss), late = history.TakeLast(3).Average(x => x.Loss);
            Assert.True(late < early / 2, $"the loss went from {early} to {late}");

            // with x₀-prediction the denoiser learns the two squares quickly: DDIM samples look like one of them, and both
            // come up
            Quad[][] samples = model.SampleDdim(4, 10);
            var corners = new HashSet<int>();
            foreach (Quad[] sample in samples)
            {
                double[] agreement = new[] { 0, 1 }.Select(c => sample.Zip(Square(c), (s, t) => Math.Sign((float)s) == Math.Sign((float)t) ? 1.0 : 0).Average()).ToArray();
                Assert.True(agreement.Max() > 0.9, $"a sample agrees with a square on {agreement.Max():P0} of its pixels");
                corners.Add(agreement[0] > agreement[1] ? 0 : 1);
            }

            Assert.Equal(2, corners.Count);

            // the U-Net saves and loads inside the diffusion model
            using var stream = new MemoryStream();
            ModelSerializer.Save(model, stream);
            stream.Position = 0;
            IDiffusionModel loaded = ModelSerializer.LoadDiffusion(stream);
            Assert.Equal(model.PredictNoise(images[1], 7), loaded.PredictNoise(images[1], 7));
        }
    }
}
