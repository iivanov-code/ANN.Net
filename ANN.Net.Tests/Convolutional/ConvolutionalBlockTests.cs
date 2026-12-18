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
    /// Group, instance and layer normalization, squeeze-and-excitation, self-attention, CBAM and 3-D residual blocks:
    /// gradients against finite differences, values worked out separately, batch training, saving and checkpoints,
    /// compaction and ONNX export
    /// </summary>
    public class ConvolutionalBlockTests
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

        public static TheoryData<int, int, int, int, int> GroupCases() => new TheoryData<int, int, int, int, int>
        {
            // channels, depth, height, width, groups
            { 4, 1, 3, 5, 2 },
            { 4, 1, 3, 3, 1 },
            { 3, 1, 2, 3, 3 },
            { 4, 2, 3, 2, 2 },
            { 4, 1, 1, 7, 4 }
        };

        [Theory]
        [MemberData(nameof(GroupCases))]
        public void GroupNormalization_GradientsMatchFiniteDifferences(int channels, int depth, int height, int width, int groups)
        {
            var random = new Random((channels * 1000) + (depth * 100) + (height * 10) + groups);
            var optimizers = new List<LearningRateOptimizer>();
            var layer = new GroupNormalizationLayer(new Shape(channels, depth, height, width), groups, 1e-5f, ActivationTypes.HyperbolicTangens, OptimizerTypes.Normal, optimizers);
            for (int c = 0; c < channels; c++)
            {
                layer.Gamma.Values[c] = (Quad)(0.5 + (0.3 * c));
                layer.Beta.Values[c] = (Quad)(0.1 * c);
            }

            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Gamma, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Beta, optimizers, random);
        }

        [Theory]
        [InlineData(LayerNormalizationMode.Channels, 1)]
        [InlineData(LayerNormalizationMode.Channels, 2)]
        [InlineData(LayerNormalizationMode.AllFeatures, 1)]
        [InlineData(LayerNormalizationMode.AllFeatures, 2)]
        public void LayerNormalization_GradientsMatchFiniteDifferences(LayerNormalizationMode mode, int depth)
        {
            var random = new Random(((int)mode * 10) + depth);
            var optimizers = new List<LearningRateOptimizer>();
            var layer = new LayerNormalizationLayer(new Shape(3, depth, 3, 2), mode, 1e-5f, ActivationTypes.SoftSign, OptimizerTypes.Normal, optimizers);
            for (int i = 0; i < layer.Gamma.Values.Length; i++)
            {
                layer.Gamma.Values[i] = (Quad)(0.6 + (0.1 * i));
                layer.Beta.Values[i] = (Quad)(0.05 * i);
            }

            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Gamma, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Beta, optimizers, random);
        }

        [Fact]
        public void Normalizations_ComputeTheirDefinitions()
        {
            var random = new Random(3);
            var shape = new Shape(4, 2, 3, 2);
            Quad[] input = RandomValues(random, shape.Size);
            double[] x = input.Select(v => (double)(float)v).ToArray();

            static double[] Normalized(double[] values)
            {
                double mean = values.Average(), variance = values.Select(v => (v - mean) * (v - mean)).Average();
                return values.Select(v => (v - mean) / Math.Sqrt(variance + 1e-5)).ToArray();
            }

            // instance normalization: every channel over its 12 positions
            var instance = new GroupNormalizationLayer(shape, 4, 1e-5f, ActivationTypes.Identity, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            double[] expected = Enumerable.Range(0, 4).SelectMany(c => Normalized(x.Skip(c * 12).Take(12).ToArray())).ToArray();
            AssertClose(expected.Select(v => (float)v).ToArray(), instance.Propagate(input).Select(v => (float)v).ToArray(), 1e-5, "instance normalization");

            // two groups of two channels
            var groups = new GroupNormalizationLayer(shape, 2, 1e-5f, ActivationTypes.Identity, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            expected = Enumerable.Range(0, 2).SelectMany(g => Normalized(x.Skip(g * 24).Take(24).ToArray())).ToArray();
            AssertClose(expected.Select(v => (float)v).ToArray(), groups.Propagate(input).Select(v => (float)v).ToArray(), 1e-5, "group normalization");

            // the whole sample: one group, and layer normalization over all features
            expected = Normalized(x);
            var one = new GroupNormalizationLayer(shape, 1, 1e-5f, ActivationTypes.Identity, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            var all = new LayerNormalizationLayer(shape, LayerNormalizationMode.AllFeatures, 1e-5f, ActivationTypes.Identity, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            AssertClose(expected.Select(v => (float)v).ToArray(), one.Propagate(input).Select(v => (float)v).ToArray(), 1e-5, "one group");
            AssertClose(expected.Select(v => (float)v).ToArray(), all.Propagate(input).Select(v => (float)v).ToArray(), 1e-5, "layer normalization of all features");

            // every position over its four channels
            var channels = new LayerNormalizationLayer(shape, LayerNormalizationMode.Channels, 1e-5f, ActivationTypes.Identity, OptimizerTypes.Normal, new List<LearningRateOptimizer>());
            expected = new double[x.Length];
            for (int p = 0; p < 12; p++)
            {
                double[] normalized = Normalized(Enumerable.Range(0, 4).Select(c => x[(c * 12) + p]).ToArray());
                for (int c = 0; c < 4; c++) expected[(c * 12) + p] = normalized[c];
            }

            AssertClose(expected.Select(v => (float)v).ToArray(), channels.Propagate(input).Select(v => (float)v).ToArray(), 1e-5, "layer normalization of the channels");
        }

        [Theory]
        [InlineData(1)]
        [InlineData(3)]
        public void SqueezeExcitation_GradientsMatchFiniteDifferences(int depth)
        {
            var random = new Random(depth);
            var optimizers = new List<LearningRateOptimizer>();
            SqueezeExcitationLayer layer;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(11))
            {
                layer = new SqueezeExcitationLayer(new Shape(6, depth, 3, 4), 2, ActivationTypes.HyperbolicTangens, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers);
            }

            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Reduce.Weights, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Reduce.Biases, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Expand.Weights, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Expand.Biases, optimizers, random);
        }

        [Fact]
        public void SqueezeExcitation_ScalesEveryChannelByTheSigmoidOfItsPerceptron()
        {
            SqueezeExcitationLayer layer;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(12))
            {
                layer = new SqueezeExcitationLayer(new Shape(2, 1, 2), 1, ActivationTypes.RELU, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
            }

            new Quad[] { 1, -2 }.CopyTo(layer.Reduce.Weights.Values, 0);       // h = relu(m0 - 2 m1 + 0.5)
            layer.Reduce.Biases.Values[0] = 0.5f;
            new Quad[] { 2, -1 }.CopyTo(layer.Expand.Weights.Values, 0);       // z = (2h, -h) + (0, 1)
            layer.Expand.Biases.Values[1] = 1;

            Quad[] output = layer.Propagate(new Quad[] { 1, 3, -1, 0 });       // means 2 and -0.5: h = 3.5
            double s0 = 1 / (1 + Math.Exp(-7)), s1 = 1 / (1 + Math.Exp(2.5));
            Assert.Equal(new[] { (float)s0, (float)(3 * s0), (float)-s1, 0f }, output.Select(x => (float)x).ToArray(), new FloatComparer(1e-6f));
        }

        private sealed class FloatComparer : IEqualityComparer<float>
        {
            private readonly float tolerance;

            public FloatComparer(float tolerance) => this.tolerance = tolerance;

            public bool Equals(float x, float y) => Math.Abs(x - y) <= tolerance;

            public int GetHashCode(float obj) => 0;
        }

        public static TheoryData<int, int, int, int, bool> AttentionCases() => new TheoryData<int, int, int, int, bool>
        {
            // depth, heads, key channels, normalization groups, residual
            { 1, 1, 0, 0, true },
            { 1, 2, 2, 2, true },
            { 2, 2, 4, 0, false },
            { 1, 4, 4, 4, true }
        };

        [Theory]
        [MemberData(nameof(AttentionCases))]
        public void SelfAttention_GradientsMatchFiniteDifferences(int depth, int heads, int keyChannels, int groups, bool residual)
        {
            int seed = (depth * 100) + (heads * 10) + keyChannels + groups;

            // a fresh layer for every check: a step with learning rate 1 would move the next check far away
            (SelfAttentionLayer Layer, List<LearningRateOptimizer> Optimizers) Build()
            {
                var optimizers = new List<LearningRateOptimizer>();
                using (ANN.Net.Utils.NetworkUtils.SeedRandom(seed))
                {
                    return (new SelfAttentionLayer(new Shape(4, depth, 2, 3), heads, keyChannels, groups, residual, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers),
                            optimizers);
                }
            }

            var random = new Random(seed);
            (SelfAttentionLayer layer, _) = Build();
            Assert.Equal(keyChannels == 0 ? 4 : keyChannels, layer.KeyChannels);
            ConvolutionalNetworkTests.AssertInputGradient(layer, random);

            for (int k = 0; k < 9; k++)
            {
                (layer, List<LearningRateOptimizer> optimizers) = Build();
                ConvolutionLayer projection = new[] { layer.Query, layer.Key, layer.Value, layer.Output }[k % 4];
                if (k == 8)
                {
                    if (groups > 0) ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Normalization.Gamma, optimizers, random);
                    continue;
                }

                ConvolutionalNetworkTests.AssertParameterGradients(layer, k < 4 ? projection.Weights : projection.Biases, optimizers, random);
            }
        }

        [Fact]
        public void SelfAttention_OfOnePosition_IsTheProjectedValue()
        {
            // with one position every query attends only to itself: the output is Wo (Wv x + bv) + bo + x
            var random = new Random(4);
            SelfAttentionLayer layer;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(13))
            {
                layer = new SelfAttentionLayer(new Shape(3, 1, 1), 1, 2, 0, true, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
            }

            foreach (ConvolutionLayer projection in new[] { layer.Value, layer.Output })
            {
                RandomValues(random, 3).CopyTo(projection.Biases.Values, 0);
            }

            Quad[] input = RandomValues(random, 3);
            double[] value = Enumerable.Range(0, 3).Select(c => (float)layer.Value.Biases.Values[c] + Enumerable.Range(0, 3).Sum(k => (float)layer.Value.Weights.Values[(c * 3) + k] * (double)(float)input[k])).ToArray();
            float[] expected = Enumerable.Range(0, 3).Select(c => (float)((float)input[c] + (float)layer.Output.Biases.Values[c]
                                                                          + Enumerable.Range(0, 3).Sum(k => (float)layer.Output.Weights.Values[(c * 3) + k] * value[k]))).ToArray();
            AssertClose(expected, layer.Propagate(input).Select(x => (float)x).ToArray(), 1e-5, "attention over one position");
        }

        [Theory]
        [InlineData(1, 4, 5, 3)]
        [InlineData(1, 1, 7, 3)]
        [InlineData(2, 3, 3, 3)]
        public void BlockAttention_GradientsMatchFiniteDifferences(int depth, int height, int width, int kernel)
        {
            // the maxima over the channels and the positions have kinks, so the inputs are kept apart
            var random = new Random((depth * 100) + (height * 10) + width);
            var optimizers = new List<LearningRateOptimizer>();
            ConvolutionalBlockAttentionLayer layer;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(14))
            {
                layer = new ConvolutionalBlockAttentionLayer(new Shape(4, depth, height, width), 2, kernel, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers);
            }

            Assert.Equal(new Triple(depth > 1 ? kernel : 1, height > 1 ? kernel : 1, kernel), layer.Spatial.Kernel);
            RandomValues(random, 2).CopyTo(layer.Biases1.Values, 0);

            ConvolutionalNetworkTests.AssertInputGradient(layer, random, distinct: true);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights1, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases1, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights2, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases2, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Spatial.Weights, optimizers, random);
        }

        [Theory]
        [InlineData(3, 1, 1, 1, 0)]
        [InlineData(4, 1, 2, 2, 0)]
        [InlineData(3, 2, 1, 1, 2)]
        [InlineData(2, 1, 1, 1, 1)]
        public void ResidualBlock3D_GradientsMatchFiniteDifferences(int filters, int strideDepth, int strideHeight, int strideWidth, int reduction)
        {
            var random = new Random((filters * 1000) + (strideDepth * 100) + (strideHeight * 10) + reduction);
            var optimizers = new List<LearningRateOptimizer>();
            ResidualBlockLayer block;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(15))
            {
                block = new ResidualBlockLayer(new Shape(3, 3, 4, 4), filters, new Triple(strideDepth, strideHeight, strideWidth), true, ActivationTypes.HyperbolicTangens,
                                                   new NetworkMode(), OptimizerTypes.Normal, WeightInitType.Xavier, optimizers, reduction);
            }

            Assert.Equal(filters != 3 || strideDepth != 1 || strideHeight != 1, block.Shortcut.Count > 0);
            Assert.Equal(reduction > 0 ? 5 : 4, block.Main.Count);
            Assert.All(block.Main.Concat(block.Shortcut).OfType<ConvolutionLayer>(), x => Assert.True(x.IsThreeDimensional));
            Assert.Equal(new Triple(3, 3, 3), ((ConvolutionLayer)block.Main[0]).Kernel);

            ConvolutionalNetworkTests.AssertInputGradient(block, random);
            ConvolutionalNetworkTests.AssertParameterGradients(block, ((ConvolutionLayer)block.Main[2]).Weights, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(block, ((BatchNormalizationLayer)block.Main[1]).Gamma, optimizers, random);
            if (block.Shortcut.Count > 0) ConvolutionalNetworkTests.AssertParameterGradients(block, ((ConvolutionLayer)block.Shortcut[0]).Weights, optimizers, random);
            if (reduction > 0) ConvolutionalNetworkTests.AssertParameterGradients(block, ((SqueezeExcitationLayer)block.Main[4]).Expand.Weights, optimizers, random);
        }

        [Fact]
        public void ResidualBlock3D_OfAVolumeOneFrameDeep_ComputesTheTwoDimensionalBlock()
        {
            // a 3x3x3 kernel over one frame with depth padding 1 only reads its middle frame
            var settings2D = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 5, InputWidth = 5, Seed = 6,
                Layers = { new ResidualBlockSettings { Filters = 3, Stride = 2, SqueezeExcitationReduction = 2 } }
            };
            var settings3D = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 5, InputWidth = 5, Seed = 6,
                Layers = { new ResidualBlock3DSettings { Filters = 3, StrideHeight = 2, StrideWidth = 2, SqueezeExcitationReduction = 2 } }
            };
            var plane = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(settings2D);
            var volume = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(settings3D);

            var planeBlock = (ResidualBlockLayer)plane.Layers[0];
            var volumeBlock = (ResidualBlockLayer)volume.Layers[0];
            foreach ((IConvolutionalLayer a, IConvolutionalLayer b) in planeBlock.Main.Concat(planeBlock.Shortcut).Zip(volumeBlock.Main.Concat(volumeBlock.Shortcut)))
            {
                if (a is not ConvolutionLayer flat) continue;

                // the middle frame of every 3x3x3 kernel holds the 3x3 weights, the other frames zeros
                var deep = (ConvolutionLayer)b;
                int perFrame = flat.Kernel.Volume, frames = deep.Kernel.Depth;
                Array.Clear(deep.Weights.Values);
                for (int k = 0; k < flat.Weights.Values.Length; k++)
                {
                    int kernel = k / perFrame, offset = k % perFrame;
                    deep.Weights.Values[(((kernel * frames) + (frames / 2)) * perFrame) + offset] = flat.Weights.Values[k];
                }
            }

            var excitation2D = (SqueezeExcitationLayer)planeBlock.Main[4];
            var excitation3D = (SqueezeExcitationLayer)volumeBlock.Main[4];
            excitation2D.Reduce.Weights.Values.CopyTo(excitation3D.Reduce.Weights.Values, 0);
            excitation2D.Expand.Weights.Values.CopyTo(excitation3D.Expand.Weights.Values, 0);

            Quad[] input = RandomValues(new Random(7), 50);
            Assert.Equal(plane.OutputDimension, volume.OutputDimension);
            AssertClose(Outputs(plane, input), Outputs(volume, input), 1e-6, "the 3-D block");
        }

        /// <summary>
        /// Every new layer between an image input and a soft-max output
        /// </summary>
        internal static ConvolutionalNetworkSettings Blocks(OptimizerTypes optimizer = OptimizerTypes.Normal, int seed = 1, bool dropout = true)
        {
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 6, InputWidth = 5, OutputDimension = 3, OutputApplySoftMax = true, OptimizerType = optimizer, Seed = seed,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity },
                    new GroupNormalizationLayerSettings { Groups = 4, ActivationType = ActivationTypes.SWISH },
                    new SqueezeExcitationLayerSettings { Reduction = 4 },
                    new ResidualBlockSettings { Filters = 8, SqueezeExcitationReduction = 2 },
                    new SelfAttentionLayerSettings { Heads = 2, KeyChannels = 4, NormalizationGroups = 2 },
                    new LayerNormalizationLayerSettings(),
                    new ConvolutionLayerSettings { Filters = 6, KernelSize = 3, Stride = 2, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new InstanceNormalizationLayerSettings { ActivationType = ActivationTypes.HyperbolicTangens },
                    new ConvolutionalBlockAttentionLayerSettings { Reduction = 2, KernelSize = 3 },
                    new LayerNormalizationLayerSettings { Mode = LayerNormalizationMode.AllFeatures },
                    new GlobalAveragePoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            };

            if (dropout) settings.Layers.Insert(5, new DropoutLayerSettings(0.1f));
            return settings;
        }

        /// <summary>
        /// The new layers on volumes: a 3-D residual block with a projection, squeeze-and-excitation, attention and
        /// normalization
        /// </summary>
        internal static ConvolutionalNetworkSettings VolumeBlocks(OptimizerTypes optimizer = OptimizerTypes.Normal, int seed = 2) => new ConvolutionalNetworkSettings
        {
            InputChannels = 2, InputDepth = 3, InputHeight = 4, InputWidth = 4, OutputDimension = 2, OptimizerType = optimizer, Seed = seed,
            Layers =
            {
                new ResidualBlock3DSettings { Filters = 4, StrideHeight = 2, StrideWidth = 2, SqueezeExcitationReduction = 2 },
                new GroupNormalizationLayerSettings { Groups = 2, ActivationType = ActivationTypes.RELU },
                new SelfAttentionLayerSettings { Heads = 2 },
                new ResidualBlock3DSettings { Filters = 4 },
                new LayerNormalizationLayerSettings(),
                new ConvolutionalBlockAttentionLayerSettings { HiddenChannels = 2, KernelSize = 3 },
                new LayerNormalizationLayerSettings { Mode = LayerNormalizationMode.AllFeatures },
                new SqueezeExcitationLayerSettings { HiddenChannels = 3, ActivationType = ActivationTypes.SWISH },
                new GlobalAveragePoolingLayerSettings()
            }
        };

        private static Quad[][] Samples(int count, int seed, int size) => Enumerable.Range(0, count).Select(i => RandomValues(new Random(seed + i), size)).ToArray();

        private static Quad[][] Targets(int count, int classes) =>
            Enumerable.Range(0, count).Select(i => Enumerable.Range(0, classes).Select(j => (Quad)(j == i % classes ? 1 : 0)).ToArray()).ToArray();

        [Fact]
        public void Layers_HaveTheShapesAndParametersOfTheirSettings()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(Blocks());
            Assert.Equal(new[]
            {
                typeof(ConvolutionLayer), typeof(GroupNormalizationLayer), typeof(SqueezeExcitationLayer), typeof(ResidualBlockLayer), typeof(SelfAttentionLayer),
                typeof(DropoutLayer), typeof(LayerNormalizationLayer), typeof(ConvolutionLayer), typeof(GroupNormalizationLayer), typeof(ConvolutionalBlockAttentionLayer),
                typeof(LayerNormalizationLayer), typeof(GlobalAveragePoolingLayer), typeof(DenseLayer), typeof(DenseLayer)
            }, network.Layers.Select(x => x.GetType()));
            Assert.Equal(6, ((GroupNormalizationLayer)network.Layers[8]).Groups);
            Assert.Equal(new Shape(6, 3, 3), network.Layers[9].OutputShape);

            long expected = (8 * 2 * 9) + 8                       // convolution
                            + (2 * 8)                             // group normalization
                            + (8 * 2) + 2 + (2 * 8) + 8           // squeeze-and-excitation with 2 hidden neurons
                            + (2 * 8 * 8 * 9) + (2 * 2 * 8)       // residual block: two convolutions, two batch normalizations
                            + (8 * 4) + 4 + (4 * 8) + 8           // its squeeze-and-excitation with 4 hidden neurons
                            + (2 * 8)                             // attention: group normalization
                            + (2 * ((4 * 8) + 4)) + (2 * ((8 * 8) + 8)) // query and key, value and output
                            + (2 * 8)                             // layer normalization of the channels
                            + (6 * 8 * 9) + 6                     // convolution
                            + (2 * 6)                             // instance normalization
                            + (3 * 6) + 3 + (6 * 3) + 6 + (2 * 9) + 1 // CBAM: perceptron and 3x3 spatial convolution
                            + (2 * 6 * 3 * 3)                     // layer normalization of all features
                            + (6 * 5) + 5 + (5 * 3) + 3;          // dense and output layers
            Assert.Equal(expected, network.ParameterCount);

            var volume = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(VolumeBlocks());
            Assert.Equal(new Shape(4, 3, 2, 2), volume.Layers[0].OutputShape);
            Assert.Equal(new Triple(3, 3, 3), ((ConvolutionLayer)((ConvolutionalBlockAttentionLayer)volume.Layers[5]).Spatial).Kernel);
            Assert.Equal(2, volume.OutputDimension);
        }

        [Theory]
        [InlineData(0)]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        [InlineData(4)]
        [InlineData(5)]
        [InlineData(6)]
        [InlineData(7)]
        [InlineData(8)]
        public void InvalidSettings_AreRejectedWhenTheNetworkIsBuilt(int index)
        {
            var settings = new ConvolutionalNetworkSettings { InputChannels = 6, InputHeight = 4, InputWidth = 4, OutputDimension = 2 };
            switch (index)
            {
                case 0: settings.Layers.Add(new GroupNormalizationLayerSettings { Groups = 4 }); break;
                case 1: settings.Layers.Add(new GroupNormalizationLayerSettings { Groups = 2, Epsilon = 0 }); break;
                case 2: settings.Layers.Add(new SelfAttentionLayerSettings { Heads = 4 }); break;
                case 3: settings.Layers.Add(new SelfAttentionLayerSettings { Heads = 2, KeyChannels = 3 }); break;
                case 4: settings.Layers.Add(new ConvolutionalBlockAttentionLayerSettings { KernelSize = 4 }); break;
                case 5: settings.Layers.Add(new SqueezeExcitationLayerSettings { Reduction = 0 }); break;
                case 6: settings.Layers.Add(new ResidualBlock3DSettings { Filters = 2, StrideDepth = 0 }); break;
                case 7: settings.Layers.Add(new LayerNormalizationLayerSettings { Mode = (LayerNormalizationMode)7 }); break;
                default:
                    settings.Layers.Add(new DenseLayerSettings { NeuronsCount = 4 });
                    settings.Layers.Add(new LayerNormalizationLayerSettings());
                    break;
            }

            ArgumentException exception = Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            if (index == 8) Assert.Contains("before dense layers", exception.Message, StringComparison.Ordinal);
        }

        [Fact]
        public void TrainBatch_OfOneSample_TrainsAsPropagateAndBackpropagate()
        {
            foreach (Func<ConvolutionalNetworkSettings> build in new Func<ConvolutionalNetworkSettings>[] { () => Blocks(OptimizerTypes.Adam, dropout: false), () => VolumeBlocks(OptimizerTypes.Adam) })
            {
                IConvolutionalNetwork batched = NetworkFactory.BuildConvolutional(build());
                IConvolutionalNetwork single = NetworkFactory.BuildConvolutional(build());
                Rate(batched.Optimizers.Concat(single.Optimizers), 0.01f);
                Quad[] input = Samples(1, 4, batched.InputSize)[0], target = Targets(1, batched.OutputDimension)[0];

                for (int i = 0; i < 3; i++)
                {
                    batched.TrainBatch(new[] { input }, new[] { target });
                    single.Propagate(input);
                    single.Backpropagate(target);
                }

                Assert.Equal(Outputs(single, input), Outputs(batched, input));
            }
        }

        [Fact]
        public void TrainBatch_DoesNotDependOnTheNumberOfThreads()
        {
            Quad[][] inputs = Samples(8, 5, 2 * 6 * 5), targets = Targets(8, 3);

            float[] Trained(int threads)
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Blocks(OptimizerTypes.Adam));
                Rate(network.Optimizers, 0.01f);
                for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = threads, ChunkSize = 2 });
                network.Training = false;
                return Outputs(network, inputs[0]);
            }

            float[] one = Trained(1);
            Assert.Equal(one, Trained(4));
            Assert.NotEqual(Outputs(NetworkFactory.BuildConvolutional(Blocks()), inputs[0]), one);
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
            foreach (Func<ConvolutionalNetworkSettings> build in new Func<ConvolutionalNetworkSettings>[] { () => Blocks(OptimizerTypes.Adam, dropout: false), () => VolumeBlocks(OptimizerTypes.Adam) })
            {
                IConvolutionalNetwork original = NetworkFactory.BuildConvolutional(build());
                Rate(original.Optimizers, 0.01f);
                Quad[][] inputs = Samples(6, 6, original.InputSize), targets = Targets(6, original.OutputDimension);
                for (int step = 0; step < 3; step++) original.TrainBatch(inputs, targets);

                IConvolutionalNetwork resumed = RoundTrip(original, new SaveOptions { OptimizerState = true });
                IConvolutionalNetwork restarted = RoundTrip(original);
                Assert.Equal(original.ParameterCount, resumed.ParameterCount);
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
                Assert.NotEqual(Outputs(original, inputs[0]), Outputs(restarted, inputs[0]));
            }
        }

        [Fact]
        public void Compaction_ComputesWhatTheNetworkComputes()
        {
            foreach (Func<ConvolutionalNetworkSettings> build in new Func<ConvolutionalNetworkSettings>[] { () => Blocks(OptimizerTypes.Adam), () => VolumeBlocks(OptimizerTypes.Adam) })
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(build());
                Rate(network.Optimizers, 0.01f);
                Quad[][] inputs = Samples(4, 8, network.InputSize);
                network.TrainBatch(inputs, Targets(4, network.OutputDimension));
                network.Training = false;

                foreach (WeightPrecision precision in new[] { WeightPrecision.Single, WeightPrecision.Half, WeightPrecision.Int8 })
                {
                    ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
                    using var stream = new MemoryStream();
                    CompactNetworkSerializer.Save(compact, stream);
                    stream.Position = 0;
                    ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);
                    Assert.Equal(compact.ParameterCount, loaded.ParameterCount);

                    double tolerance = precision == WeightPrecision.Single ? 1e-5 : precision == WeightPrecision.Half ? 1e-2 : 1e-1;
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
        }

        [Fact]
        public void OnnxExport_MatchesOnnxRuntime()
        {
            foreach (Func<ConvolutionalNetworkSettings> build in new Func<ConvolutionalNetworkSettings>[] { () => Blocks(OptimizerTypes.Adam), () => VolumeBlocks(OptimizerTypes.Adam) })
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(build());
                Rate(network.Optimizers, 0.01f);
                Quad[][] inputs = Samples(5, 10, network.InputSize);
                network.TrainBatch(inputs, Targets(5, network.OutputDimension));
                network.Training = false;

                // ONNX Runtime and the imported model (which OnnxExportTests.Run also checks) compute the network
                float[][] runtime = OnnxExportTests.Run(OnnxExporter.Export(network), inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray());
                for (int i = 0; i < inputs.Length; i++) AssertClose(Outputs(network, inputs[i]), runtime[i], 1e-5, "ONNX Runtime");
            }
        }

        [Fact]
        public void SmallNetwork_WithAttentionAndNormalization_Learns()
        {
            // which of two quadrants holds a bright spot: the attention and normalizations must pass position information on
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 4, InputWidth = 4, OutputDimension = 2, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Seed = 3,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity },
                    new GroupNormalizationLayerSettings { Groups = 2, ActivationType = ActivationTypes.RELU },
                    new SelfAttentionLayerSettings { Heads = 2 },
                    new SqueezeExcitationLayerSettings { Reduction = 2 },
                    new LayerNormalizationLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 8, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            };
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            Rate(network.Optimizers, 0.01f);

            var random = new Random(5);
            (Quad[] Input, Quad[] Target) Sample()
            {
                int label = random.Next(2), row = random.Next(4), column = (label * 2) + random.Next(2);
                var input = Enumerable.Range(0, 16).Select(_ => (Quad)(random.NextDouble() * 0.2)).ToArray();
                input[(row * 4) + column] = 1;
                return (input, new Quad[] { label == 0 ? 1 : 0, label });
            }

            var test = Enumerable.Range(0, 40).Select(_ => Sample()).ToArray();
            double Loss() => test.Average(x =>
            {
                network.Propagate(x.Input);
                return (double)(float)network.Loss(x.Target);
            });

            double before = Loss();
            for (int step = 0; step < 60; step++)
            {
                var batch = Enumerable.Range(0, 8).Select(_ => Sample()).ToArray();
                network.TrainBatch(batch.Select(x => x.Input).ToArray(), batch.Select(x => x.Target).ToArray());
            }

            double after = Loss();
            Assert.True(after < before / 4, $"the loss went from {before} to {after}");
        }
    }
}
