using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Tests.Networks;
using Xunit;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// Dilated, grouped and depthwise convolutions, 1-D convolutions and pooling, and upsampling
    /// </summary>
    public class ConvolutionVariantsTests
    {
        private static Quad[] Values(Random random, int count) => Enumerable.Range(0, count).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

        private static ConvolutionLayer Convolution(Shape input, int filters, int kernelHeight, int kernelWidth, Pair stride, Pair padding, Pair dilation, int groups,
                                                    ICollection<LearningRateOptimizer> optimizers = null, ActivationTypes activation = ActivationTypes.Identity) =>
            new ConvolutionLayer(input, filters, kernelHeight, kernelWidth, stride, padding, activation, OptimizerTypes.Normal, WeightInitType.Xavier,
                                 optimizers ?? new List<LearningRateOptimizer>(), true, dilation, groups);

        public static TheoryData<int, int, int, int, int, int, int> Cases() => new TheoryData<int, int, int, int, int, int, int>
        {
            // channels, filters, kernel, stride, padding, dilation, groups
            { 2, 3, 3, 1, 2, 2, 1 },
            { 4, 4, 3, 1, 1, 1, 2 },
            { 3, 6, 3, 2, 1, 1, 3 },   // depthwise with two kernels per channel
            { 4, 4, 2, 2, 2, 3, 4 },   // depthwise, dilated and strided
            { 2, 2, 3, 1, 3, 2, 2 },
        };

        [Theory]
        [MemberData(nameof(Cases))]
        public void Convolution_GradientsMatchFiniteDifferences(int channels, int filters, int kernel, int stride, int padding, int dilation, int groups)
        {
            var random = new Random((channels * 1000) + (kernel * 100) + (dilation * 10) + groups);
            var optimizers = new List<LearningRateOptimizer>();
            ConvolutionLayer layer = Convolution(new Shape(channels, 7, 6), filters, kernel, kernel, stride, padding, dilation, groups, optimizers, ActivationTypes.HyperbolicTangens);
            Values(random, layer.Biases.Values.Length).CopyTo(layer.Biases.Values, 0);

            Assert.Equal(filters * channels / groups * kernel * kernel, layer.Weights.Values.Length);
            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights, optimizers, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases, optimizers, random);
        }

        [Fact]
        public void Dilation_IsTheKernelWithZerosBetweenItsValues()
        {
            var random = new Random(1);
            ConvolutionLayer dilated = Convolution(new Shape(2, 8, 9), 2, 3, 2, 1, new Pair(2, 1), new Pair(2, 3), 1);
            ConvolutionLayer spread = Convolution(new Shape(2, 8, 9), 2, 5, 4, 1, new Pair(2, 1), 1, 1);
            Values(random, dilated.Weights.Values.Length).CopyTo(dilated.Weights.Values, 0);
            Array.Clear(spread.Weights.Values);
            for (int f = 0; f < 2; f++)
            {
                for (int c = 0; c < 2; c++)
                {
                    for (int ky = 0; ky < 3; ky++)
                    {
                        for (int kx = 0; kx < 2; kx++)
                        {
                            spread.Weights.Values[(((((f * 2) + c) * 5) + (ky * 2)) * 4) + (kx * 3)] = dilated.Weights.Values[(((((f * 2) + c) * 3) + ky) * 2) + kx];
                        }
                    }
                }
            }

            Quad[] input = Values(random, 2 * 8 * 9);
            Assert.Equal(spread.OutputShape, dilated.OutputShape);
            Assert.Equal(spread.Propagate(input).Select(x => (float)x), dilated.Propagate(input).Select(x => (float)x));
        }

        [Fact]
        public void Groups_AreSeparateConvolutionsOnTheirChannels()
        {
            var random = new Random(2);
            ConvolutionLayer grouped = Convolution(new Shape(4, 5, 5), 6, 3, 3, 1, 1, 1, 2);
            Values(random, grouped.Weights.Values.Length).CopyTo(grouped.Weights.Values, 0);
            Values(random, 6).CopyTo(grouped.Biases.Values, 0);
            Quad[] input = Values(random, 4 * 5 * 5);
            Quad[] output = grouped.Propagate(input);

            for (int g = 0; g < 2; g++)
            {
                ConvolutionLayer single = Convolution(new Shape(2, 5, 5), 3, 3, 3, 1, 1, 1, 1);
                Array.Copy(grouped.Weights.Values, g * 3 * 2 * 9, single.Weights.Values, 0, 3 * 2 * 9);
                Array.Copy(grouped.Biases.Values, g * 3, single.Biases.Values, 0, 3);

                Quad[] part = single.Propagate(input.Skip(g * 2 * 25).Take(2 * 25).ToArray());
                Assert.Equal(part.Select(x => (float)x), output.Skip(g * 3 * 25).Take(3 * 25).Select(x => (float)x));
            }
        }

        [Fact]
        public void InvalidGroupsAndDilation_Throw()
        {
            var settings = new ConvolutionalNetworkSettings { InputChannels = 4, InputHeight = 6, InputWidth = 6 };
            settings.Layers.Add(new ConvolutionLayerSettings { Filters = 6, Groups = 4 });
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            settings.Layers[0] = new ConvolutionLayerSettings { Filters = 4, Groups = 0 };
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            settings.Layers[0] = new ConvolutionLayerSettings { Filters = 4, Dilation = 0 };
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            settings.Layers[0] = new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Dilation = 3 };   // covers 7 of 6 rows
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            settings.Layers[0] = new Convolution1DLayerSettings();
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
            settings.Layers[0] = new UpsamplingLayerSettings { Scale = 0 };
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(settings));
        }

        [Fact]
        public void Convolution1D_IsATwoDimensionalConvolutionOneRowHigh()
        {
            var random = new Random(3);
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 3, InputHeight = 1, InputWidth = 20, Seed = 4,
                Layers =
                {
                    new Convolution1DLayerSettings { Filters = 4, KernelSize = 5, Stride = 2, Padding = 3, Dilation = 2, ActivationType = ActivationTypes.Identity }
                }
            });
            var layer = (ConvolutionLayer)((ConvolutionalNetwork)network).Layers[0];

            // (20 + 2 · 3 - 2 · 4 - 1) / 2 + 1 = 9 steps
            Assert.Equal(new Shape(4, 1, 9), layer.OutputShape);
            Assert.True(layer.IsOneDimensional);

            Quad[] input = Values(random, 60);
            Quad[] output = network.Propagate(input);
            for (int f = 0; f < 4; f++)
            {
                for (int t = 0; t < 9; t++)
                {
                    double sum = (float)layer.Biases.Values[f];
                    for (int c = 0; c < 3; c++)
                    {
                        for (int k = 0; k < 5; k++)
                        {
                            int at = (t * 2) - 3 + (k * 2);
                            if (at >= 0 && at < 20) sum += (float)input[(c * 20) + at] * (float)layer.Weights.Values[(((f * 3) + c) * 5) + k];
                        }
                    }

                    Assert.Equal(sum, (float)output[(f * 9) + t], 5);
                }
            }

            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
        }

        [Theory]
        [InlineData(PoolingType.Max, 3, 2, 1)]
        [InlineData(PoolingType.Average, 2, 0, 1)]
        public void Pooling1D_PoolsAlongTheSteps(PoolingType type, int size, int stride, int padding)
        {
            var random = new Random(5);
            var layer = new PoolingLayer(new Shape(2, 1, 9), type, new Pair(1, size), new Pair(1, stride == 0 ? size : stride), new Pair(0, padding));
            Quad[] input = Enumerable.Range(0, 18).Select(i => (Quad)((i * 0.07f) - 0.6f)).OrderBy(_ => random.Next()).ToArray();
            Quad[] output = layer.Propagate(input);

            int step = stride == 0 ? size : stride, steps = ((9 + (2 * padding) - size) / step) + 1;
            Assert.Equal(new Shape(2, 1, steps), layer.OutputShape);
            for (int c = 0; c < 2; c++)
            {
                for (int t = 0; t < steps; t++)
                {
                    float[] window = Enumerable.Range((t * step) - padding, size).Where(i => i >= 0 && i < 9).Select(i => (float)input[(c * 9) + i]).ToArray();
                    Assert.Equal(type == PoolingType.Max ? window.Max() : window.Average(), (float)output[(c * steps) + t], 5);
                }
            }

            ConvolutionalNetworkTests.AssertInputGradient(layer, random, distinct: true);
        }

        [Fact]
        public void Upsampling_MatchesPyTorch()
        {
            Quad[] input = { 1, 2, 3, 4 };

            Assert.Equal(new float[] { 1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4 },
                         new UpsamplingLayer(new Shape(1, 2, 2), 2, UpsamplingMode.Nearest).Propagate(input).Select(x => (float)x));

            // F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            Assert.Equal(new float[] { 1, 1.25f, 1.75f, 2, 1.5f, 1.75f, 2.25f, 2.5f, 2.5f, 2.75f, 3.25f, 3.5f, 3, 3.25f, 3.75f, 4 },
                         new UpsamplingLayer(new Shape(1, 2, 2), 2, UpsamplingMode.Bilinear).Propagate(input).Select(x => (float)x));

            // different factors per axis: rows doubled, columns tripled
            Assert.Equal(new Shape(2, 6, 12), new UpsamplingLayer(new Shape(2, 3, 4), new Pair(2, 3), UpsamplingMode.Bilinear).OutputShape);
        }

        [Theory]
        [InlineData(UpsamplingMode.Nearest)]
        [InlineData(UpsamplingMode.Bilinear)]
        public void Upsampling_GradientsMatchFiniteDifferences(UpsamplingMode mode)
        {
            ConvolutionalNetworkTests.AssertInputGradient(new UpsamplingLayer(new Shape(2, 3, 4), new Pair(2, 3), mode), new Random(6));
            ConvolutionalNetworkTests.AssertInputGradient(new UpsamplingLayer(new Shape(1, 1, 3), new Pair(3, 1), mode), new Random(7));
        }

        private static ConvolutionalNetworkSettings Image(bool softMax) => new ConvolutionalNetworkSettings
        {
            InputChannels = 4, InputHeight = 8, InputWidth = 8, OutputDimension = 3, OutputApplySoftMax = softMax,
            OptimizerType = OptimizerTypes.Adam, Seed = 8,
            Layers =
            {
                new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Padding = 2, Dilation = 2, Groups = 2, ActivationType = ActivationTypes.RELU },
                new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Stride = 2, Padding = 1, Groups = 8, UseBias = false, ActivationType = ActivationTypes.Identity },
                new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                new UpsamplingLayerSettings { Scale = 2, Mode = UpsamplingMode.Bilinear },
                new ConvolutionLayerSettings { Filters = 4, KernelSize = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                new UpsamplingLayerSettings { ScaleHeight = 1, ScaleWidth = 2, Mode = UpsamplingMode.Nearest },
                new PoolingLayerSettings { Size = 2 },
                new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
            }
        };

        private static ConvolutionalNetworkSettings Sequence() => new ConvolutionalNetworkSettings
        {
            InputChannels = 3, InputHeight = 1, InputWidth = 24, OutputDimension = 2, OptimizerType = OptimizerTypes.Adam, Seed = 9,
            Layers =
            {
                new Convolution1DLayerSettings { Filters = 6, KernelSize = 3, Padding = 2, Dilation = 2, ActivationType = ActivationTypes.RELU },
                new Pooling1DLayerSettings { Size = 3, Stride = 2, Padding = 1 },
                new Convolution1DLayerSettings { Filters = 6, KernelSize = 3, Groups = 6, Stride = 2, ActivationType = ActivationTypes.HyperbolicTangens },
                new Pooling1DLayerSettings { Type = PoolingType.Average, Size = 2 },
                new UpsamplingLayerSettings { ScaleHeight = 1, ScaleWidth = 2, Mode = UpsamplingMode.Bilinear },
                new GlobalAveragePoolingLayerSettings()
            }
        };

        public static TheoryData<int> Networks() => new TheoryData<int> { 0, 1, 2 };

        private static IConvolutionalNetwork Trained(int which)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(which == 2 ? Sequence() : Image(which == 1));
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            var random = new Random(10 + which);
            for (int i = 0; i < 4; i++)
            {
                network.Propagate(Values(random, network.InputChannels * network.InputHeight * network.InputWidth));
                network.Backpropagate(Values(random, network.OutputDimension));
            }

            network.Training = false;
            return network;
        }

        [Theory]
        [MemberData(nameof(Networks))]
        public void Network_SavesCompactsAndExports(int which)
        {
            IConvolutionalNetwork network = Trained(which);
            var random = new Random(20);
            Quad[][] inputs = Enumerable.Range(0, 3).Select(_ => Values(random, network.InputChannels * network.InputHeight * network.InputWidth)).ToArray();
            float[][] expected = inputs.Select(x => network.Propagate(x).Select(v => (float)v).ToArray()).ToArray();

            using (var stream = new MemoryStream())
            {
                NetworkSerializer.Save(network, stream, new SaveOptions { OptimizerState = true });
                stream.Position = 0;
                var loaded = (IConvolutionalNetwork)NetworkSerializer.Load(stream);
                for (int i = 0; i < inputs.Length; i++) Assert.Equal(expected[i], loaded.Propagate(inputs[i]).Select(x => (float)x));
                Assert.Equal(network.ParameterCount, loaded.ParameterCount);
            }

            foreach (WeightPrecision precision in new[] { WeightPrecision.Single, WeightPrecision.Half, WeightPrecision.Int8 })
            {
                ICompactNetwork compact = NetworkCompactor.Compact(network, new CompactOptions { Precision = precision });
                using var stream = new MemoryStream();
                CompactNetworkSerializer.Save(compact, stream);
                stream.Position = 0;
                ICompactNetwork loaded = CompactNetworkSerializer.Load(stream);

                double tolerance = precision == WeightPrecision.Single ? 1e-5 : precision == WeightPrecision.Half ? 5e-3 : 5e-2;
                foreach (ICompactNetwork candidate in new[] { compact, loaded })
                {
                    for (int i = 0; i < inputs.Length; i++)
                    {
                        float[] actual = candidate.Propagate(inputs[i]).Select(x => (float)x).ToArray();
                        Assert.True(expected[i].Zip(actual, (a, b) => Math.Abs(a - b)).Max() <= tolerance, $"{precision}: compact outputs differ");
                    }
                }
            }

            float[][] onnx = OnnxExportTests.Run(OnnxExporter.Export(network), inputs.Select(x => x.Select(v => (float)v).ToArray()).ToArray());
            for (int i = 0; i < inputs.Length; i++)
            {
                Assert.True(expected[i].Zip(onnx[i], (a, b) => Math.Abs(a - b)).Max() <= 1e-5, "ONNX outputs differ");
            }
        }

        [Fact]
        public void SequenceNetwork_HasTheShapesOfItsSettings()
        {
            var network = (ConvolutionalNetwork)NetworkFactory.BuildConvolutional(Sequence());

            // 24 steps; dilated kernel of 5 with 2 padding keeps 24; window 3, stride 2, padding 1 gives 12; depthwise kernel
            // 3 with stride 2 gives 5; average of 2 gives 2; upsampling doubles to 4; global average leaves the channels
            Assert.Equal(new[] { new Shape(6, 1, 24), new Shape(6, 1, 12), new Shape(6, 1, 5), new Shape(6, 1, 2), new Shape(6, 1, 4), new Shape(6, 1, 1) },
                         network.Layers.Take(6).Select(x => x.OutputShape));
        }

        [Fact]
        public void Network_TrainsInBatchesAsOneByOne()
        {
            IConvolutionalNetwork batched = NetworkFactory.BuildConvolutional(Sequence());
            IConvolutionalNetwork single = NetworkFactory.BuildConvolutional(Sequence());
            foreach (LearningRateOptimizer optimizer in batched.Optimizers.Concat(single.Optimizers)) optimizer.LearningRate = 0.01f;
            var random = new Random(11);
            Quad[] input = Values(random, 72), target = Values(random, 2);

            for (int i = 0; i < 3; i++)
            {
                batched.TrainBatch(new[] { input }, new[] { target });
                single.Propagate(input);
                single.Backpropagate(target);
            }

            Assert.Equal(single.Propagate(input).Select(x => (float)x), batched.Propagate(input).Select(x => (float)x));
        }
    }
}
