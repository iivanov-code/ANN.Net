using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Convolutional;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// The layers of 3-D convolutional networks: gradients against finite differences, values worked out by hand, the
    /// adjoint of the transposed convolution, and the 2-D layers they reduce to on images one frame deep
    /// </summary>
    public class Convolution3DTests
    {
        private static Quad[] Values(Random random, int count) => Enumerable.Range(0, count).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

        private static float[] Floats(IEnumerable<Quad> values) => values.Select(x => (float)x).ToArray();

        /// <summary>
        /// A 3-D convolution whose weights come from a seeded random source and whose biases are random too
        /// </summary>
        internal static ConvolutionLayer Convolution(Shape input, int filters, Triple kernel, Triple stride, Triple padding, Triple dilation, int groups,
                                                     ICollection<LearningRateOptimizer> optimizers, int seed, ActivationTypes activation = ActivationTypes.HyperbolicTangens)
        {
            ConvolutionLayer layer;
            using (NetworkUtils.SeedRandom(seed))
            {
                layer = new ConvolutionLayer(input, filters, kernel, stride, padding, dilation, groups, true, activation, OptimizerTypes.Normal, WeightInitType.Xavier,
                                             optimizers ?? new List<LearningRateOptimizer>());
            }

            Values(new Random(seed + 1), filters).CopyTo(layer.Biases.Values, 0);
            return layer;
        }

        private static TransposedConvolutionLayer Transposed(Shape input, int filters, Triple kernel, Triple stride, Triple padding, Triple outputPadding,
                                                             ICollection<LearningRateOptimizer> optimizers, int seed, ActivationTypes activation = ActivationTypes.HyperbolicTangens,
                                                             bool bias = true)
        {
            TransposedConvolutionLayer layer;
            using (NetworkUtils.SeedRandom(seed))
            {
                layer = new TransposedConvolutionLayer(input, filters, kernel, stride, padding, outputPadding, true, activation, OptimizerTypes.Normal,
                                                       WeightInitType.Xavier, optimizers ?? new List<LearningRateOptimizer>(), bias);
            }

            if (bias) Values(new Random(seed + 1), filters).CopyTo(layer.Biases.Values, 0);
            return layer;
        }

        private static readonly (Shape Input, int Filters, Triple Kernel, Triple Stride, Triple Padding, Triple Dilation, int Groups)[] ConvolutionCases =
        {
            (new Shape(2, 5, 4, 4), 3, new Triple(3, 1, 1), 1, new Triple(1, 0, 0), 1, 1),                                     // along the depth only
            (new Shape(2, 3, 5, 5), 2, new Triple(1, 3, 3), new Triple(1, 2, 1), new Triple(0, 1, 1), 1, 1),                   // within every frame
            (new Shape(3, 5, 4, 5), 2, new Triple(2, 3, 2), new Triple(2, 1, 2), new Triple(1, 1, 0), 1, 1),
            (new Shape(2, 6, 5, 5), 4, new Triple(3, 2, 3), 1, new Triple(2, 1, 2), new Triple(2, 1, 2), 1),                   // dilated
            (new Shape(4, 4, 4, 3), 4, 2, new Triple(2, 2, 1), new Triple(1, 0, 1), new Triple(1, 2, 1), 4),                   // depthwise
            (new Shape(4, 3, 4, 4), 6, 3, new Triple(1, 1, 2), 1, 1, 2),                                                       // grouped
            (new Shape(1, 2, 3, 3), 2, new Triple(3, 1, 1), new Triple(2, 1, 1), new Triple(2, 0, 0), 1, 1)                    // a frame that only meets padding
        };

        public static TheoryData<int> ConvolutionCaseIndexes() => new TheoryData<int>(Enumerable.Range(0, ConvolutionCases.Length));

        [Theory]
        [MemberData(nameof(ConvolutionCaseIndexes))]
        public void Convolution_GradientsMatchFiniteDifferences(int index)
        {
            var c = ConvolutionCases[index];
            var random = new Random(100 + index);
            var optimizers = new List<LearningRateOptimizer>();
            ConvolutionLayer layer = Convolution(c.Input, c.Filters, c.Kernel, c.Stride, c.Padding, c.Dilation, c.Groups, optimizers, 10 + index);

            Assert.Equal(c.Filters * c.Input.Channels / c.Groups * c.Kernel.Volume, layer.Weights.Values.Length);

            // the gradient buffers are kept from one sample to the next, so every check runs twice
            for (int step = 0; step < 2; step++)
            {
                foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = 0;
                ConvolutionalNetworkTests.AssertInputGradient(layer, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights, optimizers, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases, optimizers, random);
            }
        }

        private static readonly (Shape Input, int Filters, Triple Kernel, Triple Stride, Triple Padding, Triple OutputPadding)[] TransposedCases =
        {
            (new Shape(2, 3, 2, 3), 3, new Triple(3, 1, 2), new Triple(2, 1, 2), new Triple(1, 0, 0), new Triple(1, 0, 1)),
            (new Shape(1, 2, 2, 2), 2, 2, 2, 0, 0),
            (new Shape(2, 2, 3, 3), 2, new Triple(1, 3, 3), new Triple(1, 2, 2), new Triple(0, 1, 1), new Triple(0, 1, 0)),
            (new Shape(3, 3, 3, 2), 1, new Triple(3, 2, 2), 1, new Triple(1, 1, 0), 0)
        };

        public static TheoryData<int> TransposedCaseIndexes() => new TheoryData<int>(Enumerable.Range(0, TransposedCases.Length));

        [Theory]
        [MemberData(nameof(TransposedCaseIndexes))]
        public void TransposedConvolution_GradientsMatchFiniteDifferences(int index)
        {
            var c = TransposedCases[index];
            var random = new Random(200 + index);
            var optimizers = new List<LearningRateOptimizer>();
            TransposedConvolutionLayer layer = Transposed(c.Input, c.Filters, c.Kernel, c.Stride, c.Padding, c.OutputPadding, optimizers, 20 + index);

            for (int step = 0; step < 2; step++)
            {
                foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = 0;
                ConvolutionalNetworkTests.AssertInputGradient(layer, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights, optimizers, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases, optimizers, random);
            }
        }

        [Fact]
        public void TransposedConvolution_HasTheOutputShapeOfConvTranspose3d()
        {
            // (input - 1) · stride - 2 · padding + kernel + output padding along every axis
            TransposedConvolutionLayer layer = Transposed(new Shape(2, 3, 2, 3), 3, new Triple(3, 1, 2), new Triple(2, 1, 2), new Triple(1, 0, 0), new Triple(1, 0, 1), null, 1);
            Assert.Equal(new Shape(3, 6, 2, 7), layer.OutputShape);
        }

        private static readonly (PoolingType Type, Shape Input, Triple Size, Triple Stride, Triple Padding)[] PoolingCases =
        {
            (PoolingType.Max, new Shape(2, 4, 5, 4), 2, 2, 0),
            (PoolingType.Max, new Shape(1, 5, 4, 5), new Triple(3, 1, 2), new Triple(1, 1, 2), new Triple(1, 0, 1)),
            (PoolingType.Average, new Shape(2, 4, 5, 5), new Triple(2, 3, 3), new Triple(1, 2, 2), new Triple(1, 1, 1)),
            (PoolingType.Average, new Shape(2, 5, 3, 4), new Triple(3, 2, 1), new Triple(2, 1, 1), new Triple(1, 1, 0))
        };

        public static TheoryData<int> PoolingCaseIndexes() => new TheoryData<int>(Enumerable.Range(0, PoolingCases.Length));

        [Theory]
        [MemberData(nameof(PoolingCaseIndexes))]
        public void Pooling_GradientsMatchFiniteDifferences(int index)
        {
            var c = PoolingCases[index];
            var layer = new PoolingLayer(c.Input, c.Type, c.Size, c.Stride, c.Padding, true);

            // max pooling has a kink where two values of a window are equal, so its inputs are kept apart
            ConvolutionalNetworkTests.AssertInputGradient(layer, new Random(300 + index), distinct: c.Type == PoolingType.Max);
        }

        [Theory]
        [InlineData(UpsamplingMode.Nearest, 2, 1, 2)]
        [InlineData(UpsamplingMode.Trilinear, 2, 2, 1)]
        [InlineData(UpsamplingMode.Trilinear, 1, 3, 2)]
        [InlineData(UpsamplingMode.Trilinear, 3, 1, 1)]
        public void Upsampling_GradientsMatchFiniteDifferences(UpsamplingMode mode, int depth, int height, int width)
        {
            var layer = new UpsamplingLayer(new Shape(2, 3, 2, 3), new Triple(depth, height, width), mode, true);
            Assert.Equal(new Shape(2, 3 * depth, 2 * height, 3 * width), layer.OutputShape);
            ConvolutionalNetworkTests.AssertInputGradient(layer, new Random(depth * 100 + height * 10 + width));
        }

        [Fact]
        public void TrilinearUpsampling_InterpolatesBetweenFrames()
        {
            // one value per frame: 0 and 1. Output frames sit at input positions -0.25, 0.25, 0.75 and 1.25, clamped to the input
            var layer = new UpsamplingLayer(new Shape(1, 2, 1, 1), new Triple(2, 1, 1), UpsamplingMode.Trilinear, true);
            Assert.Equal(new[] { 0f, 0.25f, 0.75f, 1f }, Floats(layer.Propagate(new Quad[] { 0, 1 })));

            var nearest = new UpsamplingLayer(new Shape(1, 2, 1, 2), new Triple(2, 1, 1), UpsamplingMode.Nearest, true);
            Assert.Equal(new[] { 1f, 2f, 1f, 2f, 3f, 4f, 3f, 4f }, Floats(nearest.Propagate(new Quad[] { 1, 2, 3, 4 })));
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void BatchNormalization_OfAVolume_MatchesFiniteDifferences(bool training)
        {
            var optimizers = new List<LearningRateOptimizer>();
            var layer = new BatchNormalizationLayer(new Shape(2, 3, 2, 3), ActivationTypes.HyperbolicTangens, 0.1f, 1e-5f, new NetworkMode { Training = training },
                                                    OptimizerTypes.Normal, optimizers);
            var random = new Random(training ? 1 : 2);
            Values(random, 2).CopyTo(layer.Gamma.Values, 0);
            Values(random, 2).CopyTo(layer.Beta.Values, 0);

            ConvolutionalNetworkTests.AssertInputGradient(layer, random);
            ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Gamma, optimizers, random);
        }

        [Fact]
        public void BatchNormalization_NormalizesEveryChannelOverAllItsFrames()
        {
            var layer = new BatchNormalizationLayer(new Shape(2, 3, 2, 2), ActivationTypes.Identity, 0.1f, 1e-5f, new NetworkMode(), OptimizerTypes.Normal,
                                                    new List<LearningRateOptimizer>());
            var random = new Random(4);

            // the second channel grows from frame to frame, so statistics of one frame would not normalize it
            Quad[] input = Enumerable.Range(0, 24).Select(i => (Quad)(i < 12 ? random.NextDouble() : (i - 12) * 3 + random.NextDouble())).ToArray();
            float[] output = Floats(layer.Propagate(input));

            for (int c = 0; c < 2; c++)
            {
                double[] channel = output.Skip(c * 12).Take(12).Select(x => (double)x).ToArray();
                double mean = channel.Average();
                Assert.Equal(0, mean, 4);
                Assert.Equal(1, channel.Select(x => (x - mean) * (x - mean)).Average(), 3);
            }
        }

        [Fact]
        public void GlobalAveragePooling_AveragesAllFrames()
        {
            var layer = new GlobalAveragePoolingLayer(new Shape(2, 2, 1, 2));
            Assert.Equal(new Shape(2, 1, 1), layer.OutputShape);
            Assert.Equal(new[] { 2.5f, 10f }, Floats(layer.Propagate(new Quad[] { 1, 2, 3, 4, 10, 10, 10, 10 })));
            ConvolutionalNetworkTests.AssertInputGradient(layer, new Random(5));
        }

        [Fact]
        public void Convolution_KnownValues()
        {
            // frames of 2 x 2 values 1 to 12; the kernel 2 x 1 x 1 is (2, -1) with bias 0.5 and one zero frame of padding
            // on both sides: output frame z is 2 · input(z - 1) - input(z) + 0.5
            Quad[] input = Enumerable.Range(1, 12).Select(i => (Quad)i).ToArray();
            ConvolutionLayer layer = Convolution(new Shape(1, 3, 2, 2), 1, new Triple(2, 1, 1), 1, new Triple(1, 0, 0), 1, 1, null, 1, ActivationTypes.Identity);
            layer.Weights.Values[0] = 2;
            layer.Weights.Values[1] = -1;
            layer.Biases.Values[0] = 0.5f;

            Assert.Equal(new Shape(1, 4, 2, 2), layer.OutputShape);
            Assert.Equal(new[] { -0.5f, -1.5f, -2.5f, -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 18.5f, 20.5f, 22.5f, 24.5f },
                         Floats(layer.Propagate(input)));

            // with stride 2 along the depth only the frames 0 and 2 remain
            ConvolutionLayer strided = Convolution(new Shape(1, 3, 2, 2), 1, new Triple(2, 1, 1), new Triple(2, 1, 1), new Triple(1, 0, 0), 1, 1, null, 1, ActivationTypes.Identity);
            layer.Weights.Values.CopyTo(strided.Weights.Values, 0);
            strided.Biases.Values[0] = 0.5f;
            Assert.Equal(new[] { -0.5f, -1.5f, -2.5f, -3.5f, 1.5f, 2.5f, 3.5f, 4.5f }, Floats(strided.Propagate(input)));
        }

        [Fact]
        public void Convolution_KnownValues_TellRowsFromColumns()
        {
            // one frame of rows (1, 2, 3) and (4, 5, 6); the weights (1, 10) down the rows, then along the columns
            Quad[] input = { 1, 2, 3, 4, 5, 6 };
            ConvolutionLayer rows = Convolution(new Shape(1, 1, 2, 3), 1, new Triple(1, 2, 1), 1, 0, 1, 1, null, 1, ActivationTypes.Identity);
            ConvolutionLayer columns = Convolution(new Shape(1, 1, 2, 3), 1, new Triple(1, 1, 2), 1, 0, 1, 1, null, 1, ActivationTypes.Identity);
            foreach (ConvolutionLayer layer in new[] { rows, columns })
            {
                layer.Weights.Values[0] = 1;
                layer.Weights.Values[1] = 10;
                layer.Biases.Values[0] = 0;
            }

            Assert.Equal(new[] { 41f, 52f, 63f }, Floats(rows.Propagate(input)));
            Assert.Equal(new[] { 21f, 32f, 54f, 65f }, Floats(columns.Propagate(input)));

            // frames 1 to 4 of one value, kernel 3 deep with dilation 2 reads frames z and z + 2
            ConvolutionLayer dilated = Convolution(new Shape(1, 4, 1, 1), 1, new Triple(2, 1, 1), 1, 0, new Triple(2, 1, 1), 1, null, 1, ActivationTypes.Identity);
            dilated.Weights.Values[0] = 1;
            dilated.Weights.Values[1] = 100;
            dilated.Biases.Values[0] = 0;
            Assert.Equal(new[] { 301f, 402f }, Floats(dilated.Propagate(new Quad[] { 1, 2, 3, 4 })));
        }

        [Fact]
        public void GroupedConvolution_ReadsOnlyTheChannelsOfItsGroup()
        {
            // two groups of one channel: the first filter sees channel 0 (all 1), the second channel 1 (all 2)
            ConvolutionLayer layer = Convolution(new Shape(2, 2, 1, 1), 2, new Triple(2, 1, 1), 1, 0, 1, 2, null, 1, ActivationTypes.Identity);
            Array.Fill(layer.Weights.Values, (Quad)1);
            Array.Clear(layer.Biases.Values);
            Assert.Equal(new[] { 2f, 4f }, Floats(layer.Propagate(new Quad[] { 1, 1, 2, 2 })));
        }

        [Fact]
        public void Pooling_KnownValues()
        {
            Quad[] input = Enumerable.Range(1, 8).Select(i => (Quad)i).ToArray();

            // windows 2 x 2 x 2 with one frame of padding: the frames -1 and 0, 0 and 1, 1 and 2; padding never counts
            var average = new PoolingLayer(new Shape(1, 2, 2, 2), PoolingType.Average, 2, 1, new Triple(1, 0, 0), true);
            var max = new PoolingLayer(new Shape(1, 2, 2, 2), PoolingType.Max, 2, 1, new Triple(1, 0, 0), true);
            Assert.Equal(new[] { 2.5f, 4.5f, 6.5f }, Floats(average.Propagate(input)));
            Assert.Equal(new[] { 4f, 8f, 8f }, Floats(max.Propagate(input)));

            // padding along the columns only: windows of columns -1 and 0, then 1 and 2
            var columns = new PoolingLayer(new Shape(1, 1, 1, 3), PoolingType.Average, new Triple(1, 1, 2), new Triple(1, 1, 2), new Triple(0, 0, 1), true);
            Assert.Equal(new[] { 3f, 1.5f }, Floats(columns.Propagate(new Quad[] { 3, 1, 2 })));

            // strided along the depth only
            var frames = new PoolingLayer(new Shape(1, 4, 1, 2), PoolingType.Max, new Triple(1, 1, 2), new Triple(2, 1, 1), 0, true);
            Assert.Equal(new[] { 2f, 6f }, Floats(frames.Propagate(new Quad[] { 1, 2, 3, 4, 5, 6, 7, 8 })));
        }

        public static TheoryData<int> AdjointCases() => new TheoryData<int> { 0, 1, 2, 3 };

        [Theory]
        [MemberData(nameof(AdjointCases))]
        public void TransposedConvolution_IsTheAdjointOfTheConvolution(int index)
        {
            // <conv(x), y> = <x, convT(y)> for the same weights, kernel, stride and padding; the output padding gives
            // convT the input size of the convolution
            (Shape input, Triple kernel, Triple stride, Triple padding) = index switch
            {
                0 => (new Shape(2, 5, 4, 6), new Triple(3, 1, 2), new Triple(2, 1, 2), new Triple(1, 0, 1)),
                1 => (new Shape(1, 4, 5, 5), new Triple(1, 3, 3), new Triple(1, 2, 2), new Triple(0, 1, 1)),
                2 => (new Shape(3, 6, 3, 4), new Triple(2, 2, 3), new Triple(3, 1, 1), new Triple(1, 0, 2)),
                _ => (new Shape(2, 3, 3, 3), (Triple)2, (Triple)2, (Triple)0)
            };

            var random = new Random(400 + index);
            ConvolutionLayer convolution = Convolution(input, 3, kernel, stride, padding, 1, 1, null, 40 + index, ActivationTypes.Identity);
            Array.Clear(convolution.Biases.Values);
            Shape output = convolution.OutputShape;
            var outputPadding = new Triple((input.Depth + (2 * padding.Depth) - kernel.Depth) % stride.Depth,
                                           (input.Height + (2 * padding.Height) - kernel.Height) % stride.Height,
                                           (input.Width + (2 * padding.Width) - kernel.Width) % stride.Width);
            TransposedConvolutionLayer transposed = Transposed(output, input.Channels, kernel, stride, padding, outputPadding, null, 1, ActivationTypes.Identity, bias: false);
            Assert.Equal(input, transposed.OutputShape);

            // [filter, channel, kernel] of the convolution is [input channel, filter, kernel] of the transposed convolution
            convolution.Weights.Values.CopyTo(transposed.Weights.Values, 0);

            Quad[] x = Values(random, input.Size), y = Values(random, output.Size);
            double[] left = convolution.Propagate(x).Zip(y, (a, b) => (double)(float)a * (float)b).ToArray();
            double[] right = transposed.Propagate(y).Zip(x, (a, b) => (double)(float)a * (float)b).ToArray();
            double magnitude = left.Sum(Math.Abs) + right.Sum(Math.Abs);
            Assert.True(Math.Abs(left.Sum() - right.Sum()) <= 1e-5 * magnitude, $"<conv x, y> = {left.Sum()} but <x, convT y> = {right.Sum()}");
        }

        [Fact]
        public void KernelOneFrameDeep_OnAnImage_IsThe2DConvolution()
        {
            var random = new Random(6);
            var optimizers3D = new List<LearningRateOptimizer>();
            var optimizers2D = new List<LearningRateOptimizer>();
            var image = new Shape(4, 7, 6);
            ConvolutionLayer volume = Convolution(image, 6, new Triple(1, 3, 2), new Triple(1, 2, 1), new Triple(0, 1, 1), new Triple(1, 1, 2), 2, optimizers3D, 7);
            var plane = new ConvolutionLayer(image, 6, 3, 2, new Pair(2, 1), new Pair(1, 1), ActivationTypes.HyperbolicTangens, OptimizerTypes.Normal, WeightInitType.Xavier,
                                             optimizers2D, true, new Pair(1, 2), 2);
            volume.Weights.Values.CopyTo(plane.Weights.Values, 0);
            volume.Biases.Values.CopyTo(plane.Biases.Values, 0);
            foreach (LearningRateOptimizer optimizer in optimizers3D.Concat(optimizers2D)) optimizer.LearningRate = 0.1f;

            Assert.Equal(plane.OutputShape, volume.OutputShape);
            for (int step = 0; step < 2; step++)
            {
                Quad[] input = Values(random, image.Size), gradient = Values(random, plane.OutputShape.Size);
                Assert.Equal(Floats(plane.Propagate(input)), Floats(volume.Propagate(input)));
                Assert.Equal(Floats(plane.Backpropagate(gradient)), Floats(volume.Backpropagate(gradient)));
                Assert.Equal(Floats(plane.Weights.Values), Floats(volume.Weights.Values));
            }

            var pooled2D = new PoolingLayer(image, PoolingType.Average, new Pair(3, 2), new Pair(2, 1), new Pair(1, 0));
            var pooled3D = new PoolingLayer(image, PoolingType.Average, new Triple(1, 3, 2), new Triple(1, 2, 1), new Triple(0, 1, 0), true);
            Quad[] values = Values(random, image.Size);
            Assert.Equal(Floats(pooled2D.Propagate(values)), Floats(pooled3D.Propagate(values)));
        }
    }
}
