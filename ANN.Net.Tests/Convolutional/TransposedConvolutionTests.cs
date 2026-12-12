using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
using ANN.Net.Convolutional;
using ANN.Net.IdentityGenerators;
using ANN.Net.Onnx;
using ANN.Net.Tests.Networks;
using Xunit;

namespace ANN.Net.Tests.Convolutional
{
    /// <summary>
    /// Transposed convolutions, reshape layers and convolutional networks without a dense output layer, which together
    /// make image decoders
    /// </summary>
    public class TransposedConvolutionTests
    {
        private static TransposedConvolutionLayer Layer(Shape input, int filters, int kernel, int stride, int padding, int outputPadding = 0,
                                                        ActivationTypes activation = ActivationTypes.Identity, bool bias = true,
                                                        ICollection<LearningRateOptimizer> optimizers = null)
        {
            return new TransposedConvolutionLayer(input, filters, kernel, kernel, stride, padding, outputPadding, activation, OptimizerTypes.Normal,
                                                  WeightInitType.Xavier, optimizers ?? new List<LearningRateOptimizer>(), bias);
        }

        private static Quad[] Values(Random random, int count) => Enumerable.Range(0, count).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

        [Fact]
        public void StrideOne_AddsTheOverlappingKernels()
        {
            TransposedConvolutionLayer layer = Layer(new Shape(1, 2, 2), 1, 2, 1, 0, bias: false);
            Array.Fill(layer.Weights.Values, (Quad)1);

            Quad[] output = layer.Propagate(new Quad[] { 1, 2, 3, 4 });

            Assert.Equal(new Shape(1, 3, 3), layer.OutputShape);
            Assert.Equal(new[] { 1f, 3, 2, 4, 10, 6, 3, 7, 4 }, output.Select(x => (float)x));
        }

        [Fact]
        public void StrideTwo_PlacesOneScaledKernelPerInput_AndPaddingCutsTheBorder()
        {
            TransposedConvolutionLayer layer = Layer(new Shape(1, 2, 2), 1, 2, 2, 0);
            new Quad[] { 1, 2, 3, 4 }.CopyTo(layer.Weights.Values, 0);
            layer.Biases.Values[0] = 0.5f;

            Quad[] output = layer.Propagate(new Quad[] { 1, 2, 3, 4 });

            Assert.Equal(new[] { 1f, 2, 2, 4, 3, 4, 6, 8, 3, 6, 4, 8, 9, 12, 12, 16 }.Select(x => x + 0.5f), output.Select(x => (float)x));

            TransposedConvolutionLayer padded = Layer(new Shape(1, 2, 2), 1, 2, 2, 1, bias: false);
            new Quad[] { 1, 2, 3, 4 }.CopyTo(padded.Weights.Values, 0);
            Assert.Equal(new Shape(1, 2, 2), padded.OutputShape);
            Assert.Equal(new[] { 4f, 6, 6, 4 }, padded.Propagate(new Quad[] { 1, 2, 3, 4 }).Select(x => (float)x));
        }

        [Theory]
        [InlineData(4, 4, 1, 0, 0, 7)]   // (4 - 1) + 4
        [InlineData(4, 4, 1, 1, 0, 5)]   // padding takes a row and a column from every side
        [InlineData(4, 4, 2, 1, 0, 8)]   // doubles
        [InlineData(3, 3, 2, 1, 1, 6)]   // output padding reaches the even size
        [InlineData(1, 4, 1, 0, 0, 4)]   // 1 x 1 to the kernel
        [InlineData(5, 3, 3, 2, 2, 13)]
        public void OutputSize_FollowsPyTorch(int input, int kernel, int stride, int padding, int outputPadding, int expected)
        {
            TransposedConvolutionLayer layer = Layer(new Shape(2, input, input), 3, kernel, stride, padding, outputPadding);
            Assert.Equal(new Shape(3, expected, expected), layer.OutputShape);
        }

        public static TheoryData<int, int, int, int, int> AdjointCases() => new TheoryData<int, int, int, int, int>
        {
            // size, kernel, stride, padding, channels
            { 5, 3, 1, 0, 1 },
            { 6, 3, 1, 1, 2 },
            { 7, 3, 2, 1, 3 },
            { 8, 4, 2, 1, 2 },
            { 6, 2, 2, 0, 2 },
            { 8, 3, 2, 1, 1 },
        };

        /// <summary>
        /// With the weights of a convolution, the transposed convolution is its adjoint: ⟨conv(x), y⟩ = ⟨x, convᵀ(y)⟩
        /// </summary>
        [Theory]
        [MemberData(nameof(AdjointCases))]
        public void TransposedConvolution_IsTheAdjointOfAConvolutionWithTheSameWeights(int size, int kernel, int stride, int padding, int channels)
        {
            var random = new Random((size * 1000) + (kernel * 100) + (stride * 10) + padding);
            var convolution = new ConvolutionLayer(new Shape(channels, size, size), 3, kernel, kernel, stride, padding, ActivationTypes.Identity,
                                                   OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>(), useBias: false);
            Shape small = convolution.OutputShape;
            int outputPadding = size - (((small.Height - 1) * stride) - (2 * padding) + kernel);
            TransposedConvolutionLayer transposed = Layer(small, channels, kernel, stride, padding, outputPadding, bias: false);
            // seeded weights: the initializer draws from a random source of its own
            Values(random, convolution.Weights.Values.Length).CopyTo(convolution.Weights.Values, 0);
            convolution.Weights.Values.CopyTo(transposed.Weights.Values, 0);
            Assert.Equal(convolution.InputShape, transposed.OutputShape);

            Quad[] x = Values(random, convolution.InputShape.Size), y = Values(random, small.Size);
            Quad[] convolved = convolution.Propagate(x), transposedY = transposed.Propagate(y);
            double left = convolved.Zip(y, (a, b) => (double)a * b).Sum();
            double right = x.Zip(transposedY, (a, b) => (double)a * b).Sum();

            // the sums are of float products, so their rounding grows with the size of the terms
            double scale = convolved.Zip(y, (a, b) => Math.Abs((double)a * b)).Sum() + x.Zip(transposedY, (a, b) => Math.Abs((double)a * b)).Sum();
            Assert.True(Math.Abs(left - right) <= 1e-5 * Math.Max(1, scale), $"<conv(x), y> = {left}, <x, conv^T(y)> = {right}");
        }

        [Theory]
        [InlineData(3, 1, 0, 0, 1)]
        [InlineData(3, 2, 1, 1, 2)]
        [InlineData(4, 2, 1, 0, 3)]
        [InlineData(2, 3, 0, 2, 2)]
        [InlineData(5, 1, 3, 0, 1)]   // the first kernel row and column never reach the 1 x 2 output
        public void Gradients_MatchFiniteDifferences(int kernel, int stride, int padding, int outputPadding, int channels)
        {
            var random = new Random((kernel * 100) + (stride * 10) + padding);
            var optimizers = new List<LearningRateOptimizer>();
            TransposedConvolutionLayer layer = Layer(new Shape(channels, 3, 4), 2, kernel, stride, padding, outputPadding, ActivationTypes.HyperbolicTangens,
                                                     optimizers: optimizers);

            // several steps, since the layer keeps its gradient arrays between samples
            for (int step = 0; step < 2; step++)
            {
                foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = 0;
                ConvolutionalNetworkTests.AssertInputGradient(layer, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Weights, optimizers, random);
                ConvolutionalNetworkTests.AssertParameterGradients(layer, layer.Biases, optimizers, random);
            }
        }

        /// <summary>
        /// A decoder from 2 latent values to an 8 x 8 image: dense, reshape to 8 x 2 x 2, two transposed convolutions
        /// that double the size
        /// </summary>
        private static ConvolutionalNetworkSettings Decoder(int seed = 1, OptimizerTypes optimizer = OptimizerTypes.Adam) => new ConvolutionalNetworkSettings
        {
            InputChannels = 2,
            InputHeight = 1,
            InputWidth = 1,
            Layers =
            {
                new DenseLayerSettings { NeuronsCount = 32, ActivationType = ActivationTypes.RELU },
                new ReshapeLayerSettings(8, 2, 2),
                new TransposedConvolutionLayerSettings { Filters = 4, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.RELU },
                new TransposedConvolutionLayerSettings { Filters = 1, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.Sigmoid },
            },
            OutputDimension = 0,
            OptimizerType = optimizer,
            Seed = seed,
        };

        /// <summary>
        /// 8 x 8 images: a horizontal bar of two rows or a vertical bar of two columns
        /// </summary>
        private static Quad[] Bar(bool horizontal, int position)
        {
            var image = new Quad[64];
            for (int i = 0; i < 8; i++)
            {
                for (int j = position; j < position + 2; j++) image[horizontal ? (j * 8) + i : (i * 8) + j] = 1;
            }

            return image;
        }

        [Fact]
        public void Decoder_HasNoOutputLayer_AndGivesTheImage()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Decoder());

            Assert.Equal(64, network.OutputDimension);
            Assert.Equal(64, network.OutputSize);
            Assert.Equal(64, network.Propagate(0.5f, -0.5f).Length);
            // dense 2·32 + 32, transposed 8·4·16 + 4, transposed 4·1·16 + 1
            Assert.Equal(96 + 516 + 65, network.ParameterCount);
        }

        [Fact]
        public void Decoder_LearnsImagesFromLatentCodes()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Decoder());
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            var codes = new (Quad[] Code, Quad[] Image)[]
            {
                (new Quad[] { 1, 1 }, Bar(true, 1)),
                (new Quad[] { 1, -1 }, Bar(true, 5)),
                (new Quad[] { -1, 1 }, Bar(false, 1)),
                (new Quad[] { -1, -1 }, Bar(false, 5)),
            };

            for (int epoch = 0; epoch < 300; epoch++)
            {
                foreach ((Quad[] code, Quad[] image) in codes)
                {
                    network.Propagate(code);
                    network.Backpropagate(image);
                }
            }

            double error = codes.Average(x => network.Propagate(x.Code).Zip(x.Image, (a, b) => ((double)a - b) * ((double)a - b)).Average());
            Assert.True(error < 0.005, $"Mean squared error {error}");
        }

        [Fact]
        public void Decoder_InputGradientsMatchFiniteDifferences()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Decoder(optimizer: OptimizerTypes.Normal));
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0;
            var random = new Random(3);
            Quad[] input = { 0.7f, -0.4f };
            Quad[] upstream = Values(random, 64);

            network.Propagate(input);
            Quad[] analytic = network.BackpropagateGradient(upstream);
            for (int i = 0; i < input.Length; i++)
            {
                const float step = 1e-3f;
                Quad[] plus = (Quad[])input.Clone(), minus = (Quad[])input.Clone();
                plus[i] += step;
                minus[i] -= step;
                double numeric = (network.Propagate(plus).Zip(upstream, (a, b) => (double)a * b).Sum()
                                  - network.Propagate(minus).Zip(upstream, (a, b) => (double)a * b).Sum()) / (2 * step);
                Assert.Equal(numeric, analytic[i], 3);
            }
        }

        [Fact]
        public void TrainBatch_DoesNotDependOnTheNumberOfThreads()
        {
            Quad[][] inputs = Enumerable.Range(0, 12).Select(i => new Quad[] { (Quad)Math.Sin(i), (Quad)Math.Cos(i) }).ToArray();
            Quad[][] targets = Enumerable.Range(0, 12).Select(i => Bar(i % 2 == 0, i % 6)).ToArray();

            Quad[] Trained(int threads)
            {
                IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Decoder());
                for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets, new BatchOptions { MaxDegreeOfParallelism = threads, ChunkSize = 2 });
                return network.Propagate(0.3f, 0.2f);
            }

            Assert.Equal(Trained(1).Select(x => (float)x), Trained(4).Select(x => (float)x));
        }

        [Fact]
        public void Decoder_SavesCompactsAndExports()
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(Decoder());
            network.Propagate(0.2f, 0.9f);
            network.Backpropagate(Bar(true, 3));
            Quad[] input = { 0.4f, -0.8f };
            float[] expected = network.Propagate(input).Select(x => (float)x).ToArray();

            using (var stream = new MemoryStream())
            {
                ((ANNetwork)network).Save(stream);
                stream.Position = 0;
                var loaded = Assert.IsAssignableFrom<IConvolutionalNetwork>(ANNetwork.Load(stream));
                Assert.Equal(expected, loaded.Propagate(input).Select(x => (float)x));
                Assert.Equal(64, loaded.OutputDimension);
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
                    float[] actual = candidate.Propagate(input).Select(x => (float)x).ToArray();
                    Assert.True(expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max() <= tolerance, $"{precision}: compact outputs differ");
                }
            }

            float[] onnx = OnnxExportTests.Run(OnnxExporter.Export(network), new[] { input.Select(x => (float)x).ToArray() })[0];
            Assert.Equal(64, onnx.Length);
            Assert.True(expected.Zip(onnx, (a, b) => Math.Abs(a - b)).Max() <= 1e-5, "ONNX outputs differ");
        }

        [Fact]
        public void TransposedConvolution_AfterConvolutions_WithAnOutputLayer_Works()
        {
            // an hourglass: convolution down, transposed convolution up, then a dense output layer
            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 6, InputWidth = 6,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, Stride = 2, Padding = 1 },
                    new TransposedConvolutionLayerSettings { Filters = 1, KernelSize = 3, Stride = 2, Padding = 1, OutputPadding = 1, UseBias = false },
                },
                OutputDimension = 3,
                Seed = 2,
            };
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(settings);
            Quad[] input = Values(new Random(1), 36);

            Assert.Equal(3, network.Propagate(input).Length);
            float[] onnx = OnnxExportTests.Run(OnnxExporter.Export(network), new[] { input.Select(x => (float)x).ToArray() })[0];
            Assert.True(network.Propagate(input).Zip(onnx, (a, b) => Math.Abs((float)a - b)).Max() <= 1e-5f);

            using var stream = new MemoryStream();
            ((ANNetwork)network).Save(stream);
            stream.Position = 0;
            var loaded = (IConvolutionalNetwork)ANNetwork.Load(stream);
            Assert.Equal(network.Propagate(input).Select(x => (float)x), loaded.Propagate(input).Select(x => (float)x));

            float[] compact = NetworkCompactor.Compact(network).Propagate(input).Select(x => (float)x).ToArray();
            Assert.True(network.Propagate(input).Zip(compact, (a, b) => Math.Abs((float)a - b)).Max() <= 1e-5f);
        }

        [Fact]
        public void InvalidLayers_AreRejected()
        {
            ConvolutionalNetworkSettings Network(params ConvolutionalLayerSettings[] layers) => new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 4, InputWidth = 4, OutputDimension = 0, Layers = layers.ToList()
            };

            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network(new TransposedConvolutionLayerSettings { Stride = 2, OutputPadding = 2 })));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network(new TransposedConvolutionLayerSettings { KernelSize = 2, Padding = 2 })));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network(new TransposedConvolutionLayerSettings { Filters = 0 })));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network(
                new DenseLayerSettings { NeuronsCount = 8 }, new TransposedConvolutionLayerSettings())));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network(
                new DenseLayerSettings { NeuronsCount = 8 }, new ReshapeLayerSettings(2, 2, 3))));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(Network()));
            Assert.ThrowsAny<ArgumentException>(() => NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputHeight = 2, InputWidth = 2, OutputDimension = -1 }));

            // a reshape lets image layers follow a dense layer again
            NetworkFactory.BuildConvolutional(Network(new DenseLayerSettings { NeuronsCount = 8 }, new ReshapeLayerSettings(2, 2, 2),
                                                      new ConvolutionLayerSettings { KernelSize = 2 }));
        }

        [Fact]
        public void VariationalAutoencoder_WithAConvolutionalEncoderAndDecoder_LearnsTheImages()
        {
            IConvolutionalNetwork encoder = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 8, InputWidth = 8,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 4, Stride = 2, Padding = 1 },
                    new ConvolutionLayerSettings { Filters = 8, KernelSize = 4, Stride = 2, Padding = 1 },
                },
                OutputDimension = 4,
                OptimizerType = OptimizerTypes.Adam,
                Seed = 3,
            });
            IConvolutionalNetwork decoder = NetworkFactory.BuildConvolutional(Decoder(seed: 4));
            IVariationalAutoencoder vae = NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = encoder, Decoder = decoder, Beta = 0.1f, Seed = 5
            });
            foreach (LearningRateOptimizer optimizer in vae.Optimizers) optimizer.LearningRate = 0.005f;

            Quad[][] images = Enumerable.Range(0, 7).SelectMany(p => new[] { Bar(true, p), Bar(false, p) }).ToArray();
            double Error() => images.Average(x => vae.Reconstruct(x).Zip(x, (a, b) => ((double)a - b) * ((double)a - b)).Average());
            double before = Error();

            var random = new Random(6);
            for (int epoch = 0; epoch < 400; epoch++)
            {
                foreach (Quad[] image in images.OrderBy(_ => random.Next())) vae.Train(image);
            }

            double after = Error();
            Assert.True(after < 0.005 && after < before / 20, $"Reconstruction error {after}, before training {before}");
        }
    }
}
