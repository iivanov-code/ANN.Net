using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Optimizers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Decoupled weight decay, AdamW and He initialization
    /// </summary>
    public class WeightDecayTests
    {
        [Theory]
        [InlineData(-0.01f)]
        [InlineData(float.NaN)]
        [InlineData(float.PositiveInfinity)]
        public void WeightDecay_MustBeANonNegativeNumber(float decay)
        {
            var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
            Assert.Throws<ArgumentOutOfRangeException>(() => optimizer.WeightDecay = decay);
        }

        [Fact]
        public void AdamW_IsAdamWithADefaultDecay()
        {
            var adamW = (LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.AdamW);

            Assert.Equal(AdamW.DefaultWeightDecay, adamW.WeightDecay);
            Assert.Equal(0, ((LearningRateOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam)).WeightDecay);
            Assert.Equal(AdamW.DefaultWeightDecay, new ArrayOptimizer(OptimizerTypes.AdamW, 3).WeightDecay);

            // without decay AdamW is Adam, step by step
            adamW.WeightDecay = 0;
            var adam = (IOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
            Quad a = 0.4f, b = 0.4f;
            foreach (float gradient in new[] { 0.3f, -1, 2, 0 })
            {
                a = adam.Calculate(gradient, a);
                b = ((IOptimizer)adamW).Calculate(gradient, b);
                Assert.Equal(BitConverter.SingleToInt32Bits(a), BitConverter.SingleToInt32Bits(b));
            }
        }

        [Theory]
        [MemberData(nameof(OptimizerTests.AllOptimizers), MemberType = typeof(OptimizerTests))]
        public void WeightDecay_ShrinksEveryValueWhenTheGradientIsZero(OptimizerTypes type)
        {
            var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            optimizer.LearningRate = 0.1f;
            optimizer.WeightDecay = 0.5f;
            var array = new ArrayOptimizer(type, 2) { LearningRate = 0.1f, WeightDecay = 0.5f };
            Quad weight = 2;
            Quad[] values = { 2, -2 };

            for (int step = 1; step <= 3; step++)
            {
                weight = ((IOptimizer)optimizer).Calculate(0, weight);
                array.Update(values, new Quad[2]);
                double expected = 2 * Math.Pow(0.95, step);

                // LAMB's decay goes through the trust ratio ‖w‖ / ‖λw‖ = 1 / λ of the tensor, so a tensor shrinks by the
                // learning rate of itself whatever the decay; one value takes the ratio 1
                double tensor = type == OptimizerTypes.Lamb ? 2 * Math.Pow(0.9, step) : expected;
                Assert.Equal(expected, (float)weight, 5);
                Assert.Equal(tensor, (float)values[0], 5);
                Assert.Equal(-tensor, (float)values[1], 5);
            }
        }

        [Fact]
        public void WeightDecay_SurvivesSaveAndLoadOfNeuronAndConvolutionalNetworks()
        {
            INetwork network = NetworkFactory.BuildFFN(new NetworkSettings
            {
                Seed = 1,
                IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = 2, HasBiasNeuron = true },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 1, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Normal }
            }, (RecurrentLayerSettings)null);
            foreach (LearningRateOptimizer optimizer in ((Network)network).Optimizers) optimizer.WeightDecay = 0.25f;

            INetwork loaded = SaveAndLoad(network);
            Assert.All(((Network)loaded).Optimizers, x => Assert.Equal(0.25f, x.WeightDecay));

            IConvolutionalNetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 4, InputWidth = 4, OutputDimension = 2, OptimizerType = OptimizerTypes.AdamW, Seed = 2,
                Layers = { new ConvolutionLayerSettings { Filters = 2, KernelSize = 3 } }
            });
            convolutional.Optimizers.First().WeightDecay = 0;
            var loadedConvolutional = (IConvolutionalNetwork)SaveAndLoad(convolutional);
            Assert.Equal(convolutional.Optimizers.Select(x => x.WeightDecay), loadedConvolutional.Optimizers.Select(x => x.WeightDecay));
            Assert.Equal(0, loadedConvolutional.Optimizers.First().WeightDecay);
            Assert.Equal(AdamW.DefaultWeightDecay, loadedConvolutional.Optimizers.Last().WeightDecay);
        }

        private static INetwork SaveAndLoad(INetwork network)
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            stream.Position = 0;
            return NetworkSerializer.Load(stream);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(6)]
        [InlineData(400)]
        public void HeWeight_IsUniformWithTheVarianceTwoOverFanIn(int fanIn)
        {
            using IDisposable seed = NetworkUtils.SeedRandom(3);
            double limit = Math.Sqrt(6.0 / fanIn);
            float[] weights = Enumerable.Range(0, 20000).Select(_ => (float)NetworkUtils.HeWeight(fanIn)).ToArray();

            Assert.All(weights, x => Assert.InRange(x, -limit, limit));
            double variance = weights.Select(x => (double)x * x).Average();
            Assert.InRange(variance * fanIn / 2, 0.95, 1.05);
            Assert.InRange(weights.Average() / limit, -0.02, 0.02);
        }

        [Fact]
        public void HeInitialization_BoundsTheWeightsOfEveryNetworkByTheirFanIn()
        {
            IConvolutionalNetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 5, InputWidth = 5, OutputDimension = 3, InitializationType = WeightInitType.He, Seed = 5,
                Layers = { new ConvolutionLayerSettings { Filters = 4, KernelSize = 3 } }
            });
            var layer = (Net.Convolutional.ConvolutionLayer)((Net.Convolutional.ConvolutionalNetwork)convolutional).Layers[0];
            double limit = Math.Sqrt(6.0 / (2 * 3 * 3));
            Assert.All(layer.Weights.Values, x => Assert.InRange((float)x, -limit, limit));
            Assert.Contains(layer.Weights.Values, x => Math.Abs((float)x) > limit * 0.8);

            ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, LayersCount = 1, OutputDimension = 2,
                MaxSequenceLength = 3, InitializationType = WeightInitType.He, Seed = 1
            });
            Assert.All(transformer.Propagate(new[] { new Quad[] { 1, 0, -1, 0.5f } })[0], x => Assert.True(float.IsFinite((float)x)));
        }
    }
}
