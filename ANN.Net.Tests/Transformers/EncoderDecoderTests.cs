using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Transformers;
using Xunit;

namespace ANN.Net.Tests.Transformers
{
    public class EncoderDecoderTests
    {
        private const int DIMENSION = 6;

        private static EncoderDecoderSettings Settings(FeedForwardType feedForward = FeedForwardType.Matrix,
                                                       float dropout = 0,
                                                       OptimizerTypes optimizer = OptimizerTypes.Normal,
                                                       bool softMax = false,
                                                       int layers = 2) => new EncoderDecoderSettings
        {
            SourceDimension = 5,
            DecoderInputDimension = 4,
            ModelDimension = DIMENSION,
            HeadsCount = 2,
            FeedForwardDimension = 8,
            EncoderLayersCount = (ushort)layers,
            DecoderLayersCount = (ushort)layers,
            OutputDimension = 3,
            MaxSourceLength = 7,
            MaxTargetLength = 6,
            OutputApplySoftMax = softMax,
            FeedForwardActivationType = ActivationTypes.HyperbolicTangens,
            FeedForwardType = feedForward,
            ExpertsCount = 3,
            ExpertsPerToken = 2,
            OptimizerType = optimizer,
            Dropout = dropout,
            Seed = 5
        };

        [Fact]
        public void CrossAttention_QueryAndMemoryGradientsMatchFiniteDifferences()
        {
            var random = new Random(3);
            var attention = new MultiHeadAttention(DIMENSION, 2, false, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
            Quad[][] queries = GradientChecker.RandomSequence(random, 3, DIMENSION);
            Quad[][] memory = GradientChecker.RandomSequence(random, 5, DIMENSION);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 3, DIMENSION);

            GradientChecker.AssertInputGradients(x => attention.Propagate(x, memory), g => attention.Backpropagate(g, out _), queries, upstream);
            GradientChecker.AssertInputGradients(x => attention.Propagate(queries, x),
                                                 g =>
                                                 {
                                                     attention.Backpropagate(g, out Quad[][] memoryGradients);
                                                     return memoryGradients;
                                                 },
                                                 memory,
                                                 upstream);
        }

        [Fact]
        public void SelfAttention_IsCrossAttentionOverItsOwnInputs()
        {
            var random = new Random(4);
            var attention = new MultiHeadAttention(DIMENSION, 3, true, OptimizerTypes.Normal, WeightInitType.Xavier, new List<LearningRateOptimizer>());
            Quad[][] inputs = GradientChecker.RandomSequence(random, 4, DIMENSION);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 4, DIMENSION);

            Quad[][] outputs = attention.Propagate(inputs);
            Quad[][] gradients = attention.Backpropagate(upstream);
            Assert.Equal(outputs, attention.Propagate(inputs, inputs));
            Quad[][] queryGradients = attention.Backpropagate(upstream, out Quad[][] memoryGradients);

            for (int t = 0; t < inputs.Length; t++)
            {
                for (int i = 0; i < DIMENSION; i++)
                {
                    GradientChecker.AssertClose(gradients[t][i], queryGradients[t][i] + memoryGradients[t][i], $"[{t}][{i}]");
                }
            }
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix)]
        [InlineData(FeedForwardType.MixtureOfExperts)]
        public void DecoderBlock_InputAndMemoryGradientsMatchFiniteDifferences(FeedForwardType feedForward)
        {
            var random = new Random(5);
            TransformerDecoderBlock block;
            using (ANN.Net.Utils.NetworkUtils.SeedRandom(5))
            {
                block = new TransformerDecoderBlock(DIMENSION, 2, 8, ActivationTypes.HyperbolicTangens, feedForward, OptimizerTypes.Normal,
                                                    WeightInitType.Xavier, new List<LearningRateOptimizer>(), 3, 2, 0, 0, null);
            }

            Quad[][] inputs = GradientChecker.RandomSequence(random, 4, DIMENSION);
            Quad[][] memory = GradientChecker.RandomSequence(random, 3, DIMENSION);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 4, DIMENSION);

            GradientChecker.AssertInputGradients(x => block.Propagate(x, memory), g => block.Backpropagate(g, out _), inputs, upstream);
            GradientChecker.AssertInputGradients(x => block.Propagate(inputs, x),
                                                 g =>
                                                 {
                                                     block.Backpropagate(g, out Quad[][] memoryGradients);
                                                     return memoryGradients;
                                                 },
                                                 memory,
                                                 upstream);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void Network_SourceAndDecoderInputGradientsMatchFiniteDifferences(int layers)
        {
            var random = new Random(6);
            var network = new EncoderDecoderNetwork(Settings(layers: layers));
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 4, 4);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 4, 3);

            GradientChecker.AssertInputGradients(x => network.Propagate(source, x), g => network.BackpropagateGradient(g, out _), decoderInputs, upstream);
            GradientChecker.AssertInputGradients(x => network.Propagate(x, decoderInputs),
                                                 g =>
                                                 {
                                                     network.BackpropagateGradient(g, out Quad[][] sourceGradients);
                                                     return sourceGradients;
                                                 },
                                                 source,
                                                 upstream);
        }

        [Fact]
        public void Decoder_DoesNotSeeLaterDecoderInputs()
        {
            var random = new Random(7);
            IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(Settings());
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 4, 4);

            Quad[][] before = network.Propagate(source, decoderInputs).Select(x => (Quad[])x.Clone()).ToArray();
            decoderInputs[3][0] += 1;
            Quad[][] after = network.Propagate(source, decoderInputs);

            for (int t = 0; t < 3; t++) Assert.Equal(before[t], after[t]);
            Assert.NotEqual(before[3], after[3]);

            // but every position sees the whole source
            source[4][0] += 1;
            Assert.NotEqual(after[0], network.Propagate(source, decoderInputs)[0]);
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix, 0f)]
        [InlineData(FeedForwardType.MixtureOfExperts, 0f)]
        [InlineData(FeedForwardType.Matrix, 0.3f)]
        public void DecodingSession_MatchesPropagation(FeedForwardType feedForward, float dropout)
        {
            var random = new Random(8);
            var network = (EncoderDecoderNetwork)NetworkFactory.BuildEncoderDecoder(Settings(feedForward, dropout, softMax: true));
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 6, 4);

            IDecodingSession session = network.BeginDecoding(source);
            Assert.True(network.Training);
            network.Training = false;
            Quad[][] expected = network.Propagate(source, decoderInputs);

            for (int t = 0; t < decoderInputs.Length; t++)
            {
                Quad[] output = session.Next(decoderInputs[t]);
                Assert.Equal(t + 1, session.Length);
                for (int i = 0; i < output.Length; i++) Assert.Equal((float)expected[t][i], (float)output[i], 6);
            }

            Assert.Equal(6, session.MaxLength);
            Assert.Throws<InvalidOperationException>(() => session.Next(decoderInputs[0]));
            Assert.Throws<ArgumentException>(() => network.BeginDecoding(source).Next(new Quad[3]));
        }

        [Fact]
        public void TrainBatch_OfOneSequence_TrainsLikePropagateAndBackpropagate()
        {
            var random = new Random(9);
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 4, 4);
            Quad[][] targets = GradientChecker.RandomSequence(random, 4, 3);

            IEncoderDecoderNetwork single = Trainable(NetworkFactory.BuildEncoderDecoder(Settings(optimizer: OptimizerTypes.Adam)));
            IEncoderDecoderNetwork batch = Trainable(NetworkFactory.BuildEncoderDecoder(Settings(optimizer: OptimizerTypes.Adam)));
            for (int step = 0; step < 3; step++)
            {
                single.Propagate(source, decoderInputs);
                Quad expected = single.Backpropagate(targets);
                Quad actual = batch.TrainBatch(new[] { source }, new[] { decoderInputs }, new[] { targets });
                Assert.Equal((float)expected, (float)actual);
            }

            Assert.Equal(Bits(single, source, decoderInputs), Bits(batch, source, decoderInputs));
        }

        [Fact]
        public void TrainBatch_DoesNotDependOnTheThreads()
        {
            var random = new Random(10);
            var sources = Enumerable.Range(0, 5).Select(_ => GradientChecker.RandomSequence(random, 4, 5)).ToList();
            var inputs = Enumerable.Range(0, 5).Select(_ => GradientChecker.RandomSequence(random, 3, 4)).ToList();
            var targets = Enumerable.Range(0, 5).Select(_ => GradientChecker.RandomSequence(random, 3, 3)).ToList();

            IEncoderDecoderNetwork one = Trainable(NetworkFactory.BuildEncoderDecoder(Settings(dropout: 0.2f, optimizer: OptimizerTypes.Adam)));
            IEncoderDecoderNetwork many = Trainable(NetworkFactory.BuildEncoderDecoder(Settings(dropout: 0.2f, optimizer: OptimizerTypes.Adam)));
            for (int step = 0; step < 3; step++)
            {
                Assert.Equal((float)one.TrainBatch(sources, inputs, targets, new BatchOptions { MaxDegreeOfParallelism = 1, ChunkSize = 1 }),
                             (float)many.TrainBatch(sources, inputs, targets, new BatchOptions { MaxDegreeOfParallelism = 4, ChunkSize = 1 }));
            }

            Assert.Equal(Bits(one, sources[0], inputs[0]), Bits(many, sources[0], inputs[0]));
        }

        [Fact]
        public void Network_LearnsToReverseSequences()
        {
            const int symbols = 4, length = 4, start = symbols;
            var settings = new EncoderDecoderSettings
            {
                SourceDimension = symbols,
                DecoderInputDimension = symbols + 1,
                ModelDimension = 16,
                HeadsCount = 2,
                FeedForwardDimension = 32,
                EncoderLayersCount = 1,
                DecoderLayersCount = 1,
                OutputDimension = symbols,
                MaxSourceLength = length,
                MaxTargetLength = length,
                OutputApplySoftMax = true,
                OptimizerType = OptimizerTypes.Adam,
                Seed = 1
            };
            IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(settings);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;

            var random = new Random(2);
            int[] Sample() => Enumerable.Range(0, length).Select(_ => random.Next(symbols)).ToArray();
            for (int step = 0; step < 300; step++)
            {
                var batch = Enumerable.Range(0, 8).Select(_ => Sample()).ToList();
                network.TrainBatch(batch.Select(x => OneHot(x, symbols)).ToList(),
                                   batch.Select(x => OneHot(new[] { start }.Concat(x.Reverse().Take(length - 1)).ToArray(), symbols + 1)).ToList(),
                                   batch.Select(x => OneHot(x.Reverse().ToArray(), symbols)).ToList());
            }

            // greedy decoding of sequences it has not necessarily seen, each output fed back as the next input
            int correct = 0, total = 0;
            for (int n = 0; n < 50; n++)
            {
                int[] source = Sample();
                IDecodingSession session = network.BeginDecoding(OneHot(source, symbols));
                int previous = start;
                for (int t = 0; t < length; t++)
                {
                    Quad[] output = session.Next(OneHot(new[] { previous }, symbols + 1)[0]);
                    previous = Array.IndexOf(output, output.Max());
                    correct += previous == source[length - 1 - t] ? 1 : 0;
                    total++;
                }
            }

            Assert.True(correct >= total * 0.9, $"{correct} of {total} symbols right");
        }

        [Theory]
        [InlineData(0f, false)]
        [InlineData(0.2f, true)]
        public void ModelSerializer_ResumesExactly(float dropout, bool optimizerState)
        {
            var random = new Random(11);
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 4, 4);
            Quad[][] targets = GradientChecker.RandomSequence(random, 4, 3);
            IEncoderDecoderNetwork network = Trainable(NetworkFactory.BuildEncoderDecoder(Settings(dropout: dropout, optimizer: OptimizerTypes.Adam)));
            void Train(IEncoderDecoderNetwork n)
            {
                for (int step = 0; step < 3; step++)
                {
                    n.Propagate(source, decoderInputs);
                    n.Backpropagate(targets);
                }
            }

            Train(network);
            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream, new SaveOptions { OptimizerState = optimizerState });
            stream.Position = 0;
            IEncoderDecoderNetwork loaded = ModelSerializer.LoadEncoderDecoder(stream);
            Assert.Equal(Bits(network, source, decoderInputs), Bits(loaded, source, decoderInputs));

            Train(network);
            Train(loaded);
            if (optimizerState)
            {
                Assert.Equal(Bits(network, source, decoderInputs), Bits(loaded, source, decoderInputs));
            }
            else
            {
                Assert.NotEqual(Bits(network, source, decoderInputs), Bits(loaded, source, decoderInputs));
            }

            stream.Position = 0;
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(stream));
        }

        [Fact]
        public void Propagate_RejectsInvalidSequences()
        {
            IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(Settings());
            var random = new Random(12);
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] decoderInputs = GradientChecker.RandomSequence(random, 4, 4);

            Assert.Throws<ArgumentException>(() => network.Propagate(GradientChecker.RandomSequence(random, 8, 5), decoderInputs));
            Assert.Throws<ArgumentException>(() => network.Propagate(source, GradientChecker.RandomSequence(random, 7, 4)));
            Assert.Throws<ArgumentException>(() => network.Propagate(Array.Empty<Quad[]>(), decoderInputs));
            Assert.Throws<ArgumentException>(() => network.Propagate(GradientChecker.RandomSequence(random, 3, 4), decoderInputs));
            Assert.Throws<ArgumentNullException>(() => network.Propagate(source, null));
            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(new Quad[4][]));

            network.Propagate(source, decoderInputs);
            Assert.Throws<ArgumentException>(() => network.Backpropagate(GradientChecker.RandomSequence(random, 3, 3)));
            Assert.Throws<ArgumentException>(() => network.Backpropagate(GradientChecker.RandomSequence(random, 4, 2)));
        }

        [Fact]
        public void Settings_AreValidated()
        {
            EncoderDecoderSettings Changed(Action<EncoderDecoderSettings> change)
            {
                EncoderDecoderSettings settings = Settings();
                change(settings);
                return settings;
            }

            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildEncoderDecoder(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.HeadsCount = 4)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.DecoderLayersCount = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.EncoderLayersCount = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.MaxTargetLength = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.DecoderInputDimension = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildEncoderDecoder(Changed(x => x.Dropout = 1)));
        }

        private static IEncoderDecoderNetwork Trainable(IEncoderDecoderNetwork network)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            return network;
        }

        private static int[] Bits(IEncoderDecoderNetwork network, Quad[][] source, Quad[][] decoderInputs)
        {
            var modal = (ITrainingMode)network;
            bool training = modal.Training;
            modal.Training = false;
            int[] bits = network.Propagate(source, decoderInputs).SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();
            modal.Training = training;
            return bits;
        }

        private static Quad[][] OneHot(int[] tokens, int size) =>
            tokens.Select(t => Enumerable.Range(0, size).Select(i => (Quad)(i == t ? 1 : 0)).ToArray()).ToArray();
    }
}
