using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tests.LanguageModels;
using Xunit;

namespace ANN.Net.Tests.Transformers
{
    public class DecodingTests
    {
        private static TransformerSettings Transformer(bool causal = true, FeedForwardType feedForward = FeedForwardType.Matrix, float dropout = 0,
                                                       int inputs = 5, int outputs = 4, bool softMax = false) => new TransformerSettings
        {
            InputDimension = (ushort)inputs,
            ModelDimension = 8,
            HeadsCount = 2,
            FeedForwardDimension = 12,
            LayersCount = 2,
            OutputDimension = (ushort)outputs,
            MaxSequenceLength = 7,
            UseCausalMask = causal,
            OutputApplySoftMax = softMax,
            FeedForwardType = feedForward,
            ExpertsCount = 3,
            ExpertsPerToken = 2,
            Dropout = dropout,
            Seed = 2
        };

        private static RecurrentNetworkSettings Recurrent(RecurrentDirection direction = RecurrentDirection.Forward, int inputs = 5, int outputs = 4,
                                                          bool softMax = false) => new RecurrentNetworkSettings
        {
            InputDimension = (ushort)inputs,
            HiddenDimension = 6,
            LayersCount = 2,
            OutputDimension = (ushort)outputs,
            CellType = NeuronType.LSTM,
            OutputApplySoftMax = softMax,
            Direction = direction,
            Seed = 3
        };

        private static void AssertSessionMatchesPropagation(ISequenceNetwork network, int length)
        {
            Quad[][] sequence = GradientChecker.RandomSequence(new Random(4), length, network.InputDimension);
            IDecodingSession session = ((IIncrementalDecoder)network).BeginDecoding();
            if (network is ITrainingMode modal) modal.Training = false;
            Quad[][] expected = network.Propagate(sequence);

            for (int t = 0; t < length; t++)
            {
                Quad[] output = session.Next(sequence[t]);
                Assert.Equal(t + 1, session.Length);
                for (int i = 0; i < output.Length; i++) Assert.Equal((float)expected[t][i], (float)output[i], 6);
            }
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix, 0f)]
        [InlineData(FeedForwardType.MixtureOfExperts, 0f)]
        [InlineData(FeedForwardType.Matrix, 0.3f)]
        public void Transformer_SessionMatchesPropagation(FeedForwardType feedForward, float dropout)
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(Transformer(feedForward: feedForward, dropout: dropout, softMax: true));
            AssertSessionMatchesPropagation(network, 7);
        }

        [Fact]
        public void Transformer_SessionStopsAtTheMaximumLength()
        {
            var network = (IIncrementalDecoder)NetworkFactory.BuildTransformer(Transformer());
            IDecodingSession session = network.BeginDecoding();
            Assert.Equal(7, session.MaxLength);
            for (int t = 0; t < 7; t++) session.Next(new Quad[5]);

            Assert.Throws<InvalidOperationException>(() => session.Next(new Quad[5]));
            Assert.Throws<ArgumentException>(() => network.BeginDecoding().Next(new Quad[4]));
            Assert.Throws<ArgumentNullException>(() => network.BeginDecoding().Next(null));
        }

        [Fact]
        public void Transformer_WithoutCausalMask_CannotDecodeIncrementally()
        {
            var network = (IIncrementalDecoder)NetworkFactory.BuildTransformer(Transformer(causal: false));
            Assert.False(network.CanDecodeIncrementally);
            Assert.Throws<InvalidOperationException>(() => network.BeginDecoding());
        }

        [Fact]
        public void Recurrent_SessionMatchesPropagationAndKeepsItsOwnState()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Recurrent(softMax: true));
            Quad[] first = network.Step(GradientChecker.RandomSequence(new Random(5), 1, 5)[0]);

            AssertSessionMatchesPropagation(network, 9);
            Assert.True(((IIncrementalDecoder)network).CanDecodeIncrementally);

            // the network's own state moved on only with Step
            network.ResetState();
            Assert.Equal(first, network.Step(GradientChecker.RandomSequence(new Random(5), 1, 5)[0]));
        }

        [Theory]
        [InlineData(RecurrentDirection.Backward)]
        [InlineData(RecurrentDirection.Both)]
        public void Recurrent_ReadingBackwards_CannotDecodeIncrementally(RecurrentDirection direction)
        {
            var network = (IIncrementalDecoder)NetworkFactory.BuildRecurrent(Recurrent(direction));
            Assert.False(network.CanDecodeIncrementally);
            Assert.Throws<InvalidOperationException>(() => network.BeginDecoding());
        }

        public static IEnumerable<object[]> LanguageModelNetworks() => new[]
        {
            new object[] { "transformer", 6 },
            new object[] { "transformer", 3 },
            new object[] { "moe", 4 },
            new object[] { "recurrent", 3 },
            new object[] { "noncausal", 4 }
        };

        [Theory]
        [MemberData(nameof(LanguageModelNetworks))]
        public void LanguageModel_GeneratesTheSameTokensWithTheCache(string kind, int contextLength)
        {
            var tokenizer = new WordTokenizer();
            int vocabulary = tokenizer.VocabularySize;
            ISequenceNetwork Network() => kind switch
            {
                "recurrent" => NetworkFactory.BuildRecurrent(Recurrent(inputs: vocabulary, outputs: vocabulary, softMax: true)),
                "moe" => NetworkFactory.BuildTransformer(Transformer(feedForward: FeedForwardType.MixtureOfExperts, inputs: vocabulary, outputs: vocabulary, softMax: true)),
                "noncausal" => NetworkFactory.BuildTransformer(Transformer(causal: false, inputs: vocabulary, outputs: vocabulary, softMax: true)),
                _ => NetworkFactory.BuildTransformer(Transformer(dropout: 0.2f, inputs: vocabulary, outputs: vocabulary, softMax: true))
            };

            int[] Generate(bool cache)
            {
                var settings = new LanguageModelSettings { ContextLength = (ushort)contextLength, EndToken = null, Seed = 6 };
                ILanguageModel model = NetworkFactory.BuildLanguageModel(settings, tokenizer, Network());
                return model.Generate(tokenizer.Encode("a b"), new GenerationSettings { MaxNewTokens = 12, Temperature = 1.5f, UseCache = cache });
            }

            int[] cached = Generate(true);
            Assert.Equal(12, cached.Length);
            Assert.Equal(Generate(false), cached);
        }
    }
}
