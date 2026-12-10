using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Saving transformers, recurrent networks, word2vec embeddings, tokenizers and language models with
    /// <see cref="ModelSerializer"/>, so that they train on after loading exactly as they would have
    /// </summary>
    public class ModelSerializerTests
    {
        private static TransformerSettings Transformer(OptimizerTypes optimizer = OptimizerTypes.Adam, float dropout = 0,
                                                       FeedForwardType feedForward = FeedForwardType.Matrix, int vocabulary = 5, bool? seed = true) => new TransformerSettings
        {
            InputDimension = (ushort)vocabulary,
            ModelDimension = 8,
            HeadsCount = 2,
            FeedForwardDimension = 12,
            LayersCount = 2,
            OutputDimension = (ushort)vocabulary,
            MaxSequenceLength = 8,
            UseCausalMask = true,
            OutputApplySoftMax = true,
            FeedForwardType = feedForward,
            ExpertsCount = 3,
            ExpertsPerToken = 2,
            OptimizerType = optimizer,
            Dropout = dropout,
            Seed = seed == true ? 3 : null
        };

        private static RecurrentNetworkSettings Recurrent(NeuronType cell) => new RecurrentNetworkSettings
        {
            InputDimension = 5,
            HiddenDimension = 6,
            LayersCount = 2,
            OutputDimension = 5,
            CellType = cell,
            OutputApplySoftMax = true,
            GradientClipping = 1,
            OptimizerType = OptimizerTypes.Adam,
            Seed = 4
        };

        private static T WithLearningRate<T>(T model, float rate)
        {
            IEnumerable<LearningRateOptimizer> optimizers = model switch
            {
                ISequenceNetwork sequence => sequence.Optimizers,
                IEmbeddingNetwork embeddings => embeddings.Optimizers,
                _ => throw new ArgumentException("No optimizers", nameof(model))
            };

            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
            return model;
        }

        private static Quad[][] OneHot(params int[] tokens) => tokens.Select(t => Enumerable.Range(0, 5).Select(i => (Quad)(i == t ? 1 : 0)).ToArray()).ToArray();

        private static readonly int[][] Sequences = { new[] { 0, 1, 2, 3, 4, 0 }, new[] { 4, 3, 2, 1 }, new[] { 1, 1, 2, 2, 3 }, new[] { 2, 4, 1, 3, 0, 2, 4 } };

        private static void Train(ISequenceNetwork network, int from, int steps, bool batch)
        {
            for (int step = from; step < from + steps; step++)
            {
                if (batch)
                {
                    network.TrainBatch(Sequences.Select(x => OneHot(x)).ToList(), Sequences.Select(x => OneHot(x.Skip(1).Append(x[0]).ToArray())).ToList(),
                                       new BatchOptions { ChunkSize = 1 });
                    continue;
                }

                int[] sequence = Sequences[step % Sequences.Length];
                network.Propagate(OneHot(sequence));
                network.Backpropagate(OneHot(sequence.Skip(1).Append(sequence[0]).ToArray()));
            }
        }

        private static int[] Bits(ISequenceNetwork network)
        {
            bool training = network is ITrainingMode mode && mode.Training;
            if (network is ITrainingMode inference) inference.Training = false;
            int[] bits = Sequences.SelectMany(x => network.Propagate(OneHot(x))).SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();
            if (network is ITrainingMode restore) restore.Training = training;
            return bits;
        }

        private static MemoryStream Saved(Action<Stream> save)
        {
            var stream = new MemoryStream();
            save(stream);
            stream.Position = 0;
            return stream;
        }

        private static void AssertResumes(ISequenceNetwork network, bool batch)
        {
            WithLearningRate(network, 0.02f);
            Train(network, 0, 6, batch);

            ISequenceNetwork resumed = ModelSerializer.LoadSequence(Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })));
            ISequenceNetwork fresh = ModelSerializer.LoadSequence(Saved(s => ModelSerializer.Save(network, s)));
            Assert.Equal(Bits(network), Bits(resumed));
            Assert.Equal(Bits(network), Bits(fresh));
            Assert.Equal(network.Optimizers.Select(x => (float)x.LearningRate), resumed.Optimizers.Select(x => (float)x.LearningRate));

            Train(network, 6, 6, batch);
            Train(resumed, 6, 6, batch);
            Train(fresh, 6, 6, batch);
            Assert.Equal(Bits(network), Bits(resumed));
            Assert.NotEqual(Bits(network), Bits(fresh));
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix, 0f, false)]
        [InlineData(FeedForwardType.Matrix, 0f, true)]
        [InlineData(FeedForwardType.Matrix, 0.2f, false)]
        [InlineData(FeedForwardType.MixtureOfExperts, 0.1f, false)]
        [InlineData(FeedForwardType.MixtureOfExperts, 0f, true)]
        public void Transformer_ResumesExactly(FeedForwardType feedForward, float dropout, bool batch) =>
            AssertResumes(NetworkFactory.BuildTransformer(Transformer(dropout: dropout, feedForward: feedForward)), batch);

        [Fact]
        public void UnseededTransformerWithDropout_ResumesExactly() =>
            AssertResumes(NetworkFactory.BuildTransformer(Transformer(dropout: 0.3f, seed: false)), false);

        [Theory]
        [InlineData(NeuronType.LSTM, false)]
        [InlineData(NeuronType.LSTMPeepHole, false)]
        [InlineData(NeuronType.GRU, true)]
        [InlineData(NeuronType.RNN, false)]
        public void RecurrentNetwork_ResumesExactly(NeuronType cell, bool batch) =>
            AssertResumes(NetworkFactory.BuildRecurrent(Recurrent(cell)), batch);

        [Fact]
        public void Transformer_KeepsItsTrainingMode()
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(Transformer(dropout: 0.2f));
            ((ITrainingMode)network).Training = false;

            var loaded = (ITrainingMode)ModelSerializer.LoadSequence(Saved(s => ModelSerializer.Save(network, s)));

            Assert.False(loaded.Training);
        }

        [Fact]
        public void NeuronFeedForwardTransformer_CannotBeSaved()
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(Transformer(feedForward: FeedForwardType.NeuronGraph));

            Assert.Throws<NotSupportedException>(() => ModelSerializer.Save(network, new MemoryStream()));
        }

        private static List<int[]> Corpus() => new List<int[]>
        {
            new[] { 0, 1, 2, 3, 0, 1, 2, 3 }, new[] { 4, 5, 6, 7, 4, 5, 6, 7 }, new[] { 1, 2, 3, 0, 1, 2 }, new[] { 5, 6, 7, 4, 5, 6 }
        };

        [Theory]
        [InlineData(Word2VecArchitecture.SkipGram, OptimizerTypes.Adam)]
        [InlineData(Word2VecArchitecture.ContinuousBagOfWords, OptimizerTypes.Normal)]
        public void Word2Vec_ResumesExactly(Word2VecArchitecture architecture, OptimizerTypes optimizer)
        {
            IEmbeddingNetwork network = WithLearningRate(NetworkFactory.BuildWord2Vec(new Word2VecSettings
            {
                VocabularySize = 8,
                EmbeddingDimension = 6,
                Architecture = architecture,
                WindowSize = 3,
                NegativeSamplesCount = 2,
                SubsamplingThreshold = 0.1f,
                OptimizerType = optimizer
            }), 0.05f);
            network.Train(Corpus());

            IEmbeddingNetwork resumed = ModelSerializer.LoadEmbeddings(Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })));
            Assert.Equal(Embeddings(network), Embeddings(resumed));

            // the dynamic windows, the subsampling and the negative samples go on with the same random numbers
            for (int epoch = 0; epoch < 3; epoch++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(network.Train(Corpus())), BitConverter.SingleToInt32Bits(resumed.Train(Corpus())));
            }

            Assert.Equal(Embeddings(network), Embeddings(resumed));
        }

        private static int[] Embeddings(IEmbeddingNetwork network) => network.Embeddings.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static readonly string[] Text =
        {
            "the cat sat on the mat", "the dog sat on the log", "a cat and a dog", "the mat and the log", "<eos> the end"
        };

        private static ITokenizer TrainedTokenizer()
        {
            ITokenizer tokenizer = NetworkFactory.BuildBpeTokenizer(new BpeTokenizerSettings { VocabularySize = 290, SpecialTokens = { "<bos>", "<eos>" } });
            tokenizer.Train(Enumerable.Repeat(Text, 5).SelectMany(x => x));
            return tokenizer;
        }

        [Fact]
        public void Tokenizer_LoadsWithTheSameVocabulary()
        {
            ITokenizer tokenizer = TrainedTokenizer();

            ITokenizer loaded = ModelSerializer.LoadTokenizer(Saved(s => ModelSerializer.Save(tokenizer, s)));

            Assert.Equal(tokenizer.VocabularySize, loaded.VocabularySize);
            Assert.True(tokenizer.VocabularySize > 258);
            Assert.Equal(tokenizer.SpecialTokens.OrderBy(x => x.Key), loaded.SpecialTokens.OrderBy(x => x.Key));
            foreach (string line in Text.Append("an unseen line, with punctuation!"))
            {
                Assert.Equal(tokenizer.Encode(line), loaded.Encode(line));
                Assert.Equal(line, loaded.Decode(loaded.Encode(line)));
            }
        }

        [Theory]
        [InlineData(false, false)]
        [InlineData(true, true)]
        public void LanguageModel_ResumesExactly(bool recurrent, bool embeddings)
        {
            ITokenizer tokenizer = TrainedTokenizer();
            int vocabulary = tokenizer.VocabularySize;
            IEmbeddingNetwork embedding = embeddings
                ? WithLearningRate(NetworkFactory.BuildWord2Vec(new Word2VecSettings { VocabularySize = vocabulary, EmbeddingDimension = 6, Seed = 2 }), 0.05f)
                : null;
            int inputs = embeddings ? 6 : vocabulary;
            ISequenceNetwork network = recurrent
                ? NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
                {
                    InputDimension = (ushort)inputs, HiddenDimension = 8, OutputDimension = (ushort)vocabulary, OutputApplySoftMax = true,
                    OptimizerType = OptimizerTypes.AmsGrad, Seed = 5
                })
                : NetworkFactory.BuildTransformer(new TransformerSettings
                {
                    InputDimension = (ushort)inputs, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, LayersCount = 1,
                    OutputDimension = (ushort)vocabulary, MaxSequenceLength = 8, UseCausalMask = true, OutputApplySoftMax = true,
                    OptimizerType = OptimizerTypes.Adam, Dropout = 0.1f, Seed = 5
                });
            WithLearningRate(network, 0.01f);
            ILanguageModel model = NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 6, ShuffleWindows = true }, tokenizer, network, embedding);
            List<int[]> corpus = Text.Select(tokenizer.Encode).ToList();
            model.Train(corpus);

            ILanguageModel resumed = ModelSerializer.LoadLanguageModel(Saved(s => ModelSerializer.Save(model, s, new SaveOptions { OptimizerState = true })));

            Assert.Equal(model.Tokenizer.Encode("the cat"), resumed.Tokenizer.Encode("the cat"));
            Assert.Equal(embeddings, resumed.Embeddings != null);
            for (int epoch = 0; epoch < 2; epoch++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(model.Train(corpus)), BitConverter.SingleToInt32Bits(resumed.Train(corpus)));
            }

            var generation = new GenerationSettings { MaxNewTokens = 6, Temperature = 1 };
            Assert.Equal(model.Generate("the", generation), resumed.Generate("the", generation));
            Assert.Equal(BitConverter.SingleToInt32Bits(model.Perplexity(corpus)), BitConverter.SingleToInt32Bits(resumed.Perplexity(corpus)));
        }

        [Fact]
        public void File_RoundTripsThroughAPath()
        {
            string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.{ModelSerializer.FileExtension}");
            try
            {
                ISequenceNetwork network = NetworkFactory.BuildRecurrent(Recurrent(NeuronType.GRU));
                ModelSerializer.Save(network, path);
                Assert.Equal(Bits(network), Bits(ModelSerializer.LoadSequence(path)));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [Fact]
        public void Load_RejectsOtherFilesAndKinds()
        {
            ISequenceNetwork network = NetworkFactory.BuildRecurrent(Recurrent(NeuronType.LSTM));
            byte[] file = Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })).ToArray();

            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadEmbeddings(new MemoryStream(file)));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(new MemoryStream(file[..^5])));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(new MemoryStream(new byte[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 })));

            // a header whose settings build a network of another size
            byte[] other = Saved(s => ModelSerializer.Save(NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 5, HiddenDimension = 7, LayersCount = 2, OutputDimension = 5, OptimizerType = OptimizerTypes.Adam
            }), s)).ToArray();
            int headerLength = BitConverter.ToInt32(other, 9);
            byte[] mixed = other[..(13 + headerLength)].Concat(file[(13 + BitConverter.ToInt32(file, 9))..]).ToArray();
            mixed[8] = 1;
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(new MemoryStream(mixed)));

            Assert.Throws<NotSupportedException>(() => ModelSerializer.Save(new LanguageModels.WordTokenizer(), new MemoryStream()));
        }
    }
}
