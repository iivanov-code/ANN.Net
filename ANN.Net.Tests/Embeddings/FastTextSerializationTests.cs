using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using Xunit;

namespace ANN.Net.Tests.Embeddings
{
    /// <summary>
    /// fastText networks in the model files of <see cref="ModelSerializer"/> and in the word vector text format
    /// </summary>
    public class FastTextSerializationTests
    {
        private static readonly string[] Vocabulary = { "abcab", "bcabc", "mnomn", "nomno", "xyzxy", "yzxyz", "ijkij", "jkijk" };

        private static readonly string[] OutOfVocabulary = { "abcabc", "nomnom", "yzx", "q", "unrelated" };

        private static FastTextSettings Settings(int maxN = 5, int? seed = 7, OptimizerTypes optimizer = OptimizerTypes.Adam) => new FastTextSettings
        {
            EmbeddingDimension = 6,
            Architecture = Word2VecArchitecture.SkipGram,
            WindowSize = 2,
            UseDynamicWindow = true,
            NegativeSamplesCount = 3,
            SubsamplingThreshold = 0.05f,
            MinN = 3,
            MaxN = (ushort)maxN,
            BucketCount = maxN == 0 ? 0 : 300,
            Seed = seed,
            OptimizerType = optimizer
        };

        private static IFastTextNetwork Build(FastTextSettings settings, int lookahead = 0)
        {
            IFastTextNetwork network = NetworkFactory.BuildFastText(settings, Vocabulary);
            foreach (LearningRateOptimizer optimizer in network.Optimizers)
            {
                optimizer.LearningRate = 0.02f;
                optimizer.LookaheadSteps = lookahead;
            }

            return network;
        }

        private static List<string[]> Corpus(int seed = 11)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, 30).Select(s => Enumerable.Range(0, 7).Select(_ => Vocabulary[(s % 2 * 4) + random.Next(4)]).ToArray()).ToList();
        }

        private static int[] Bits(IEnumerable<Quad> values) => values.Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static int[] Vectors(IFastTextNetwork network, IEnumerable<string> words) => Bits(words.SelectMany(network.GetWordVector));

        private static MemoryStream Saved(Action<Stream> save)
        {
            var stream = new MemoryStream();
            save(stream);
            stream.Position = 0;
            return stream;
        }

        [Theory]
        [InlineData(5, 0)]
        [InlineData(0, 0)]
        [InlineData(5, 3)]
        public void FastText_RoundTripsAndContinuesTrainingExactly(int maxN, int lookahead)
        {
            IFastTextNetwork network = Build(Settings(maxN), lookahead);
            List<string[]> corpus = Corpus();
            network.Train(corpus);

            IFastTextNetwork loaded = ModelSerializer.LoadFastText(Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })));
            Assert.Equal(network.Words, loaded.Words);
            Assert.Equal(network.BucketCount, loaded.BucketCount);
            Assert.Equal(network.EmbeddingDimension, loaded.EmbeddingDimension);
            Assert.Equal(Vocabulary.Select(network.GetSubwords), Vocabulary.Select(loaded.GetSubwords));
            Assert.Equal(Vectors(network, Vocabulary), Vectors(loaded, Vocabulary));
            Assert.Equal(Vectors(network, OutOfVocabulary), Vectors(loaded, OutOfVocabulary));
            Assert.Equal(Bits(network.Embeddings.SelectMany(x => x)), Bits(loaded.Embeddings.SelectMany(x => x)));
            Assert.Equal(network.Optimizers.Select(x => (float)x.LearningRate), loaded.Optimizers.Select(x => (float)x.LearningRate));

            // the windows, subsampling and negative samples go on with the same random numbers, the optimizers with their state
            for (int epoch = 0; epoch < 2; epoch++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(network.Train(corpus)), BitConverter.SingleToInt32Bits(loaded.Train(corpus)));
            }

            Assert.Equal(Vectors(network, Vocabulary.Concat(OutOfVocabulary)), Vectors(loaded, Vocabulary.Concat(OutOfVocabulary)));
        }

        [Fact]
        public void FastText_WithoutOptimizerStateStartsTheOptimizersAfresh()
        {
            IFastTextNetwork network = Build(Settings());
            List<string[]> corpus = Corpus();
            network.Train(corpus);

            IFastTextNetwork fresh = ModelSerializer.LoadFastText(Saved(s => ModelSerializer.Save(network, s)));
            Assert.Equal(Vectors(network, OutOfVocabulary), Vectors(fresh, OutOfVocabulary));
            network.Train(corpus);
            fresh.Train(corpus);
            Assert.NotEqual(Vectors(network, Vocabulary), Vectors(fresh, Vocabulary));
        }

        [Fact]
        public void FastText_UnseededLoadsWithItsRandomNumbersAndKeepsTheSettingsItWasBuiltWith()
        {
            FastTextSettings settings = Settings(seed: null);
            IFastTextNetwork network = Build(settings);
            List<string[]> corpus = Corpus(3);
            network.Train(corpus);

            // n-grams and optimizers stay as built whatever the settings say later
            settings.MaxN = 0;
            settings.OptimizerType = OptimizerTypes.Normal;

            string directory = Path.Combine(Path.GetTempPath(), "ann-fasttext-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(directory);
            try
            {
                string path = Path.Combine(directory, "fasttext." + ModelSerializer.FileExtension);
                ModelSerializer.Save(network, path, new SaveOptions { OptimizerState = true });
                IFastTextNetwork loaded = ModelSerializer.LoadFastText(path);
                Assert.IsAssignableFrom<IFastTextNetwork>(ModelSerializer.LoadEmbeddings(path));
                Assert.Equal(network.BucketCount, loaded.BucketCount);
                Assert.Equal(Vectors(network, OutOfVocabulary), Vectors(loaded, OutOfVocabulary));
                Assert.Equal(BitConverter.SingleToInt32Bits(network.Train(corpus)), BitConverter.SingleToInt32Bits(loaded.Train(corpus)));
            }
            finally
            {
                Directory.Delete(directory, recursive: true);
            }
        }

        /// <summary>
        /// The JSON header of a model file, changed, with the binary part after it
        /// </summary>
        private static MemoryStream WithHeader(MemoryStream file, Func<string, string> change)
        {
            byte[] bytes = file.ToArray();
            int length = BitConverter.ToInt32(bytes, 9);
            string header = change(Encoding.UTF8.GetString(bytes, 13, length));
            byte[] changed = Encoding.UTF8.GetBytes(header);
            var result = new MemoryStream();
            result.Write(bytes, 0, 9);
            result.Write(BitConverter.GetBytes(changed.Length));
            result.Write(changed);
            result.Write(bytes, 13 + length, bytes.Length - 13 - length);
            result.Position = 0;
            return result;
        }

        [Fact]
        public void FastText_RejectsInvalidFiles()
        {
            IFastTextNetwork network = Build(Settings());
            MemoryStream file = Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true }));
            Assert.Equal(file.ToArray(), WithHeader(file, x => x).ToArray());

            // a fastText network is not a sequence network
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadSequence(new MemoryStream(file.ToArray())));

            // cut short
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(new MemoryStream(file.ToArray().Take((int)file.Length - 10).ToArray())));

            // other numbers of buckets or words than rows
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"bucketCount\": 300", "\"bucketCount\": 299", StringComparison.Ordinal))));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"jkijk\"", "\"jkijk\", \"extra\"", StringComparison.Ordinal))));

            // no vocabulary, a word twice, no random numbers
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"words\"", "\"unknown\"", StringComparison.Ordinal))));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"jkijk\"", "\"ijkij\"", StringComparison.Ordinal))));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"random\"", "\"unknown\"", StringComparison.Ordinal))));

            // invalid settings and JSON
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Replace("\"embeddingDimension\": 6", "\"embeddingDimension\": 0", StringComparison.Ordinal))));
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadFastText(WithHeader(file, x => x.Substring(0, x.Length / 2))));
        }

        [Fact]
        public void WordVectors_AreWrittenInTheTextFormatAndLoadBackExactly()
        {
            IFastTextNetwork network = Build(Settings());
            network.Train(Corpus());

            MemoryStream file = Saved(s => ModelSerializer.SaveWordVectors(network, s));
            string[] lines = Encoding.UTF8.GetString(file.ToArray()).Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal("8 6", lines[0]);
            Assert.Equal(Vocabulary, lines.Skip(1).Select(x => x.Split(' ')[0]));
            Assert.All(lines.Skip(1), x => Assert.Equal(7, x.Split(' ').Length));

            // without subwords every word has exactly its vector, other words none
            IFastTextNetwork loaded = ModelSerializer.LoadWordVectors(new MemoryStream(file.ToArray()));
            Assert.Equal(Vocabulary, loaded.Words);
            Assert.Equal(0, loaded.BucketCount);
            Assert.Equal(Vectors(network, Vocabulary), Vectors(loaded, Vocabulary));
            Assert.All(OutOfVocabulary, x => Assert.All(loaded.GetWordVector(x), v => Assert.Equal(0f, (float)v)));

            // with subwords the vectors start the word rows, which can be trained on
            IFastTextNetwork pretrained = ModelSerializer.LoadWordVectors(new MemoryStream(file.ToArray()), Settings());
            Assert.Equal(300, pretrained.BucketCount);
            Assert.Contains(pretrained.GetWordVector("abcabc"), v => (float)v != 0);
            foreach (LearningRateOptimizer optimizer in pretrained.Optimizers) optimizer.LearningRate = 0.02f;
            Assert.True(float.IsFinite(pretrained.Train(Corpus())));
        }

        [Fact]
        public void WordVectors_ReadTheReferenceFormatWithTrailingSpacesAndCarriageReturns()
        {
            const string text = "2 3\r\nhello 0.5 -1 2.25 \r\nworld 1e-3 0 -0.125\r\n";
            IFastTextNetwork network = ModelSerializer.LoadWordVectors(new MemoryStream(Encoding.UTF8.GetBytes(text)));
            Assert.Equal(new[] { "hello", "world" }, network.Words);
            Assert.Equal(new[] { 0.5f, -1, 2.25f }, network.GetWordVector("hello").Select(x => (float)x));
            Assert.Equal(new[] { 1e-3f, 0, -0.125f }, network.GetWordVector("world").Select(x => (float)x));
        }

        [Theory]
        [InlineData("")]
        [InlineData("2\na 1\nb 2\n")]
        [InlineData("2 x\na 1\nb 2\n")]
        [InlineData("2 0\na\nb\n")]
        [InlineData("2 2\na 1 2\nb 3\n")]
        [InlineData("2 2\na 1 2\nb 3 four\n")]
        [InlineData("2 2\na 1 2\nb 3 NaN\n")]
        [InlineData("3 2\na 1 2\nb 3 4\n")]
        [InlineData("2 2\na 1 2\nb 3 4\nc 5 6\n")]
        [InlineData("2 2\na 1 2\na 3 4\n")]
        [InlineData("1 2\na 1 2\n")]
        public void WordVectors_RejectInvalidFiles(string text)
        {
            Assert.Throws<InvalidDataException>(() => ModelSerializer.LoadWordVectors(new MemoryStream(Encoding.UTF8.GetBytes(text))));
        }
    }
}
