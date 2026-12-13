using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using Xunit;

namespace ANN.Net.Tests.Embeddings
{
    public class FastTextNetworkTests
    {
        private const int BUCKET_COUNT = 5000;
        private const int DIMENSION = 8;

        /// <summary>
        /// Two context clusters of four words each. Inside a cluster two words are spelled with the same letters and
        /// two with other letters, and no letters are shared between the clusters, so the words of a cluster share
        /// contexts but only some of them share n-grams
        /// </summary>
        private static readonly string[][] Clusters =
        {
            new[] { "abcab", "bcabc", "mnomn", "nomno" },
            new[] { "xyzxy", "yzxyz", "ijkij", "jkijk" }
        };

        private static readonly string[] Vocabulary = Clusters.SelectMany(cluster => cluster).ToArray();

        private static FastTextSettings CreateSettings(Word2VecArchitecture architecture = Word2VecArchitecture.SkipGram, int seed = 7)
        {
            return new FastTextSettings
            {
                EmbeddingDimension = DIMENSION,
                Architecture = architecture,
                WindowSize = 2,
                UseDynamicWindow = false,
                NegativeSamplesCount = 3,
                SubsamplingThreshold = 0,
                MinN = 3,
                MaxN = 6,
                BucketCount = BUCKET_COUNT,
                Seed = seed,
                OptimizerType = OptimizerTypes.Normal
            };
        }

        private static IFastTextNetwork CreateNetwork(FastTextSettings settings, float learningRate, IEnumerable<string> vocabulary = null)
        {
            IFastTextNetwork network = NetworkFactory.BuildFastText(settings, vocabulary ?? Vocabulary);
            foreach (LearningRateOptimizer optimizer in network.Optimizers)
            {
                optimizer.LearningRate = learningRate;
            }

            return network;
        }

        /// <summary>
        /// Every sentence stays inside one cluster, so the words of a cluster only ever see each other as context
        /// </summary>
        private static List<string[]> ClusterCorpus(int sentencesPerCluster = 60, int sentenceLength = 8, int seed = 11)
        {
            Random random = new Random(seed);
            List<string[]> corpus = new List<string[]>();
            foreach (string[] cluster in Clusters)
            {
                for (int s = 0; s < sentencesPerCluster; s++)
                {
                    string[] sentence = new string[sentenceLength];
                    for (int w = 0; w < sentenceLength; w++)
                    {
                        sentence[w] = cluster[random.Next(cluster.Length)];
                    }

                    corpus.Add(sentence);
                }
            }

            return corpus;
        }

        private static IFastTextNetwork Trained(Word2VecArchitecture architecture = Word2VecArchitecture.SkipGram, int epochs = 15)
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(architecture), 0.05f);
            List<string[]> corpus = ClusterCorpus();
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                network.Train(corpus);
            }

            return network;
        }

        private static int ClusterOf(string word)
        {
            return Array.FindIndex(Clusters, cluster => cluster.Contains(word));
        }

        private static float[] Floats(Quad[] values)
        {
            return values.Select(v => (float)v).ToArray();
        }

        [Fact]
        public void Build_RegistersOneOptimizerPerRow()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            // input rows for the words and the buckets, output rows for the words
            Assert.Equal(2 * Vocabulary.Length + BUCKET_COUNT, network.Optimizers.Count);
            Assert.Equal(Vocabulary.Length, network.VocabularySize);
            Assert.Equal(BUCKET_COUNT, network.BucketCount);
            Assert.Equal(Vocabulary, network.Words);
        }

        [Fact]
        public void Propagate_FreshNetwork_ScoresAreOneHalf()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            // output rows start at zero, so every logit is zero
            Quad[] scores = network.Propagate(new[] { 0, 1 }, new[] { 2, 3, 4 });

            Assert.Equal(3, scores.Length);
            Assert.All(scores, score => Assert.Equal(0.5f, (float)score, 5));
            Assert.Same(scores, network.Values);
        }

        [Fact]
        public void Backpropagate_SameSampleRepeatedly_LossDecreases()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0.05f);
            int[] inputs = { 0 };
            int[] outputs = { 1, 5, 6 };
            Quad[] targets = { 1, 0, 0 };

            network.Propagate(inputs, outputs);
            Quad firstLoss = network.Backpropagate(targets);
            Assert.Equal(3, network.Errors.Length);

            Quad lastLoss = firstLoss;
            for (int i = 0; i < 300; i++)
            {
                network.Propagate(inputs, outputs);
                lastLoss = network.Backpropagate(targets);
            }

            Assert.True(lastLoss < firstLoss, $"Loss went from {firstLoss} to {lastLoss}");
            Assert.True(network.Values[0] > 0.9f, $"Context score {network.Values[0]} is too low");
            Assert.True(network.Values[1] < 0.1f, $"Noise score {network.Values[1]} is too high");
        }

        [Fact]
        public void Backpropagate_WithZeroLearningRate_DoesNotChangeEmbeddings()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);
            Quad[] before = network.GetEmbedding(0);
            Quad[] unknownBefore = network.GetWordVector("abcabc");

            network.Propagate(new[] { 0 }, new[] { 1, 2 });
            network.Backpropagate(new Quad[] { 1, 0 });

            Assert.Equal(Floats(before), Floats(network.GetEmbedding(0)));
            Assert.Equal(Floats(unknownBefore), Floats(network.GetWordVector("abcabc")));
        }

        [Fact]
        public void Backpropagate_TrainsTheNgramRowsOfTheInputWord()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0.05f);
            // "abcabc" is not in the vocabulary, but shares n-grams with "abcab"
            Quad[] unknownBefore = network.GetWordVector("abcabc");
            Quad[] unrelatedBefore = network.GetWordVector("qrsqr");

            for (int i = 0; i < 20; i++)
            {
                network.Propagate(new[] { network.GetToken("abcab") }, new[] { 1, 5 });
                network.Backpropagate(new Quad[] { 1, 0 });
            }

            Assert.NotEqual(Floats(unknownBefore), Floats(network.GetWordVector("abcabc")));
            Assert.Equal(Floats(unrelatedBefore), Floats(network.GetWordVector("qrsqr")));
        }

        [Theory]
        [InlineData(Word2VecArchitecture.SkipGram)]
        [InlineData(Word2VecArchitecture.ContinuousBagOfWords)]
        public void Train_OnClusteredCorpus_SameClusterWordsAreCloser(Word2VecArchitecture architecture)
        {
            IFastTextNetwork network = Trained(architecture);

            double within = 0, across = 0;
            int withinCount = 0, acrossCount = 0;
            for (int first = 0; first < Vocabulary.Length; first++)
            {
                for (int second = first + 1; second < Vocabulary.Length; second++)
                {
                    double similarity = network.CosineSimilarity(first, second);
                    if (ClusterOf(Vocabulary[first]) == ClusterOf(Vocabulary[second]))
                    {
                        within += similarity;
                        withinCount++;
                    }
                    else
                    {
                        across += similarity;
                        acrossCount++;
                    }
                }
            }

            within /= withinCount;
            across /= acrossCount;

            Assert.True(within > across, $"Within cluster {within} should exceed across clusters {across}");
            Assert.True(within > 0.5, $"Within cluster similarity {within} is too low");
            Assert.True(across < 0.25, $"Across clusters similarity {across} is too high");
        }

        [Fact]
        public void MostSimilar_OfUnknownWord_ReturnsTheClusterOfTheWordsItSharesNgramsWith()
        {
            IFastTextNetwork network = Trained();

            // "abcabc" shares n-grams only with "abcab" and "bcabc"; the n-grams learned the contexts of their cluster,
            // which "mnomn" and "nomno" share without sharing any n-gram
            Assert.Equal(-1, network.GetToken("abcabc"));
            IReadOnlyList<(string Word, Quad Similarity)> similar = network.MostSimilar("abcabc", 4);

            Assert.Equal(4, similar.Count);
            Assert.All(similar, s => Assert.Equal(0, ClusterOf(s.Word)));
            for (int i = 1; i < similar.Count; i++)
            {
                Assert.True(similar[i - 1].Similarity >= similar[i].Similarity);
            }

            Assert.True(network.CosineSimilarity("abcabc", "mnomn") > network.CosineSimilarity("abcabc", "ijkij"));
        }

        [Fact]
        public void MostSimilar_OfVocabularyWord_LeavesTheWordOut()
        {
            IFastTextNetwork network = Trained();

            IReadOnlyList<(string Word, Quad Similarity)> byWord = network.MostSimilar("xyzxy", 3);
            IReadOnlyList<(int Token, Quad Similarity)> byToken = network.MostSimilar(network.GetToken("xyzxy"), 3);

            Assert.DoesNotContain(byWord, s => s.Word == "xyzxy");
            Assert.All(byWord, s => Assert.Equal(1, ClusterOf(s.Word)));
            Assert.Equal(byWord.Select(s => s.Word), byToken.Select(s => network.Words[s.Token]));
        }

        [Fact]
        public void Train_LossDecreasesOverEpochs()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0.05f);
            List<string[]> corpus = ClusterCorpus();

            Quad firstLoss = network.Train(corpus);
            Quad lastLoss = firstLoss;
            for (int epoch = 0; epoch < 10; epoch++)
            {
                lastLoss = network.Train(corpus);
            }

            Assert.True(firstLoss > 0);
            Assert.True(lastLoss < firstLoss, $"Loss went from {firstLoss} to {lastLoss}");
        }

        [Fact]
        public void Train_OnSentences_IsTrainingOnTheirTokens()
        {
            List<string[]> corpus = ClusterCorpus();
            IFastTextNetwork bySentences = CreateNetwork(CreateSettings(seed: 3), 0.05f);
            IFastTextNetwork byTokens = CreateNetwork(CreateSettings(seed: 3), 0.05f);

            Quad sentencesLoss = bySentences.Train(corpus);
            Quad tokensLoss = byTokens.Train(corpus.Select(sentence => byTokens.Encode(sentence)).ToList());

            Assert.Equal((float)sentencesLoss, (float)tokensLoss);
            Assert.Equal(Floats(bySentences.GetEmbedding(2)), Floats(byTokens.GetEmbedding(2)));
        }

        [Fact]
        public void Train_WithSameSeed_IsReproducible()
        {
            List<string[]> corpus = ClusterCorpus();
            IFastTextNetwork first = CreateNetwork(CreateSettings(seed: 3), 0.05f);
            IFastTextNetwork second = CreateNetwork(CreateSettings(seed: 3), 0.05f);

            Assert.Equal((float)first.Train(corpus), (float)second.Train(corpus));
            Assert.Equal(Floats(first.GetWordVector("abcabc")), Floats(second.GetWordVector("abcabc")));
        }

        [Fact]
        public void Train_WithSubsamplingAndDynamicWindow_Runs()
        {
            FastTextSettings settings = CreateSettings();
            settings.SubsamplingThreshold = 0.05f;
            settings.UseDynamicWindow = true;
            IFastTextNetwork network = CreateNetwork(settings, 0.05f);

            Quad loss = network.Train(ClusterCorpus());

            Assert.True(loss > 0);
            Assert.False(float.IsNaN(loss));
        }

        [Fact]
        public void Train_EmptyCorpusOrOnlyUnknownWords_ReturnsZero()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0.05f);

            Assert.Equal(0f, (float)network.Train(new List<string[]>()));
            Assert.Equal(0f, (float)network.Train(new[] { new[] { "unknown", "words" } }));
            Assert.Equal(0f, (float)network.Train(new[] { Array.Empty<int>() }));
        }

        [Fact]
        public void Encode_LeavesOutUnknownWords()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Equal(new[] { 1, 4, 1 }, network.Encode(new[] { "bcabc", "unknown", "xyzxy", "bcabc" }));
            Assert.Equal(4, network.GetToken("xyzxy"));
            Assert.Equal(-1, network.GetToken("XYZXY"));
        }

        [Fact]
        public void GetWordVector_OfVocabularyWord_IsItsEmbedding()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Equal(Floats(network.GetEmbedding(3)), Floats(network.GetWordVector(Vocabulary[3])));
            Assert.Equal(Floats(network.GetEmbedding(3)), Floats(network.Embeddings[3]));
            Assert.Equal(Floats(network.GetEmbedding(3)), Floats(network.Embed(new[] { 3 })[0]));
        }

        [Fact]
        public void GetWordVector_OfUnknownWord_ComesFromItsNgrams()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Quad[] vector = network.GetWordVector("abcabc");

            Assert.Equal(DIMENSION, vector.Length);
            Assert.Contains(vector, v => v != 0);
            // no n-grams of length 3 fit in "<>", so the empty word has the zero vector
            Assert.All(network.GetWordVector(string.Empty), v => Assert.Equal(0f, (float)v));
        }

        [Fact]
        public void GetSubwords_UsesTheSettings()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Equal(new[] { "<ca", "<cat", "<cat>", "cat", "cat>", "at>" }, network.GetSubwords("cat"));
        }

        [Fact]
        public void Embeddings_AreCopies()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Quad[][] embeddings = network.Embeddings;
            embeddings[0][0] = 42;
            Quad[] embedding = network.GetEmbedding(0);
            embedding[1] = 42;

            Assert.Equal(Vocabulary.Length, embeddings.Length);
            Assert.All(embeddings, row => Assert.Equal(DIMENSION, row.Length));
            Assert.NotEqual(42f, (float)network.GetEmbedding(0)[0]);
            Assert.NotEqual(42f, (float)network.GetEmbedding(0)[1]);
        }

        [Fact]
        public void CosineSimilarity_OfWordWithItself_IsOne()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Equal(1f, (float)network.CosineSimilarity(2, 2), 5);
            Assert.Equal(1f, (float)network.CosineSimilarity("unknown", "unknown"), 5);
        }

        [Fact]
        public void WithoutSubwords_EveryWordIsOnlyItsOwnRow()
        {
            FastTextSettings settings = CreateSettings();
            settings.MaxN = 0;
            IFastTextNetwork network = CreateNetwork(settings, 0.05f);

            Assert.Equal(0, network.BucketCount);
            Assert.Equal(2 * Vocabulary.Length, network.Optimizers.Count);
            Assert.Empty(network.GetSubwords("abcab"));
            Assert.All(network.GetWordVector("abcabc"), v => Assert.Equal(0f, (float)v));

            Quad loss = network.Train(ClusterCorpus());
            Assert.True(loss > 0);
        }

        [Fact]
        public void WithoutBuckets_SubwordsAreOff()
        {
            FastTextSettings settings = CreateSettings();
            settings.BucketCount = 0;
            IFastTextNetwork network = CreateNetwork(settings, 0);

            Assert.Equal(0, network.BucketCount);
            Assert.Empty(network.GetSubwords("abcab"));
        }

        [Fact]
        public void TokenOutsideVocabulary_Throws()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Throws<ArgumentOutOfRangeException>(() => network.Propagate(new[] { Vocabulary.Length }, new[] { 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Propagate(new[] { 0 }, new[] { -1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.GetEmbedding(Vocabulary.Length));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Train(new[] { new[] { 0, Vocabulary.Length } }));
        }

        [Fact]
        public void Backpropagate_WithoutPropagate_Throws()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Throws<InvalidOperationException>(() => network.Backpropagate(new Quad[] { 1 }));
        }

        [Fact]
        public void Backpropagate_WrongTargetsCount_Throws()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);
            network.Propagate(new[] { 0 }, new[] { 1, 2 });

            Assert.Throws<ArgumentException>(() => network.Backpropagate(new Quad[] { 1 }));
        }

        [Fact]
        public void NullWords_Throw()
        {
            IFastTextNetwork network = CreateNetwork(CreateSettings(), 0);

            Assert.Throws<ArgumentNullException>(() => network.GetWordVector(null));
            Assert.Throws<ArgumentNullException>(() => network.GetToken(null));
            Assert.Throws<ArgumentException>(() => network.Encode(new string[] { null }));
            Assert.Throws<ArgumentException>(() => network.Train(new[] { new string[] { null } }));
        }

        [Fact]
        public void Build_InvalidVocabulary_Throws()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildFastText(CreateSettings(), null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(CreateSettings(), new[] { "one" }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(CreateSettings(), new[] { "one", "two", "one" }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(CreateSettings(), new[] { "one", string.Empty }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(CreateSettings(), new[] { "one", null }));
        }

        [Fact]
        public void Build_InvalidSettings_Throw()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildFastText(null, Vocabulary));

            FastTextSettings noNegatives = CreateSettings();
            noNegatives.NegativeSamplesCount = 0;
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(noNegatives, Vocabulary));

            FastTextSettings zeroWindow = CreateSettings();
            zeroWindow.WindowSize = 0;
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(zeroWindow, Vocabulary));

            FastTextSettings minAboveMax = CreateSettings();
            minAboveMax.MinN = 4;
            minAboveMax.MaxN = 3;
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(minAboveMax, Vocabulary));

            FastTextSettings zeroMin = CreateSettings();
            zeroMin.MinN = 0;
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(zeroMin, Vocabulary));

            FastTextSettings negativeBuckets = CreateSettings();
            negativeBuckets.BucketCount = -1;
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildFastText(negativeBuckets, Vocabulary));
        }

        [Fact]
        public void BuildWordVocabulary_KeepsFrequentWords_MostFrequentFirst()
        {
            List<string[]> sentences = new List<string[]>
            {
                new[] { "b", "a", "c", "a" },
                new[] { "c", "d", "a", "b" }
            };

            Assert.Equal(new[] { "a", "b", "c", "d" }, NetworkFactory.BuildWordVocabulary(sentences, 1));
            Assert.Equal(new[] { "a", "b", "c" }, NetworkFactory.BuildWordVocabulary(sentences, 2));
            Assert.Empty(NetworkFactory.BuildWordVocabulary(sentences));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkFactory.BuildWordVocabulary(sentences, 0));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordVocabulary(new[] { new[] { "a", string.Empty } }, 1));
        }
    }
}
