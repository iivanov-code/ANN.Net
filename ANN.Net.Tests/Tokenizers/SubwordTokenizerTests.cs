using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tokenizers;
using ANN.Net.Tokenizers.Pipeline;
using Xunit;

namespace ANN.Net.Tests.Tokenizers
{
    /// <summary>
    /// Training, encoding rules, refusals and saving of the WordPiece, unigram and SentencePiece-style BPE tokenizers
    /// </summary>
    public class SubwordTokenizerTests
    {
        /// <summary>
        /// Sentences of made-up words built from prefixes, stems and suffixes, so that the parts are more frequent than
        /// the words (the subword pieces worth learning), with a few function words and punctuation
        /// </summary>
        private static readonly string[] Lines = MakeCorpus();

        private static string[] MakeCorpus()
        {
            string[] prefixes = { "", "", "un", "re", "pre" };
            string[] stems = { "play", "walk", "talk", "sing", "read", "think", "work", "jump", "look", "help", "paint", "kick" };
            string[] suffixes = { "", "s", "ed", "ing", "er", "ers", "able" };
            string[] function = { "the", "the", "a", "and", "of", "to", "is" };
            var random = new Random(7);
            var lines = new List<string>();
            for (int l = 0; l < 200; l++)
            {
                var words = new List<string>();
                int count = random.Next(6, 11);
                for (int w = 0; w < count; w++)
                {
                    words.Add(random.NextDouble() < 0.35
                                  ? function[random.Next(function.Length)]
                                  : prefixes[random.Next(prefixes.Length)] + stems[random.Next(stems.Length)] + suffixes[random.Next(suffixes.Length)]);
                    if (w + 1 < count && random.NextDouble() < 0.1) words[^1] += ",";
                }

                lines.Add(string.Join(" ", words) + ".!?"[random.Next(3)]);
            }

            lines.Add("the café served crème brûlée, and the cat sat on the mat.");
            return lines.ToArray();
        }

        private static IEnumerable<string> Corpus => Lines;

        private const string Unseen = "the singing reworkers unkickable";

        internal static IVocabularyTokenizer TrainedWordPiece(int size = 300)
        {
            IVocabularyTokenizer tokenizer = NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { VocabularySize = size });
            tokenizer.Train(Corpus);
            return tokenizer;
        }

        internal static IVocabularyTokenizer TrainedUnigram(int size = 200, bool byteFallback = false, SubwordSamplingSettings sampling = null)
        {
            IVocabularyTokenizer tokenizer = NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings
            {
                VocabularySize = size, ByteFallback = byteFallback, Sampling = sampling
            });
            tokenizer.Train(Corpus);
            return tokenizer;
        }

        internal static IVocabularyTokenizer TrainedSentencePieceBpe(int size = 300, bool byteFallback = true)
        {
            IVocabularyTokenizer tokenizer = NetworkFactory.BuildSentencePieceBpeTokenizer(new SentencePieceBpeTokenizerSettings
            {
                VocabularySize = size, ByteFallback = byteFallback
            });
            tokenizer.Train(Corpus);
            return tokenizer;
        }

        public static TheoryData<string> Kinds => new TheoryData<string> { "wordpiece", "unigram", "unigram-bytes", "bpe", "bpe-nobytes" };

        private static int Size(string kind) => kind switch
        {
            "wordpiece" => 300,
            "unigram" => 200,
            "unigram-bytes" => 380,
            "bpe" => 340,
            _ => 200
        };

        internal static IVocabularyTokenizer Trained(string kind) => kind switch
        {
            "wordpiece" => TrainedWordPiece(Size(kind)),
            "unigram" => TrainedUnigram(Size(kind)),
            "unigram-bytes" => TrainedUnigram(Size(kind), byteFallback: true),
            "bpe" => TrainedSentencePieceBpe(Size(kind)),
            "bpe-nobytes" => TrainedSentencePieceBpe(Size(kind), byteFallback: false),
            _ => throw new ArgumentException(kind)
        };

        [Theory]
        [MemberData(nameof(Kinds))]
        public void Train_ReachesTheRequestedVocabularySize(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);

            Assert.Equal(Size(kind), tokenizer.VocabularySize);
            Assert.Equal(Size(kind), Enumerable.Range(0, Size(kind)).Select(tokenizer.IdToToken).Distinct(StringComparer.Ordinal).Count());
        }

        [Fact]
        public void WordPiece_LearnsWholeWordsAndContinuations()
        {
            IVocabularyTokenizer tokenizer = TrainedWordPiece();

            Assert.Equal(new[] { "the" }, tokenizer.Tokenize("The"));
            Assert.Equal(new[] { "walking" }, tokenizer.Tokenize("walking"));
            Assert.Contains("##ing", Enumerable.Range(0, tokenizer.VocabularySize).Select(tokenizer.IdToToken));
            foreach (string word in new[] { "singer", "unkickable" })
            {
                IReadOnlyList<string> pieces = tokenizer.Tokenize(word);
                Assert.True(pieces.Count > 1);
                Assert.False(pieces[0].StartsWith("##", StringComparison.Ordinal));
                Assert.All(pieces.Skip(1), x => Assert.StartsWith("##", x, StringComparison.Ordinal));
                Assert.Equal(word, tokenizer.Decode(tokenizer.Encode(word)));
            }

            Assert.Equal(new[] { "[CLS]", "the", "and", "[SEP]" }, tokenizer.Encode("the and", true).Select(tokenizer.IdToToken));
        }

        [Fact]
        public void WordPiece_DecodesBackTheNormalizedText()
        {
            IVocabularyTokenizer tokenizer = TrainedWordPiece();

            Assert.Equal("the singer walked, unkickable.", tokenizer.Decode(tokenizer.Encode("The singer walked, unkickable.")));

            // lossy by design: lower case, no accents, no space before punctuation, single spaces
            Assert.Equal("the cafe, the creme!", tokenizer.Decode(tokenizer.Encode("The  Café , the crème!")));
        }

        [Fact]
        public void Unigram_And_Bpe_LearnFrequentWordsAndParts()
        {
            foreach (IVocabularyTokenizer tokenizer in new[] { TrainedUnigram(), TrainedSentencePieceBpe(200, byteFallback: false) })
            {
                Assert.Equal(new[] { "\u2581the" }, tokenizer.Tokenize("the"));
                Assert.Equal(new[] { "\u2581the", "\u2581and" }, tokenizer.Tokenize("the and"));
                Assert.Equal(new[] { "\u2581sing", "ing" }, tokenizer.Tokenize("singing"));
                Assert.True(tokenizer.Tokenize("unkickable").Count <= 3);
            }
        }

        [Theory]
        [InlineData("unigram")]
        [InlineData("unigram-bytes")]
        [InlineData("bpe")]
        [InlineData("bpe-nobytes")]
        public void Metaspace_RoundTripsText(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);

            IEnumerable<string> texts = Lines.Append("a brand new sentence, with punctuation!");
            if (kind is "unigram-bytes" or "bpe") texts = texts.Append("Mixed CASE, \u20ac100 and \ud83d\ude00");
            foreach (string text in texts)
            {
                Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
            }
        }

        [Theory]
        [InlineData("unigram-bytes")]
        [InlineData("bpe")]
        public void ByteFallback_SpellsUnseenCharactersAsTheirUtf8Bytes(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);

            Assert.Equal(new[] { "\u2581", "<0xE2>", "<0x82>", "<0xAC>" }, tokenizer.Tokenize("\u20ac"));
            Assert.Equal(new[] { "\u2581", "<0x0A>", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>" }, tokenizer.Tokenize("\n\ud83d\ude00"));
            Assert.Equal("the \u20ac and \ud83d\ude00", tokenizer.Decode(tokenizer.Encode("the \u20ac and \ud83d\ude00")));
            Assert.DoesNotContain(tokenizer.TokenToId(tokenizer.UnknownToken).Value, tokenizer.Encode("the \u20ac and \ud83d\ude00"));
        }

        [Theory]
        [InlineData("unigram")]
        [InlineData("bpe-nobytes")]
        public void WithoutByteFallback_UnseenCharactersBecomeOneUnknownToken(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);
            int unknown = tokenizer.TokenToId(tokenizer.UnknownToken).Value;

            int[] ids = tokenizer.Encode("the \u20ac\u20ac and");
            Assert.Single(ids, unknown);
            Assert.Equal("the <unk> and", tokenizer.Decode(ids));
            Assert.Equal("the  and", tokenizer.Decode(ids, skipSpecialTokens: true));
        }

        [Fact]
        public void Unigram_KeepsEverySingleCharacterOfTheCorpus()
        {
            IVocabularyTokenizer tokenizer = TrainedUnigram(60);

            Assert.Equal(60, tokenizer.VocabularySize);
            foreach (char c in Lines.SelectMany(x => x).Where(x => x != ' ').Distinct())
            {
                Assert.True(tokenizer.TokenToId(c.ToString()) != null, $"'{c}' was pruned");
            }

            int unknown = tokenizer.TokenToId(tokenizer.UnknownToken).Value;
            Assert.All(Lines, line => Assert.DoesNotContain(unknown, tokenizer.Encode(line)));
        }

        [Fact]
        public void UnigramTraining_ExpectationMaximizationIncreasesTheLikelihood()
        {
            var tokenizer = (SubwordTokenizer)NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { VocabularySize = 100, EmIterations = 4 });
            tokenizer.Train(Corpus);

            var trainer = (UnigramTrainer)tokenizer.Trainer;
            Assert.True(trainer.LogLikelihoods.Count > 1);
            foreach (List<double> round in trainer.LogLikelihoods)
            {
                Assert.Equal(4, round.Count);
                // the M-step is the variational (digamma) one of the reference trainers, not the plain maximum
                // likelihood one, so near convergence the likelihood can dip by a hair
                for (int i = 1; i < round.Count; i++) Assert.True(round[i] >= round[i - 1] - 1e-4, $"{round[i]} < {round[i - 1]}");
            }

            Assert.True(trainer.LogLikelihoods[0][^1] > trainer.LogLikelihoods[0][0] + 0.1, string.Join(", ", trainer.LogLikelihoods[0]));
        }

        [Theory]
        [InlineData(1, -0.5772156649015329)]
        [InlineData(0.5, -1.9635100260214235)]
        [InlineData(2, 0.42278433509846713)]
        [InlineData(10, 2.251752589066721)]
        [InlineData(1000, 6.907255195648812)]
        public void Digamma_MatchesKnownValues(double x, double expected)
        {
            Assert.Equal(expected, UnigramTrainer.Digamma(x), 1e-9);
        }

        [Fact]
        public void UnigramMaximizationStep_IsTheBayesianUpdate()
        {
            var pieces = new List<(string Piece, double Score)> { ("a", -1), ("ab", -2), ("abc", -3), ("b", -4) };
            double[] expected = { 10, 4, 0.4, 0.1 };

            List<(string Piece, double Score)> updated = UnigramTrainer.MaximizationStep(pieces, expected, new HashSet<string> { "a", "b" });

            // "abc" is expected less than half a time and goes; the character "b" stays with a count of at least one half
            Assert.Equal(new[] { "a", "ab", "b" }, updated.Select(x => x.Piece));
            double total = UnigramTrainer.Digamma(10 + 4 + 0.5);
            Assert.Equal(UnigramTrainer.Digamma(10) - total, updated[0].Score, 12);
            Assert.Equal(UnigramTrainer.Digamma(4) - total, updated[1].Score, 12);
            Assert.Equal(UnigramTrainer.Digamma(0.5) - total, updated[2].Score, 12);
        }

        [Fact]
        public void Sampling_IsRepeatableWithASeed_AndVaries()
        {
            var sampling = new SubwordSamplingSettings { Alpha = 0.1, Seed = 11 };
            IVocabularyTokenizer first = TrainedUnigram(sampling: sampling);
            IVocabularyTokenizer second = TrainedUnigram(sampling: sampling);
            IVocabularyTokenizer greedy = TrainedUnigram();

            List<int[]> a = Enumerable.Range(0, 40).Select(_ => first.Encode(Unseen)).ToList();
            List<int[]> b = Enumerable.Range(0, 40).Select(_ => second.Encode(Unseen)).ToList();

            Assert.Equal(a, b);
            Assert.True(a.Select(x => string.Join(",", x)).Distinct().Count() > 2);
            Assert.All(a, x => Assert.Equal(Unseen, first.Decode(x)));
            Assert.Contains(a, x => !x.SequenceEqual(greedy.Encode(Unseen)));
        }

        [Fact]
        public void Sampling_NBest_OnlyPicksAmongTheBestSegmentations()
        {
            IVocabularyTokenizer greedy = TrainedUnigram();
            IVocabularyTokenizer one = TrainedUnigram(sampling: new SubwordSamplingSettings { NBestSize = 1, Seed = 3 });
            IVocabularyTokenizer three = TrainedUnigram(sampling: new SubwordSamplingSettings { NBestSize = 3, Alpha = 0.1, Seed = 3 });

            Assert.All(Enumerable.Range(0, 10), _ => Assert.Equal(greedy.Encode(Unseen), one.Encode(Unseen)));
            List<string> sampled = Enumerable.Range(0, 60).Select(_ => string.Join(" ", three.Tokenize("reworkers"))).Distinct().ToList();
            Assert.True(sampled.Count is 2 or 3, string.Join(" | ", sampled));
            Assert.Contains(string.Join(" ", greedy.Tokenize("reworkers")), sampled);
        }

        [Fact]
        public void Sampling_IsRefusedForOtherModels()
        {
            var tokenizer = (SubwordTokenizer)TrainedWordPiece();

            Assert.Throws<ArgumentException>(() => tokenizer.SetSampling(new SubwordSamplingSettings()));
        }

        [Theory]
        [MemberData(nameof(Kinds))]
        public void SpecialTokens_AreNeverSplit(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);

            foreach ((string name, int id) in tokenizer.SpecialTokens)
            {
                int[] ids = tokenizer.Encode($"the{name}and {name} kick");
                Assert.Equal(2, ids.Count(x => x == id));
                Assert.Equal(id, tokenizer.TokenToId(name));
                Assert.Equal(name, tokenizer.IdToToken(id));
                Assert.DoesNotContain(name, tokenizer.Decode(ids, skipSpecialTokens: true), StringComparison.Ordinal);
            }
        }

        [Fact]
        public void WordPiece_IsGreedyLongestMatchFirst()
        {
            IVocabularyTokenizer tokenizer = HandMadeWordPiece();

            Assert.Equal(new[] { "una", "##ffable" }, tokenizer.Tokenize("unaffable"));

            // greedy: "una" is taken first, and "##ble" does not exist, so no going back to "un" + "##able"
            Assert.Equal(new[] { "[UNK]" }, tokenizer.Tokenize("unable"));
            Assert.Equal("unaffable una", tokenizer.Decode(tokenizer.Encode("unaffable una")));
        }

        [Fact]
        public void WordPiece_GivesTheUnknownTokenForAWordItCannotSplit()
        {
            IVocabularyTokenizer tokenizer = HandMadeWordPiece();

            // "unx" starts well but cannot finish: the whole word is unknown, not "un" + unknown
            Assert.Equal(new[] { "[UNK]" }, tokenizer.Tokenize("unx"));
            Assert.Equal(new[] { "un", "[UNK]", "una" }, tokenizer.Tokenize("un xyz una"));
        }

        [Fact]
        public void WordPiece_LimitsTheCharactersOfAWord()
        {
            IVocabularyTokenizer tokenizer = HandMadeWordPiece(maximumCharacters: 9);

            Assert.Equal(new[] { "una", "##ffable" }, tokenizer.Tokenize("unaffable"));
            Assert.Equal(new[] { "[UNK]" }, tokenizer.Tokenize("unaffableable"));
            Assert.Equal(new[] { "[UNK]" }, HandMadeWordPiece(maximumCharacters: 8).Tokenize("unaffable"));
        }

        [Fact]
        public void WordPiece_NormalizesLikeBert()
        {
            IVocabularyTokenizer uncased = HandMadeWordPiece();
            IVocabularyTokenizer cased = HandMadeWordPiece(lowerCase: false);

            Assert.Equal(new[] { "una", "##ffable" }, uncased.Tokenize("UnAffáble"));
            Assert.Equal(new[] { "[UNK]" }, cased.Tokenize("UnAffáble"));
            Assert.Equal(new[] { "un", ",", "una", "!" }, uncased.Tokenize("un,una!"));
            Assert.Equal(new[] { "un", "\u4e00", "una" }, uncased.Tokenize("un\u4e00una"));
            Assert.Equal(new[] { "un", "una" }, uncased.Tokenize("un\u0000\u0007\tuna\ufffd"));
            Assert.Equal(new[] { "una" }, HandMadeWordPiece(lowerCase: false, stripAccents: true).Tokenize("unâ"));
        }

        private static IVocabularyTokenizer HandMadeWordPiece(int maximumCharacters = 100, bool lowerCase = true, bool? stripAccents = null)
        {
            string vocabulary = string.Join("\n", "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "un", "una", "##aff", "##able", "##ffable", "##a", ",", "!", "\u4e00");
            return TokenizerLoader.FromWordPieceVocabulary(new MemoryStream(Encoding.UTF8.GetBytes(vocabulary)), new WordPieceTokenizerSettings
            {
                MaximumCharactersPerWord = maximumCharacters, LowerCase = lowerCase, StripAccents = stripAccents
            });
        }

        [Fact]
        public void Settings_AreValidated()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildWordPieceTokenizer(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { VocabularySize = 5 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { UnknownToken = "<unk>" }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { MaximumCharactersPerWord = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { SeparatorToken = "[END]" }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings { SpecialTokens = { "[UNK]" } }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { VocabularySize = 3 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { VocabularySize = 200, ByteFallback = true }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { ShrinkingFactor = 1 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { EmIterations = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings { Sampling = new SubwordSamplingSettings { Alpha = 0 } }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSentencePieceBpeTokenizer(new SentencePieceBpeTokenizerSettings { MinimumPairFrequency = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSentencePieceBpeTokenizer(new SentencePieceBpeTokenizerSettings { UnknownToken = "[UNK]" }));
        }

        [Fact]
        public void LoadedTokenizers_CannotBeTrainedAgain()
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromSentencePiece(ReferenceTokenizerTests.Fixture("spm-unigram.model"));

            Assert.Throws<InvalidOperationException>(() => tokenizer.Train(Lines));
        }

        [Fact]
        public void Decode_RefusesIdsOutsideTheVocabulary()
        {
            IVocabularyTokenizer tokenizer = TrainedWordPiece();

            Assert.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode(new[] { tokenizer.VocabularySize }));
            Assert.Throws<ArgumentOutOfRangeException>(() => tokenizer.Decode(new[] { -1 }));
        }

        [Theory]
        [MemberData(nameof(Kinds))]
        public void SavedAndLoaded_EncodesAndDecodesTheSame(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);

            IVocabularyTokenizer loaded = ReferenceTokenizerTests.SaveAndLoad(tokenizer);

            Assert.Equal(tokenizer.VocabularySize, loaded.VocabularySize);
            Assert.Equal(tokenizer.SpecialTokens.OrderBy(x => x.Key, StringComparer.Ordinal), loaded.SpecialTokens.OrderBy(x => x.Key, StringComparer.Ordinal));
            foreach (string text in Lines.Take(20).Append("Unseen TEXT, with \u20ac and [MASK] <s>!"))
            {
                Assert.Equal(tokenizer.Encode(text), loaded.Encode(text));
                Assert.Equal(tokenizer.Encode(text, true), loaded.Encode(text, true));
                Assert.Equal(tokenizer.Decode(tokenizer.Encode(text)), loaded.Decode(loaded.Encode(text)));
            }

            // a loaded tokenizer can still be trained, and learns the same again
            loaded.Train(Corpus);
            Assert.Equal(tokenizer.VocabularySize, loaded.VocabularySize);
            Assert.Equal(tokenizer.Encode(Unseen), loaded.Encode(Unseen));
        }

        [Fact]
        public void Sampling_ResumesAfterSaving()
        {
            IVocabularyTokenizer tokenizer = TrainedUnigram(200, sampling: new SubwordSamplingSettings { Alpha = 0.5, Seed = 5 });
            const string text = "the singing teacher was walking";
            for (int i = 0; i < 3; i++) tokenizer.Encode(text);

            IVocabularyTokenizer loaded = ReferenceTokenizerTests.SaveAndLoad(tokenizer);

            Assert.Equal(Enumerable.Range(0, 20).Select(_ => tokenizer.Encode(text)), Enumerable.Range(0, 20).Select(_ => loaded.Encode(text)));
        }

        [Theory]
        [MemberData(nameof(Kinds))]
        public void HuggingFaceFile_OfATrainedTokenizer_ReadsBackTheSame(string kind)
        {
            IVocabularyTokenizer tokenizer = Trained(kind);
            using var stream = new MemoryStream();
            TokenizerLoader.SaveHuggingFace(tokenizer, stream);
            stream.Position = 0;

            IVocabularyTokenizer loaded = TokenizerLoader.FromHuggingFace(stream);

            foreach (string text in Lines.Take(20).Append("Unseen TEXT, with \u20ac and [MASK] <s>!"))
            {
                Assert.Equal(tokenizer.Encode(text, true), loaded.Encode(text, true));
                Assert.Equal(tokenizer.Decode(tokenizer.Encode(text)), loaded.Decode(loaded.Encode(text)));
            }
        }

        [Fact]
        public void SentencePieceTokenizers_CannotBeWrittenAsHuggingFaceFiles()
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromSentencePiece(ReferenceTokenizerTests.Fixture("spm-unigram.model"));

            Assert.Throws<NotSupportedException>(() => TokenizerLoader.SaveHuggingFace(tokenizer, new MemoryStream()));
        }

        [Theory]
        [InlineData("a++b", "(?>a+)b")]
        [InlineData("x?+", "(?>x?)")]
        [InlineData("\\p{L}*+", "(?>\\p{L}*)")]
        [InlineData("[a-z]{2,3}+c", "(?>[a-z]{2,3})c")]
        [InlineData("(ab)++", "(?>(ab)+)")]
        [InlineData("a+b*?", "a+b*?")]
        [InlineData("[+]+", "[+]+")]
        public void PossessiveQuantifiers_BecomeAtomicGroups(string oniguruma, string dotNet)
        {
            Assert.Equal(dotNet, TextPattern.ToDotNet(oniguruma));
        }
    }
}
