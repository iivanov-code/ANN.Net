using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using ANN.Net.Abstractions.Interfaces;
using Xunit;

namespace ANN.Net.Tests.Tokenizers
{
    /// <summary>
    /// Compares the tokenizers loaded from the files of other libraries with what those libraries return. The files and
    /// the expected encodings in Fixtures were made by Fixtures/generate_fixtures.py with the Hugging Face tokenizers
    /// 0.23.3, transformers 5.27.1 and sentencepiece 0.2.3 Python packages
    /// </summary>
    public class ReferenceTokenizerTests
    {
        public static TheoryData<string> HuggingFaceFixtures => new TheoryData<string>
        {
            "wordpiece-uncased", "wordpiece-cased", "unigram-metaspace", "unigram-bytefallback", "unigram-precompiled", "bytelevel-bpe",
            "bytelevel-bpe-prefix", "spm-bpe-hf", "wordlevel-kitchen", "wordlevel-split", "wordlevel-invert"
        };

        public static TheoryData<string> SentencePieceFixtures => new TheoryData<string>
        {
            "spm-unigram", "spm-unigram-bytefallback", "spm-bpe", "spm-bpe-nodummy"
        };

        internal static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", name);

        [Theory]
        [MemberData(nameof(HuggingFaceFixtures))]
        public void HuggingFace_EncodesAndDecodesAsTheReference(string name)
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromHuggingFace(Fixture(name + ".tokenizer.json"));

            AssertMatchesReference(tokenizer, name);
        }

        [Theory]
        [MemberData(nameof(SentencePieceFixtures))]
        public void SentencePiece_EncodesAndDecodesAsTheReference(string name)
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromSentencePiece(Fixture(name + ".model"));

            AssertMatchesReference(tokenizer, name);
        }

        [Fact]
        public void WordPieceVocabulary_EncodesAsTheBertTokenizerOfTheReference()
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromWordPieceVocabulary(Fixture("wordpiece-uncased.vocab.txt"));

            AssertMatchesReference(tokenizer, "wordpiece-vocab");
        }

        [Fact]
        public void BpeVocabulary_EncodesAsTheByteLevelTokenizerOfTheReference()
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromBpeVocabulary(Fixture("bytelevel-bpe.vocab.json"), Fixture("bytelevel-bpe.merges.txt"));

            AssertMatchesReference(tokenizer, "bytelevel-bpe");
        }

        [Theory]
        [MemberData(nameof(HuggingFaceFixtures))]
        public void HuggingFace_SavedAndLoaded_EncodesTheSame(string name)
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromHuggingFace(Fixture(name + ".tokenizer.json"));

            AssertMatchesReference(SaveAndLoad(tokenizer), name);
        }

        [Theory]
        [MemberData(nameof(SentencePieceFixtures))]
        public void SentencePiece_SavedAndLoaded_EncodesTheSame(string name)
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromSentencePiece(Fixture(name + ".model"));

            AssertMatchesReference(SaveAndLoad(tokenizer), name);
        }

        [Theory]
        [MemberData(nameof(HuggingFaceFixtures))]
        public void HuggingFace_WrittenAsTokenizerJson_ReadsBackTheSame(string name)
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromHuggingFace(Fixture(name + ".tokenizer.json"));
            using var stream = new MemoryStream();
            TokenizerLoader.SaveHuggingFace(tokenizer, stream);
            stream.Position = 0;

            AssertMatchesReference(TokenizerLoader.FromHuggingFace(stream), name);
        }

        internal static IVocabularyTokenizer SaveAndLoad(ITokenizer tokenizer)
        {
            using var stream = new MemoryStream();
            ModelSerializer.Save(tokenizer, stream);
            stream.Position = 0;
            return Assert.IsAssignableFrom<IVocabularyTokenizer>(ModelSerializer.LoadTokenizer(stream));
        }

        /// <summary>
        /// Every case of the expected file: the ids, the ids with special tokens, the decoded text; mismatches are
        /// collected so that one run shows them all
        /// </summary>
        internal static void AssertMatchesReference(IVocabularyTokenizer tokenizer, string name)
        {
            using JsonDocument expected = JsonDocument.Parse(File.ReadAllBytes(Fixture(name + ".expected.json")));
            var failures = new List<string>();
            foreach (JsonElement test in expected.RootElement.GetProperty("cases").EnumerateArray())
            {
                string text = test.GetProperty("text").GetString();
                int[] ids = Ids(test.GetProperty("ids"));
                int[] actual = tokenizer.Encode(text);
                if (!ids.SequenceEqual(actual))
                {
                    failures.Add($"'{Escape(text)}': expected [{string.Join(", ", ids)}] ({string.Join(" ", test.GetProperty("tokens").EnumerateArray().Select(x => x.GetString()))}), " +
                                 $"got [{string.Join(", ", actual)}] ({string.Join(" ", actual.Select(tokenizer.IdToToken))})");
                    continue;
                }

                if (test.TryGetProperty("idsWithSpecialTokens", out JsonElement special))
                {
                    int[] withSpecial = tokenizer.Encode(text, true);
                    if (!Ids(special).SequenceEqual(withSpecial)) failures.Add($"'{Escape(text)}' with special tokens: got [{string.Join(", ", withSpecial)}]");
                }

                string decoded = test.GetProperty("decoded").GetString();
                string actualText = tokenizer.Decode(ids);
                if (decoded != actualText) failures.Add($"decoding '{Escape(text)}': expected '{Escape(decoded)}', got '{Escape(actualText)}'");
            }

            if (expected.RootElement.TryGetProperty("decodes", out JsonElement decodes))
            {
                foreach (JsonElement test in decodes.EnumerateArray())
                {
                    string decoded = test.GetProperty("decoded").GetString();
                    string actualText = tokenizer.Decode(Ids(test.GetProperty("ids")));
                    if (decoded != actualText) failures.Add($"decoding [{string.Join(", ", Ids(test.GetProperty("ids")))}]: expected '{Escape(decoded)}', got '{Escape(actualText)}'");
                }
            }

            Assert.True(failures.Count == 0, $"{name}: {failures.Count} differences\n" + string.Join("\n", failures));
        }

        private static int[] Ids(JsonElement element) => element.EnumerateArray().Select(x => x.GetInt32()).ToArray();

        private static string Escape(string text) =>
            string.Concat(text.Select(c => c < ' ' || c is > '~' and < '\u00a1' || char.IsSurrogate(c) || c == '\ufeff' || c is >= '\u200b' and <= '\u200f'
                                              ? $"\\u{(int)c:x4}"
                                              : c.ToString()));
    }
}
