using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tokenizers;
using Xunit;

namespace ANN.Net.Tests.Tokenizers
{
    /// <summary>
    /// The parts of the pretrained file formats the library refuses, the variants it reads, and the tokenizers inside
    /// saved language models
    /// </summary>
    public class TokenizerFormatTests
    {
        private const string WordLevel = "{\"type\":\"WordLevel\",\"vocab\":{\"[UNK]\":0,\"a\":1,\"b\":2},\"unk_token\":\"[UNK]\"}";

        private static string TokenizerJson(string model = WordLevel, string normalizer = "null", string preTokenizer = "{\"type\":\"Whitespace\"}",
                                            string postProcessor = "null", string decoder = "null") =>
            $"{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\"normalizer\":{normalizer},\"pre_tokenizer\":{preTokenizer}," +
            $"\"post_processor\":{postProcessor},\"decoder\":{decoder},\"model\":{model}}}";

        private static IVocabularyTokenizer Load(string json) => TokenizerLoader.FromHuggingFace(new MemoryStream(Encoding.UTF8.GetBytes(json)));

        [Fact]
        public void MinimalTokenizerJson_Loads()
        {
            IVocabularyTokenizer tokenizer = Load(TokenizerJson());

            Assert.Equal(new[] { 1, 2, 0 }, tokenizer.Encode("a b c"));
        }

        [Theory]
        [InlineData("normalizer", "{\"type\":\"Mystery\"}", "Mystery")]
        [InlineData("pre_tokenizer", "{\"type\":\"UnicodeScripts\"}", "UnicodeScripts")]
        [InlineData("post_processor", "{\"type\":\"Shuffle\"}", "Shuffle")]
        [InlineData("decoder", "{\"type\":\"CTC\",\"pad_token\":\"<pad>\",\"word_delimiter_token\":\"|\",\"cleanup\":true}", "CTC")]
        [InlineData("model", "{\"type\":\"Bogus\",\"vocab\":{}}", "Bogus")]
        [InlineData("normalizer", "{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Lowercase\"},{\"type\":\"Mystery\"}]}", "Mystery")]
        [InlineData("pre_tokenizer", "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Whitespace\"},{\"type\":\"UnicodeScripts\"}]}", "UnicodeScripts")]
        [InlineData("model", "{\"type\":\"BPE\",\"dropout\":0.1,\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[\"a b\"]}", "dropout")]
        [InlineData("model", "{\"type\":\"SentencePieceBpe\",\"vocab\":[[\"a\",0.0]],\"unk_id\":0,\"types\":[2],\"byte_fallback\":false}", "SentencePieceBpe")]
        public void UnknownComponents_AreRefusedByName(string component, string json, string named)
        {
            string file = component switch
            {
                "normalizer" => TokenizerJson(normalizer: json),
                "pre_tokenizer" => TokenizerJson(preTokenizer: json),
                "post_processor" => TokenizerJson(postProcessor: json),
                "decoder" => TokenizerJson(decoder: json),
                _ => TokenizerJson(model: json)
            };

            var exception = Assert.Throws<NotSupportedException>(() => Load(file));
            Assert.Contains(named, exception.Message, StringComparison.Ordinal);
        }

        [Fact]
        public void BpeMerges_AreReadInTheStringAndTheArrayForm()
        {
            JsonNode file = JsonNode.Parse(File.ReadAllText(ReferenceTokenizerTests.Fixture("bytelevel-bpe.tokenizer.json")));
            JsonArray merges = file["model"]["merges"].AsArray();
            bool arrays = merges[0] is JsonArray;
            var other = new JsonArray(merges.Select(x => arrays
                                                            ? (JsonNode)JsonValue.Create($"{x[0]} {x[1]}")
                                                            : new JsonArray(JsonValue.Create(x.GetValue<string>().Split(' ')[0]), JsonValue.Create(x.GetValue<string>().Split(' ')[1])))
                                                 .ToArray());
            file["model"]["merges"] = other;

            ReferenceTokenizerTests.AssertMatchesReference(Load(file.ToJsonString()), "bytelevel-bpe");
            ReferenceTokenizerTests.AssertMatchesReference(TokenizerLoader.FromHuggingFace(ReferenceTokenizerTests.Fixture("bytelevel-bpe.tokenizer.json")), "bytelevel-bpe");
        }

        [Fact]
        public void TokenizerJson_RefusesMalformedFiles()
        {
            Assert.IsAssignableFrom<JsonException>(Assert.Throws<InvalidDataException>(() => Load("{\"model\":")).InnerException);
            Assert.Throws<InvalidDataException>(() => Load("{\"version\":\"1.0\"}"));
            Assert.Throws<InvalidDataException>(() => Load("[1, 2]"));
        }

        // ---- SentencePiece .model files, written by hand: ModelProto { pieces = 1, trainer_spec = 2, normalizer_spec = 3, denormalizer_spec = 5 }

        private static byte[] Model(int modelType = 1, bool suffixWhitespace = false, bool denormalizerRules = false)
        {
            var model = new List<byte>();
            foreach ((string piece, float score, int type) in new[] { ("<unk>", 0f, 2), ("<s>", 0f, 3), ("</s>", 0f, 3), ("\u2581a", -1f, 1), ("a", -2f, 1), ("b", -2.5f, 1) })
            {
                var message = new List<byte>();
                message.AddRange(Bytes(1, Encoding.UTF8.GetBytes(piece)));
                message.Add(2 << 3 | 5);
                message.AddRange(BitConverter.GetBytes(score));
                message.AddRange(Varint(3, type));
                model.AddRange(Bytes(1, message.ToArray()));
            }

            var trainer = new List<byte>(Varint(3, modelType));
            if (suffixWhitespace) trainer.AddRange(Varint(24, 1));
            model.AddRange(Bytes(2, trainer.ToArray()));
            model.AddRange(Bytes(3, Bytes(1, Encoding.UTF8.GetBytes("identity")).ToArray()));
            if (denormalizerRules) model.AddRange(Bytes(5, Bytes(2, new byte[] { 1, 2, 3, 4 }).ToArray()));
            return model.ToArray();
        }

        private static IEnumerable<byte> Varint(int field, long value) => Tag(field, 0).Concat(Raw(value));

        private static IEnumerable<byte> Bytes(int field, byte[] value) => Tag(field, 2).Concat(Raw(value.Length)).Concat(value);

        private static IEnumerable<byte> Tag(int field, int wire) => Raw(field << 3 | wire);

        private static IEnumerable<byte> Raw(long value)
        {
            do
            {
                byte b = (byte)(value & 0x7F);
                value >>= 7;
                yield return value != 0 ? (byte)(b | 0x80) : b;
            }
            while (value != 0);
        }

        [Fact]
        public void HandWrittenSentencePieceModel_Loads()
        {
            IVocabularyTokenizer tokenizer = TokenizerLoader.FromSentencePiece(new MemoryStream(Model()));

            Assert.Equal(new[] { "\u2581a", "a", "b" }, tokenizer.Tokenize("aab"));
            Assert.Equal(new[] { 3, 0 }, tokenizer.Encode("a€"));
            Assert.Equal("aab", tokenizer.Decode(tokenizer.Encode("aab")));
        }

        [Theory]
        [InlineData(3, false, false, "WORD")]
        [InlineData(4, false, false, "CHAR")]
        [InlineData(1, true, false, "suffix")]
        [InlineData(1, false, true, "denormaliz")]
        public void UnsupportedSentencePieceModels_AreRefused(int modelType, bool suffix, bool denormalizer, string named)
        {
            var exception = Assert.Throws<NotSupportedException>(() => TokenizerLoader.FromSentencePiece(new MemoryStream(Model(modelType, suffix, denormalizer))));

            Assert.Contains(named, exception.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void BpeTokenizerFiles_OfTheEarlierFormat_StillLoad()
        {
            // saved by the library before the subword tokenizers existed (see Fixtures/generate_fixtures.py)
            ITokenizer tokenizer = ModelSerializer.LoadTokenizer(ReferenceTokenizerTests.Fixture("bpe-tokenizer-57cf899.annm"));

            Assert.IsType<BpeTokenizer>(tokenizer);
            Assert.Equal(270, tokenizer.VocabularySize);
            Assert.Equal(new[] { 260, 268, 258, 266, 265, 261, 32, 108, 264 }, tokenizer.Encode("the cat sat on the log"));
            Assert.Equal("the cat sat on the log", tokenizer.Decode(tokenizer.Encode("the cat sat on the log")));
        }

        // ---- language models

        public static TheoryData<string> LanguageModelTokenizers => new TheoryData<string>
        {
            "wordpiece", "unigram", "unigram-bytes", "bpe", "hf:wordpiece-uncased", "hf:bytelevel-bpe", "spm:spm-unigram", "spm:spm-bpe"
        };

        private static IVocabularyTokenizer Tokenizer(string kind)
        {
            if (kind.StartsWith("hf:", StringComparison.Ordinal)) return TokenizerLoader.FromHuggingFace(ReferenceTokenizerTests.Fixture(kind[3..] + ".tokenizer.json"));
            if (kind.StartsWith("spm:", StringComparison.Ordinal)) return TokenizerLoader.FromSentencePiece(ReferenceTokenizerTests.Fixture(kind[4..] + ".model"));
            return SubwordTokenizerTests.Trained(kind);
        }

        [Theory]
        [MemberData(nameof(LanguageModelTokenizers))]
        public void LanguageModel_WithEachTokenizer_SavesAndLoads(string kind)
        {
            IVocabularyTokenizer tokenizer = Tokenizer(kind);
            int vocabulary = tokenizer.VocabularySize;
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = (ushort)vocabulary, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, LayersCount = 1,
                OutputDimension = (ushort)vocabulary, MaxSequenceLength = 8, UseCausalMask = true, OutputApplySoftMax = true,
                OptimizerType = OptimizerTypes.Adam, Seed = 5
            });
            (string begin, string end) = kind switch
            {
                "wordpiece" or "hf:wordpiece-uncased" => ("[CLS]", "[SEP]"),
                "hf:bytelevel-bpe" => ("<|endoftext|>", "<|endoftext|>"),
                _ => ("<s>", "</s>")
            };
            var settings = new LanguageModelSettings { ContextLength = 6, ShuffleWindows = false, Seed = 1, BeginToken = begin, EndToken = end };
            ILanguageModel model = NetworkFactory.BuildLanguageModel(settings, tokenizer, network);
            string[] lines = { "the cat sat on the mat", "the dog sat on the log" };
            List<int[]> corpus = lines.Select(x => tokenizer.Encode(x)).ToList();
            model.Train(corpus);

            using var stream = new MemoryStream();
            ModelSerializer.Save(model, stream);
            stream.Position = 0;
            ILanguageModel loaded = ModelSerializer.LoadLanguageModel(stream);

            var loadedTokenizer = Assert.IsAssignableFrom<IVocabularyTokenizer>(loaded.Tokenizer);
            Assert.Equal(vocabulary, loadedTokenizer.VocabularySize);
            foreach (string text in lines.Append("Unseen Words, €!"))
            {
                Assert.Equal(tokenizer.Encode(text), loadedTokenizer.Encode(text));
                Assert.Equal(tokenizer.Decode(tokenizer.Encode(text)), loadedTokenizer.Decode(loadedTokenizer.Encode(text)));
            }

            var generation = new GenerationSettings { MaxNewTokens = 4, Temperature = 0 };
            Assert.Equal(model.Generate("the cat", generation), loaded.Generate("the cat", generation));
        }
    }
}
