using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// Reads the tokenizer.json files of the tokenizers library (with JsonDocument, so it needs no reflection). Every
    /// component whose type is not known is refused with a <see cref="NotSupportedException"/> naming it, so that a
    /// tokenizer is never loaded with steps missing
    /// </summary>
    internal static class TokenizerJsonReader
    {
        /// <param name="extensions">Also accept the SentencePiece components the library writes for the model files
        /// of SentencePiece, which are not part of the tokenizers format</param>
        public static TokenizerPipeline Read(JsonElement root, bool extensions)
        {
            if (root.ValueKind != JsonValueKind.Object) throw new InvalidDataException("A tokenizer.json file holds an object");

            JsonElement modelElement = Property(root, "model") ?? throw new InvalidDataException("The tokenizer.json file has no model");
            TokenModel model = ReadModel(modelElement, extensions);
            List<AddedToken> added = ReadAddedTokens(Property(root, "added_tokens"));
            TextNormalizer normalizer = Optional(Property(root, "normalizer"), x => ReadNormalizer(x, extensions));
            PreTokenizer preTokenizer = Optional(Property(root, "pre_tokenizer"), ReadPreTokenizer);
            PostProcessor postProcessor = Optional(Property(root, "post_processor"), ReadPostProcessor);
            TokenDecoder decoder = Optional(Property(root, "decoder"), x => ReadDecoder(x, model, extensions));
            return new TokenizerPipeline(model, normalizer, preTokenizer, postProcessor, decoder, added);
        }

        private static T Optional<T>(JsonElement? element, Func<JsonElement, T> read)
            where T : class => element.HasValue ? read(element.Value) : null;

        /// <summary>
        /// The property, or null when it is missing or null
        /// </summary>
        private static JsonElement? Property(JsonElement element, string name) =>
            element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out JsonElement value) && value.ValueKind != JsonValueKind.Null ? value : null;

        private static string String(JsonElement element, string name, string fallback) => Property(element, name)?.GetString() ?? fallback;

        private static bool Boolean(JsonElement element, string name, bool fallback) => Property(element, name)?.GetBoolean() ?? fallback;

        private static int Integer(JsonElement element, string name, int fallback) => Property(element, name)?.GetInt32() ?? fallback;

        private static string Type(JsonElement element) => String(element, "type", null);

        private static NotSupportedException Unsupported(string kind, string type) =>
            new NotSupportedException(type == null
                                          ? $"The {kind} of the tokenizer has no type"
                                          : $"The {kind} '{type}' is not supported, so the tokenizer cannot be loaded");

        private static List<JsonElement> Array(JsonElement element, string name) =>
            Property(element, name)?.EnumerateArray().ToList() ?? throw new InvalidDataException($"The {Type(element)} has no {name}");

        private static char Character(JsonElement element, string name, string fallback)
        {
            string value = String(element, name, fallback);
            if (value.Length != 1) throw new NotSupportedException($"The {name} '{value}' of a {Type(element)} must be a single character");
            return value[0];
        }

        private static List<AddedToken> ReadAddedTokens(JsonElement? element)
        {
            var tokens = new List<AddedToken>();
            if (!element.HasValue) return tokens;

            foreach (JsonElement token in element.Value.EnumerateArray())
            {
                tokens.Add(new AddedToken(Property(token, "id")?.GetInt32() ?? throw new InvalidDataException("An added token has no id"),
                                          String(token, "content", null) ?? throw new InvalidDataException("An added token has no content"),
                                          Boolean(token, "special", false), Boolean(token, "single_word", false), Boolean(token, "lstrip", false),
                                          Boolean(token, "rstrip", false), Boolean(token, "normalized", !Boolean(token, "special", false))));
            }

            return tokens;
        }

        private static TokenVocabulary ReadVocabularyObject(JsonElement model)
        {
            JsonElement vocab = Property(model, "vocab") ?? throw new InvalidDataException("The model has no vocabulary");
            if (vocab.ValueKind != JsonValueKind.Object) throw new InvalidDataException("The vocabulary of the model must map tokens to ids");
            return new TokenVocabulary(vocab.EnumerateObject().Select(x => new KeyValuePair<string, int>(x.Name, x.Value.GetInt32())));
        }

        private static TokenModel ReadModel(JsonElement model, bool extensions)
        {
            string type = Type(model) ?? GuessModelType(model);
            switch (type)
            {
                case BpeModel.Type:
                {
                    double dropout = Property(model, "dropout")?.GetDouble() ?? 0;
                    if (dropout > 0) throw new NotSupportedException("BPE dropout is not supported: it makes the encoding random");

                    TokenVocabulary vocabulary = ReadVocabularyObject(model);
                    var merges = new List<(string Left, string Right)>();
                    foreach (JsonElement merge in Property(model, "merges")?.EnumerateArray() ?? Enumerable.Empty<JsonElement>())
                    {
                        merges.Add(ReadMerge(merge, merges.Count));
                    }

                    return new BpeModel(vocabulary, merges, String(model, "unk_token", null), String(model, "continuing_subword_prefix", null),
                                        String(model, "end_of_word_suffix", null), Boolean(model, "fuse_unk", false), Boolean(model, "byte_fallback", false),
                                        Boolean(model, "ignore_merges", false));
                }

                case WordPieceModel.Type:
                    return new WordPieceModel(ReadVocabularyObject(model), String(model, "unk_token", "[UNK]"), String(model, "continuing_subword_prefix", "##"),
                                              Integer(model, "max_input_chars_per_word", 100));

                case WordLevelModel.Type:
                    return new WordLevelModel(ReadVocabularyObject(model), String(model, "unk_token", null));

                case UnigramModel.Type:
                {
                    List<(string Piece, double Score)> pieces = ReadScoredPieces(model);
                    List<PieceType> types = extensions ? ReadTypes(model, pieces.Count) : null;
                    int? unknown = Property(model, "unk_id")?.GetInt32();
                    return new UnigramModel(pieces, unknown, Boolean(model, "byte_fallback", false), types);
                }

                case ScoredBpeModel.Type when extensions:
                {
                    List<(string Piece, double Score)> pieces = ReadScoredPieces(model);
                    return new ScoredBpeModel(pieces, ReadTypes(model, pieces.Count) ?? throw new InvalidDataException("The model has no piece types"),
                                              Property(model, "unk_id")?.GetInt32() ?? throw new InvalidDataException("The model has no unknown id"),
                                              Boolean(model, "byte_fallback", false));
                }

                default:
                    throw Unsupported("model", type);
            }
        }

        /// <summary>
        /// Files written before the models had a "type" are recognized by their fields
        /// </summary>
        private static string GuessModelType(JsonElement model)
        {
            if (Property(model, "merges").HasValue) return BpeModel.Type;
            if (Property(model, "vocab") is { ValueKind: JsonValueKind.Array }) return UnigramModel.Type;
            if (Property(model, "continuing_subword_prefix").HasValue || Property(model, "max_input_chars_per_word").HasValue) return WordPieceModel.Type;
            return WordLevelModel.Type;
        }

        /// <summary>
        /// "left right" or ["left", "right"]
        /// </summary>
        private static (string Left, string Right) ReadMerge(JsonElement merge, int index)
        {
            if (merge.ValueKind == JsonValueKind.String)
            {
                string[] parts = merge.GetString().Split(' ');
                if (parts.Length != 2) throw new InvalidDataException($"Merge {index + 1} '{merge.GetString()}' is not two tokens separated by a space");
                return (parts[0], parts[1]);
            }

            if (merge.ValueKind == JsonValueKind.Array && merge.GetArrayLength() == 2) return (merge[0].GetString(), merge[1].GetString());

            throw new InvalidDataException($"Merge {index + 1} is not a pair of tokens");
        }

        private static List<(string Piece, double Score)> ReadScoredPieces(JsonElement model)
        {
            var pieces = new List<(string Piece, double Score)>();
            foreach (JsonElement entry in Array(model, "vocab"))
            {
                if (entry.ValueKind != JsonValueKind.Array || entry.GetArrayLength() != 2) throw new InvalidDataException("A piece of the vocabulary is not [piece, score]");
                pieces.Add((entry[0].GetString(), entry[1].GetDouble()));
            }

            return pieces;
        }

        private static List<PieceType> ReadTypes(JsonElement model, int count)
        {
            JsonElement? types = Property(model, "sentencepiece_types");
            if (!types.HasValue) return null;

            List<PieceType> result = types.Value.EnumerateArray().Select(x => (PieceType)x.GetInt32()).ToList();
            if (result.Count != count || result.Any(x => !Enum.IsDefined(x))) throw new InvalidDataException("The piece types do not match the pieces");
            return result;
        }

        private static TextNormalizer ReadNormalizer(JsonElement element, bool extensions)
        {
            string type = Type(element);
            switch (type)
            {
                case "BertNormalizer":
                    return new BertNormalizer(Boolean(element, "clean_text", true), Boolean(element, "handle_chinese_chars", true),
                                              Property(element, "strip_accents")?.GetBoolean(), Boolean(element, "lowercase", true));
                case "Lowercase":
                    return new LowercaseNormalizer();
                case "NFC":
                    return new UnicodeFormNormalizer(NormalizationForm.FormC);
                case "NFD":
                    return new UnicodeFormNormalizer(NormalizationForm.FormD);
                case "NFKC":
                    return new UnicodeFormNormalizer(NormalizationForm.FormKC);
                case "NFKD":
                    return new UnicodeFormNormalizer(NormalizationForm.FormKD);
                case "StripAccents":
                    return new StripAccentsNormalizer();
                case "Nmt":
                    return new NmtNormalizer();
                case "ByteLevel":
                    return new ByteLevelNormalizer();
                case "Replace":
                    return new ReplaceNormalizer(ReadPattern(element), String(element, "content", null) ?? throw new InvalidDataException("A Replace has no content"));
                case "Prepend":
                    return new PrependNormalizer(String(element, "prepend", null) ?? throw new InvalidDataException("A Prepend has no prefix"));
                case "Strip":
                    return new StripNormalizer(Boolean(element, "strip_left", true), Boolean(element, "strip_right", true));
                case "Precompiled":
                {
                    string charsMap = String(element, "precompiled_charsmap", string.Empty);
                    return charsMap.Length == 0 ? new SequenceNormalizer(System.Array.Empty<TextNormalizer>()) : new PrecompiledNormalizer(Convert.FromBase64String(charsMap));
                }

                case "Sequence":
                    return new SequenceNormalizer(Array(element, "normalizers").Select(x => ReadNormalizer(x, extensions)).ToList());
                case SentencePieceNormalizer.Type when extensions:
                {
                    string charsMap = String(element, "precompiled_charsmap", null);
                    return new SentencePieceNormalizer(charsMap == null ? null : Convert.FromBase64String(charsMap), Boolean(element, "add_dummy_prefix", true),
                                                       Boolean(element, "remove_extra_whitespaces", true), Boolean(element, "escape_whitespaces", true),
                                                       Array(element, "user_defined_symbols").Select(x => x.GetString()).ToList());
                }

                default:
                    throw Unsupported("normalizer", type);
            }
        }

        private static TextPattern ReadPattern(JsonElement element) =>
            TextPattern.Read(Property(element, "pattern") ?? throw new InvalidDataException($"The {Type(element)} has no pattern"));

        private static PrependScheme ReadPrependScheme(JsonElement element)
        {
            string scheme = String(element, "prepend_scheme", null);
            if (scheme != null) return PrependSchemes.Parse(scheme);

            return Boolean(element, "add_prefix_space", true) ? PrependScheme.Always : PrependScheme.Never;
        }

        private static PreTokenizer ReadPreTokenizer(JsonElement element)
        {
            string type = Type(element);
            switch (type)
            {
                case "BertPreTokenizer":
                    return new BertPreTokenizer();
                case "Whitespace":
                    return new WhitespacePreTokenizer();
                case "WhitespaceSplit":
                    return new WhitespaceSplitPreTokenizer();
                case "Metaspace":
                    return new MetaspacePreTokenizer(Character(element, "replacement", "\u2581"), ReadPrependScheme(element), Boolean(element, "split", true));
                case "ByteLevel":
                    return new ByteLevelPreTokenizer(Boolean(element, "add_prefix_space", true), Boolean(element, "use_regex", true), Boolean(element, "trim_offsets", true));
                case "Split":
                    return new SplitPreTokenizer(ReadPattern(element), TextPattern.ParseBehavior(String(element, "behavior", "Isolated")), Boolean(element, "invert", false));
                case "Punctuation":
                    return new PunctuationPreTokenizer(TextPattern.ParseBehavior(String(element, "behavior", "Isolated")));
                case "Digits":
                    return new DigitsPreTokenizer(Boolean(element, "individual_digits", false));
                case "CharDelimiterSplit":
                {
                    string delimiter = String(element, "delimiter", null) ?? throw new InvalidDataException("A CharDelimiterSplit has no delimiter");
                    if (delimiter.Length == 0 || TextRules.CodePointLength(delimiter, 0) != delimiter.Length) throw new NotSupportedException("The delimiter must be one character");
                    return new CharDelimiterPreTokenizer(char.ConvertToUtf32(delimiter, 0));
                }

                case "FixedLength":
                    return new FixedLengthPreTokenizer(Integer(element, "length", 5));
                case "Sequence":
                    return new SequencePreTokenizer(Array(element, "pretokenizers").Select(ReadPreTokenizer).ToList());
                default:
                    throw Unsupported("pre-tokenizer", type);
            }
        }

        private static TokenDecoder ReadDecoder(JsonElement element, TokenModel model, bool extensions)
        {
            string type = Type(element);
            switch (type)
            {
                case "WordPiece":
                    return new WordPieceDecoder(String(element, "prefix", "##"), Boolean(element, "cleanup", true));
                case "ByteLevel":
                    return new ByteLevelDecoder(Boolean(element, "add_prefix_space", true), Boolean(element, "trim_offsets", true), Boolean(element, "use_regex", true));
                case "Metaspace":
                    return new MetaspaceDecoder(Character(element, "replacement", "\u2581"), ReadPrependScheme(element), Boolean(element, "split", true));
                case "BPEDecoder":
                    return new BpeSuffixDecoder(String(element, "suffix", "</w>"));
                case "ByteFallback":
                    return new ByteFallbackDecoder();
                case "Fuse":
                    return new FuseDecoder();
                case "Strip":
                    return new StripDecoder(Character(element, "content", " "), Integer(element, "start", 0), Integer(element, "stop", 0));
                case "Replace":
                    return new ReplaceDecoder(ReadPattern(element), String(element, "content", null) ?? throw new InvalidDataException("A Replace has no content"));
                case "Sequence":
                    return new SequenceDecoder(Array(element, "decoders").Select(x => ReadDecoder(x, model, extensions)).ToList());
                case SentencePieceDecoder.Type when extensions:
                {
                    IReadOnlyList<PieceType> types = model switch
                    {
                        UnigramModel { Types: not null } unigram => unigram.Types,
                        ScoredBpeModel bpe => bpe.Types,
                        _ => throw new InvalidDataException("The SentencePiece decoder needs a SentencePiece model")
                    };
                    return new SentencePieceDecoder(model.Vocabulary, types, String(element, "unk_surface", null), Boolean(element, "add_dummy_prefix", true),
                                                    Boolean(element, "remove_extra_whitespaces", true));
                }

                default:
                    throw Unsupported("decoder", type);
            }
        }

        private static PostProcessor ReadPostProcessor(JsonElement element)
        {
            string type = Type(element);
            switch (type)
            {
                case "TemplateProcessing":
                {
                    var special = new Dictionary<string, (IReadOnlyList<string> Tokens, IReadOnlyList<int> Ids)>(StringComparer.Ordinal);
                    if (Property(element, "special_tokens") is { } tokens)
                    {
                        foreach (JsonProperty token in tokens.EnumerateObject())
                        {
                            special[token.Name] = (Array(token.Value, "tokens").Select(x => x.GetString()).ToList(),
                                                   Array(token.Value, "ids").Select(x => x.GetInt32()).ToList());
                        }
                    }

                    List<TemplateItem> single = ReadTemplate(Property(element, "single"), special, true);
                    List<TemplateItem> pair = ReadTemplate(Property(element, "pair"), special, false);
                    return new TemplatePostProcessor(single, pair, special);
                }

                case "BertProcessing":
                case "RobertaProcessing":
                    return new BertPostProcessor(ReadToken(element, "sep"), ReadToken(element, "cls"), type == "RobertaProcessing",
                                                 Boolean(element, "trim_offsets", true), Boolean(element, "add_prefix_space", true));
                case "ByteLevel":
                    return new ByteLevelPostProcessor(Boolean(element, "add_prefix_space", true), Boolean(element, "trim_offsets", true), Boolean(element, "use_regex", true));
                case "Sequence":
                    return new SequencePostProcessor(Array(element, "processors").Select(ReadPostProcessor).ToList());
                default:
                    throw Unsupported("post-processor", type);
            }
        }

        private static (string Token, int Id) ReadToken(JsonElement element, string name)
        {
            JsonElement token = Property(element, name) ?? throw new InvalidDataException($"The {Type(element)} has no {name} token");
            if (token.ValueKind != JsonValueKind.Array || token.GetArrayLength() != 2) throw new InvalidDataException($"The {name} token is not [token, id]");
            return (token[0].GetString(), token[1].GetInt32());
        }

        private static List<TemplateItem> ReadTemplate(JsonElement? element, Dictionary<string, (IReadOnlyList<string> Tokens, IReadOnlyList<int> Ids)> special,
                                                       bool single)
        {
            var items = new List<TemplateItem>();
            if (!element.HasValue) return items;

            foreach (JsonElement item in element.Value.EnumerateArray())
            {
                if (Property(item, "Sequence") is { } sequence)
                {
                    string id = String(sequence, "id", "A");
                    if (single && id != "A") throw new InvalidDataException("The template of single texts can only hold the sequence A");
                    items.Add(new TemplateItem(true, id, Integer(sequence, "type_id", 0)));
                }
                else if (Property(item, "SpecialToken") is { } token)
                {
                    string id = String(token, "id", null) ?? throw new InvalidDataException("A special token of the template has no id");
                    if (!special.ContainsKey(id)) throw new InvalidDataException($"The template uses the special token '{id}', which it does not define");
                    items.Add(new TemplateItem(false, id, Integer(token, "type_id", 0)));
                }
                else
                {
                    throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture, $"The template item {item.GetRawText()} is not supported"));
                }
            }

            return items;
        }
    }
}
