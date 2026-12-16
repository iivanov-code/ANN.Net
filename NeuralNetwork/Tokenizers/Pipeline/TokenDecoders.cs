using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Last step of decoding: turns the token strings back into text; the results of the chain are concatenated
    /// </summary>
    internal abstract class TokenDecoder
    {
        public abstract List<string> DecodeChain(List<string> tokens);

        public abstract void Write(Utf8JsonWriter writer);

        protected static void Start(Utf8JsonWriter writer, string type)
        {
            writer.WriteStartObject();
            writer.WriteString("type", type);
        }
    }

    /// <summary>
    /// Joins the pieces of a word by removing their continuation prefix and puts spaces between words
    /// </summary>
    internal sealed class WordPieceDecoder : TokenDecoder
    {
        public WordPieceDecoder(string prefix, bool cleanup)
        {
            Prefix = prefix;
            Cleanup = cleanup;
        }

        public string Prefix { get; }

        public bool Cleanup { get; }

        public override List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                string token = tokens[i];
                if (i != 0)
                {
                    token = token.StartsWith(Prefix, StringComparison.Ordinal) ? token.Substring(Prefix.Length) : " " + token;
                }

                result.Add(Cleanup ? CleanUp(token) : token);
            }

            return result;
        }

        /// <summary>
        /// Removes the spaces that the word splitting put before punctuation and contractions
        /// </summary>
        public static string CleanUp(string text) => text
            .Replace(" .", ".", StringComparison.Ordinal)
            .Replace(" ?", "?", StringComparison.Ordinal)
            .Replace(" !", "!", StringComparison.Ordinal)
            .Replace(" ,", ",", StringComparison.Ordinal)
            .Replace(" ' ", "'", StringComparison.Ordinal)
            .Replace(" n't", "n't", StringComparison.Ordinal)
            .Replace(" 'm", "'m", StringComparison.Ordinal)
            .Replace(" do not", " don't", StringComparison.Ordinal)
            .Replace(" 's", "'s", StringComparison.Ordinal)
            .Replace(" 've", "'ve", StringComparison.Ordinal)
            .Replace(" 're", "'re", StringComparison.Ordinal);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "WordPiece");
            writer.WriteString("prefix", Prefix);
            writer.WriteBoolean("cleanup", Cleanup);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Turns the characters of byte-level tokens back into their bytes and the bytes into text
    /// </summary>
    internal sealed class ByteLevelDecoder : TokenDecoder
    {
        public ByteLevelDecoder(bool addPrefixSpace, bool trimOffsets, bool useRegex)
        {
            AddPrefixSpace = addPrefixSpace;
            TrimOffsets = trimOffsets;
            UseRegex = useRegex;
        }

        public bool AddPrefixSpace { get; }

        public bool TrimOffsets { get; }

        public bool UseRegex { get; }

        public override List<string> DecodeChain(List<string> tokens)
        {
            var bytes = new List<byte>();
            foreach (string token in tokens)
            {
                // a token with a character outside the byte alphabet (an added token) is taken as it is
                if (!ByteLevelAlphabet.TryDecode(token, bytes)) bytes.AddRange(Encoding.UTF8.GetBytes(token));
            }

            return new List<string> { Encoding.UTF8.GetString(bytes.ToArray()) };
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "ByteLevel");
            writer.WriteBoolean("add_prefix_space", AddPrefixSpace);
            writer.WriteBoolean("trim_offsets", TrimOffsets);
            writer.WriteBoolean("use_regex", UseRegex);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Turns the replacement character back into spaces; in the first token it is dropped, as the pre-tokenizer put it
    /// there
    /// </summary>
    internal sealed class MetaspaceDecoder : TokenDecoder
    {
        public MetaspaceDecoder(char replacement, PrependScheme prependScheme, bool split)
        {
            Replacement = replacement;
            Prepend = prependScheme;
            SplitWords = split;
        }

        public char Replacement { get; }

        public PrependScheme Prepend { get; }

        public bool SplitWords { get; }

        public override List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            for (int i = 0; i < tokens.Count; i++)
            {
                var builder = new StringBuilder(tokens[i].Length);
                foreach (char c in tokens[i])
                {
                    if (c != Replacement) builder.Append(c);
                    else if (i != 0 || Prepend == PrependScheme.Never) builder.Append(' ');
                }

                result.Add(builder.ToString());
            }

            return result;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Metaspace");
            MetaspacePreTokenizer.WriteFields(writer, Replacement, Prepend, SplitWords);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Replaces the end-of-word suffix by a space (by nothing in the last token)
    /// </summary>
    internal sealed class BpeSuffixDecoder : TokenDecoder
    {
        public BpeSuffixDecoder(string suffix)
        {
            Suffix = suffix;
        }

        public string Suffix { get; }

        public override List<string> DecodeChain(List<string> tokens) =>
            tokens.Select((token, i) => Suffix.Length == 0 ? token : token.Replace(Suffix, i == tokens.Count - 1 ? string.Empty : " ", StringComparison.Ordinal)).ToList();

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "BPEDecoder");
            writer.WriteString("suffix", Suffix);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Turns runs of byte tokens &lt;0xXX&gt; into the text of their bytes, or into one U+FFFD per byte when they are
    /// not valid UTF-8
    /// </summary>
    internal sealed class ByteFallbackDecoder : TokenDecoder
    {
        private static readonly UTF8Encoding Strict = new UTF8Encoding(false, true);

        public override List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            var bytes = new List<byte>();
            foreach (string token in tokens)
            {
                if (TryParseByte(token, out byte value))
                {
                    bytes.Add(value);
                    continue;
                }

                Flush(bytes, result);
                result.Add(token);
            }

            Flush(bytes, result);
            return result;
        }

        /// <summary>
        /// &lt;0xXX&gt; with two hexadecimal digits
        /// </summary>
        public static bool TryParseByte(string token, out byte value)
        {
            value = 0;
            return token.Length == 6 && token.StartsWith("<0x", StringComparison.Ordinal) && token[5] == '>'
                   && byte.TryParse(token.AsSpan(3, 2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out value);
        }

        public static string ByteToken(byte value) => string.Create(CultureInfo.InvariantCulture, $"<0x{value:X2}>");

        private static void Flush(List<byte> bytes, List<string> result)
        {
            if (bytes.Count == 0) return;

            try
            {
                result.Add(Strict.GetString(bytes.ToArray()));
            }
            catch (DecoderFallbackException)
            {
                for (int i = 0; i < bytes.Count; i++) result.Add("\uFFFD");
            }

            bytes.Clear();
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "ByteFallback");
            writer.WriteEndObject();
        }
    }

    internal sealed class FuseDecoder : TokenDecoder
    {
        public override List<string> DecodeChain(List<string> tokens) => new List<string> { string.Concat(tokens) };

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Fuse");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Removes up to <see cref="Start"/> leading and <see cref="Stop"/> trailing occurrences of a character from every
    /// token
    /// </summary>
    internal sealed class StripDecoder : TokenDecoder
    {
        public StripDecoder(char content, int start, int stop)
        {
            Content = content;
            Start = start;
            Stop = stop;
        }

        public char Content { get; }

        public new int Start { get; }

        public int Stop { get; }

        public override List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            foreach (string token in tokens)
            {
                int startCut = 0;
                while (startCut < Start && startCut < token.Length && token[startCut] == Content) startCut++;

                int stopCut = token.Length;
                for (int i = 0; i < Stop && stopCut > 0 && token[stopCut - 1] == Content; i++) stopCut--;

                result.Add(stopCut > startCut ? token.Substring(startCut, stopCut - startCut) : string.Empty);
            }

            return result;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            TokenDecoder.Start(writer, "Strip");
            writer.WriteString("content", Content.ToString());
            writer.WriteNumber("start", Start);
            writer.WriteNumber("stop", Stop);
            writer.WriteEndObject();
        }
    }

    internal sealed class ReplaceDecoder : TokenDecoder
    {
        public ReplaceDecoder(TextPattern pattern, string content)
        {
            Pattern = pattern;
            Content = content;
        }

        public TextPattern Pattern { get; }

        public string Content { get; }

        public override List<string> DecodeChain(List<string> tokens) => tokens.Select(x => Pattern.Replace(x, Content)).ToList();

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Replace");
            writer.WritePropertyName("pattern");
            Pattern.Write(writer);
            writer.WriteString("content", Content);
            writer.WriteEndObject();
        }
    }

    internal sealed class SequenceDecoder : TokenDecoder
    {
        public SequenceDecoder(IReadOnlyList<TokenDecoder> decoders)
        {
            Decoders = decoders;
        }

        public IReadOnlyList<TokenDecoder> Decoders { get; }

        public override List<string> DecodeChain(List<string> tokens) => Decoders.Aggregate(tokens, (current, decoder) => decoder.DecodeChain(current));

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Sequence");
            writer.WriteStartArray("decoders");
            foreach (TokenDecoder decoder in Decoders) decoder.Write(writer);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Decoding of SentencePiece model files: control tokens vanish, the unknown token shows as its surface (" ⁇ "),
    /// byte tokens become their text, "▁" becomes a space and the space the normalizer put before the text is removed
    /// </summary>
    internal sealed class SentencePieceDecoder : TokenDecoder
    {
        public const string Type = "SentencePiece";
        public const string DefaultUnknownSurface = " \u2047 ";

        private readonly TokenVocabulary vocabulary;
        private readonly IReadOnlyList<PieceType> types;

        public SentencePieceDecoder(TokenVocabulary vocabulary, IReadOnlyList<PieceType> types, string unknownSurface, bool addDummyPrefix,
                                    bool removeExtraWhitespaces)
        {
            this.vocabulary = vocabulary;
            this.types = types;
            UnknownSurface = unknownSurface ?? DefaultUnknownSurface;
            AddDummyPrefix = addDummyPrefix;
            RemoveExtraWhitespaces = removeExtraWhitespaces;
        }

        public string UnknownSurface { get; }

        public bool AddDummyPrefix { get; }

        public bool RemoveExtraWhitespaces { get; }

        public override List<string> DecodeChain(List<string> tokens)
        {
            var result = new List<string>(tokens.Count);
            var bytes = new List<byte>();
            bool atStart = true;
            foreach (string token in tokens)
            {
                PieceType type = vocabulary.TryGetId(token, out int id) && id < types.Count ? types[id] : PieceType.Normal;
                if (type == PieceType.Byte && ByteFallbackDecoder.TryParseByte(token, out byte value))
                {
                    bytes.Add(value);
                    continue;
                }

                FlushBytes(bytes, result);
                if (type == PieceType.Control)
                {
                    continue;
                }

                if (type == PieceType.Unknown)
                {
                    result.Add(UnknownSurface);
                    atStart = false;
                    continue;
                }

                string piece = token;
                bool consumed = false;
                if (atStart && (AddDummyPrefix || RemoveExtraWhitespaces) && piece.StartsWith(TextRules.MetaSpace))
                {
                    piece = piece.Substring(1);
                    consumed = !RemoveExtraWhitespaces;
                }

                piece = piece.Replace(TextRules.MetaSpace, ' ');
                result.Add(piece);
                if (atStart && (piece.Length > 0 || consumed)) atStart = false;
            }

            FlushBytes(bytes, result);
            return result;
        }

        /// <summary>
        /// The text of the bytes, one U+FFFD for every byte that is not part of a valid UTF-8 character
        /// </summary>
        private static void FlushBytes(List<byte> bytes, List<string> result)
        {
            if (bytes.Count == 0) return;

            var builder = new StringBuilder();
            ReadOnlySpan<byte> rest = bytes.ToArray();
            while (rest.Length > 0)
            {
                if (Rune.DecodeFromUtf8(rest, out Rune rune, out int consumed) == System.Buffers.OperationStatus.Done)
                {
                    builder.Append(rune.ToString());
                    rest = rest.Slice(consumed);
                }
                else
                {
                    builder.Append('\uFFFD');
                    rest = rest.Slice(1);
                }
            }

            result.Add(builder.ToString());
            bytes.Clear();
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, Type);
            writer.WriteString("unk_surface", UnknownSurface);
            writer.WriteBoolean("add_dummy_prefix", AddDummyPrefix);
            writer.WriteBoolean("remove_extra_whitespaces", RemoveExtraWhitespaces);
            writer.WriteEndObject();
        }
    }
}
