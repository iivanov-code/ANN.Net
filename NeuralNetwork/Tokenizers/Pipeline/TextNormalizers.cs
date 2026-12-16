using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// First step of a tokenizer: cleans up the text (case, accents, Unicode forms) before it is split into words
    /// </summary>
    internal abstract class TextNormalizer
    {
        public abstract string Normalize(string text);

        /// <summary>
        /// Like <see cref="Normalize(string)"/>; <paramref name="atStart"/> becomes false when the first character of the
        /// result no longer comes from the first character of the input (the normalizer removed it)
        /// </summary>
        public virtual string Normalize(string text, ref bool atStart) => Normalize(text);

        /// <summary>
        /// Whether the first code point of <paramref name="text"/> is one that <paramref name="removed"/> selects
        /// </summary>
        protected static bool FirstRemoved(string text, Func<int, bool> removed) => text.Length > 0 && removed(TextRules.CodePointAt(text, 0, out _));

        /// <summary>
        /// Writes the normalizer in the tokenizer.json format
        /// </summary>
        public abstract void Write(Utf8JsonWriter writer);

        protected static void Start(Utf8JsonWriter writer, string type)
        {
            writer.WriteStartObject();
            writer.WriteString("type", type);
        }
    }

    /// <summary>
    /// BERT's cleaning: control characters removed, white space made a space, CJK ideographs surrounded by spaces,
    /// accents stripped and lower case
    /// </summary>
    internal sealed class BertNormalizer : TextNormalizer
    {
        public BertNormalizer(bool cleanText, bool handleChineseCharacters, bool? stripAccents, bool lowercase)
        {
            CleanText = cleanText;
            HandleChineseCharacters = handleChineseCharacters;
            StripAccents = stripAccents;
            Lowercase = lowercase;
        }

        public bool CleanText { get; }

        public bool HandleChineseCharacters { get; }

        public bool? StripAccents { get; }

        public bool Lowercase { get; }

        public override string Normalize(string text, ref bool atStart)
        {
            if (CleanText && FirstRemoved(text, IsRemoved)) atStart = false;
            string result = Normalize(text);
            if (StripAccents ?? Lowercase)
            {
                string decomposed = text.Length == 0 ? text : TextRules.Normalize(text, NormalizationForm.FormD);
                if (FirstRemoved(decomposed, x => TextRules.Category(x) == UnicodeCategory.NonSpacingMark)) atStart = false;
            }

            return result;
        }

        private static bool IsRemoved(int codePoint) => codePoint == 0 || codePoint == 0xFFFD || TextRules.IsControl(codePoint);

        public override string Normalize(string text)
        {
            if (CleanText || HandleChineseCharacters)
            {
                var builder = new StringBuilder(text.Length);
                for (int i = 0; i < text.Length;)
                {
                    int codePoint = TextRules.CodePointAt(text, i, out int length);
                    if (CleanText && IsRemoved(codePoint))
                    {
                        // removed
                    }
                    else if (CleanText && TextRules.IsWhitespace(codePoint))
                    {
                        builder.Append(' ');
                    }
                    else if (HandleChineseCharacters && TextRules.IsChinese(codePoint))
                    {
                        builder.Append(' ').Append(text, i, length).Append(' ');
                    }
                    else
                    {
                        builder.Append(text, i, length);
                    }

                    i += length;
                }

                text = builder.ToString();
            }

            if (StripAccents ?? Lowercase) text = TextRules.StripMarks(text, x => TextRules.Category(x) == UnicodeCategory.NonSpacingMark);
            if (Lowercase) text = TextRules.Lowercase(text);
            return text;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "BertNormalizer");
            writer.WriteBoolean("clean_text", CleanText);
            writer.WriteBoolean("handle_chinese_chars", HandleChineseCharacters);
            if (StripAccents.HasValue) writer.WriteBoolean("strip_accents", StripAccents.Value);
            else writer.WriteNull("strip_accents");
            writer.WriteBoolean("lowercase", Lowercase);
            writer.WriteEndObject();
        }
    }

    internal sealed class LowercaseNormalizer : TextNormalizer
    {
        public override string Normalize(string text) => TextRules.Lowercase(text);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Lowercase");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// NFC, NFD, NFKC or NFKD
    /// </summary>
    internal sealed class UnicodeFormNormalizer : TextNormalizer
    {
        public UnicodeFormNormalizer(NormalizationForm form)
        {
            Form = form;
        }

        public NormalizationForm Form { get; }

        public override string Normalize(string text) => TextRules.Normalize(text, Form);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, Name(Form));
            writer.WriteEndObject();
        }

        public static string Name(NormalizationForm form) => form switch
        {
            NormalizationForm.FormC => "NFC",
            NormalizationForm.FormD => "NFD",
            NormalizationForm.FormKC => "NFKC",
            NormalizationForm.FormKD => "NFKD",
            _ => throw new ArgumentOutOfRangeException(nameof(form))
        };
    }

    /// <summary>
    /// Removes every combining mark (it does not decompose the text first)
    /// </summary>
    internal sealed class StripAccentsNormalizer : TextNormalizer
    {
        public override string Normalize(string text, ref bool atStart)
        {
            if (FirstRemoved(text, TextRules.IsMark)) atStart = false;
            return Normalize(text);
        }

        public override string Normalize(string text)
        {
            var builder = new StringBuilder(text.Length);
            for (int i = 0; i < text.Length;)
            {
                int codePoint = TextRules.CodePointAt(text, i, out int length);
                if (!TextRules.IsMark(codePoint)) builder.Append(text, i, length);
                i += length;
            }

            return builder.ToString();
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "StripAccents");
            writer.WriteEndObject();
        }
    }

    internal sealed class ReplaceNormalizer : TextNormalizer
    {
        public ReplaceNormalizer(TextPattern pattern, string content)
        {
            Pattern = pattern;
            Content = content;
        }

        public TextPattern Pattern { get; }

        public string Content { get; }

        public override string Normalize(string text) => Pattern.Replace(text, Content);

        public override string Normalize(string text, ref bool atStart)
        {
            if (Content.Length == 0)
            {
                List<(int Start, int End, bool Match)> matches = Pattern.FindMatches(text);
                if (matches.Count > 0 && matches[0].Match && matches[0].End > 0) atStart = false;
            }

            return Normalize(text);
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Replace");
            writer.WritePropertyName("pattern");
            Pattern.Write(writer);
            writer.WriteString("content", Content);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Puts a string before every text that is not empty
    /// </summary>
    internal sealed class PrependNormalizer : TextNormalizer
    {
        public PrependNormalizer(string prefix)
        {
            Prefix = prefix;
        }

        public string Prefix { get; }

        public override string Normalize(string text) => text.Length == 0 ? text : Prefix + text;

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Prepend");
            writer.WriteString("prepend", Prefix);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Removes the white space at the start and/or at the end
    /// </summary>
    internal sealed class StripNormalizer : TextNormalizer
    {
        public StripNormalizer(bool left, bool right)
        {
            Left = left;
            Right = right;
        }

        public bool Left { get; }

        public bool Right { get; }

        public override string Normalize(string text, ref bool atStart)
        {
            if (Left && FirstRemoved(text, TextRules.IsWhitespace)) atStart = false;
            return Normalize(text);
        }

        public override string Normalize(string text)
        {
            int start = 0, end = text.Length;
            if (Left)
            {
                while (start < end && TextRules.IsWhitespace(TextRules.CodePointAt(text, start, out int length))) start += length;
            }

            if (Right)
            {
                while (end > start && TextRules.IsWhitespace(text[end - 1])) end--;
            }

            return text.Substring(start, end - start);
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Strip");
            writer.WriteBoolean("strip_left", Left);
            writer.WriteBoolean("strip_right", Right);
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// The cleaning of neural machine translation: control characters removed, special spaces made spaces
    /// </summary>
    internal sealed class NmtNormalizer : TextNormalizer
    {
        public override string Normalize(string text, ref bool atStart)
        {
            if (FirstRemoved(text, IsRemoved)) atStart = false;
            return Normalize(text);
        }

        private static bool IsRemoved(int c) => c is >= 0x01 and <= 0x08 or 0x0B or >= 0x0E and <= 0x1F or 0x7F or 0x8F or 0x9F;

        public override string Normalize(string text)
        {
            var builder = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (IsRemoved(c)) continue;

                bool space = c is '\u0009' or '\u000A' or '\u000C' or '\u000D' or '\u1680' or >= '\u200B' and <= '\u200F'
                    or '\u2028' or '\u2029' or '\u2581' or '\uFEFF' or '\uFFFD';
                builder.Append(space ? ' ' : c);
            }

            return builder.ToString();
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Nmt");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Maps every byte of the UTF-8 form of the text to its printable character, as the byte-level pre-tokenizer does
    /// </summary>
    internal sealed class ByteLevelNormalizer : TextNormalizer
    {
        public override string Normalize(string text) => ByteLevelAlphabet.Encode(text);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "ByteLevel");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// The rules of a SentencePiece model in the tokenizers library: every grapheme shorter than 6 UTF-8 bytes is
    /// replaced whole when a rule starts it, otherwise every character is replaced on its own
    /// </summary>
    internal sealed class PrecompiledNormalizer : TextNormalizer
    {
        public PrecompiledNormalizer(byte[] charsMap)
        {
            CharsMap = new PrecompiledCharsMap(charsMap);
        }

        public PrecompiledCharsMap CharsMap { get; }

        public override string Normalize(string text, ref bool atStart)
        {
            string result = Normalize(text);
            if (text.Length > 0)
            {
                // the first grapheme or character replaced by nothing
                TextElementEnumerator graphemes = StringInfo.GetTextElementEnumerator(text);
                graphemes.MoveNext();
                string first = Normalize(graphemes.GetTextElement());
                if (first.Length == 0) atStart = false;
            }

            return result;
        }

        public override string Normalize(string text)
        {
            var builder = new StringBuilder(text.Length);
            TextElementEnumerator graphemes = StringInfo.GetTextElementEnumerator(text);
            while (graphemes.MoveNext())
            {
                string grapheme = graphemes.GetTextElement();
                if (Encoding.UTF8.GetByteCount(grapheme) < 6 && Transform(grapheme, builder)) continue;

                for (int i = 0; i < grapheme.Length;)
                {
                    int length = TextRules.CodePointLength(grapheme, i);
                    string character = grapheme.Substring(i, length);
                    if (!Transform(character, builder)) builder.Append(character);
                    i += length;
                }
            }

            return builder.ToString();
        }

        /// <summary>
        /// Appends the replacement of the shortest rule that starts <paramref name="part"/>; false when none does
        /// </summary>
        private bool Transform(string part, StringBuilder builder)
        {
            List<(int Length, int Value)> results = CharsMap.CommonPrefixSearch(Encoding.UTF8.GetBytes(part));
            if (results.Count == 0) return false;

            builder.Append(Encoding.UTF8.GetString(CharsMap.Replacement(results[0].Value)));
            return true;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Precompiled");
            writer.WriteString("precompiled_charsmap", Convert.ToBase64String(CharsMap.Data));
            writer.WriteEndObject();
        }
    }

    internal sealed class SequenceNormalizer : TextNormalizer
    {
        public SequenceNormalizer(IReadOnlyList<TextNormalizer> normalizers)
        {
            Normalizers = normalizers;
        }

        public IReadOnlyList<TextNormalizer> Normalizers { get; }

        public override string Normalize(string text) => Normalizers.Aggregate(text, (current, normalizer) => normalizer.Normalize(current));

        public override string Normalize(string text, ref bool atStart)
        {
            foreach (TextNormalizer normalizer in Normalizers) text = normalizer.Normalize(text, ref atStart);
            return text;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Sequence");
            writer.WriteStartArray("normalizers");
            foreach (TextNormalizer normalizer in Normalizers) normalizer.Write(writer);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// The normalizer of a SentencePiece model file: the precompiled rules (longest match first, user-defined symbols
    /// kept as they are), white space collapsed and trimmed, a space put before the text and spaces written as "▁"
    /// </summary>
    internal sealed class SentencePieceNormalizer : TextNormalizer
    {
        public const string Type = "SentencePiece";
        private const string SpaceSymbol = "\u2581";

        private readonly byte[][] userDefined;

        public SentencePieceNormalizer(byte[] charsMap, bool addDummyPrefix, bool removeExtraWhitespaces, bool escapeWhitespaces,
                                       IReadOnlyList<string> userDefinedSymbols)
        {
            CharsMap = charsMap == null || charsMap.Length == 0 ? null : new PrecompiledCharsMap(charsMap);
            AddDummyPrefix = addDummyPrefix;
            RemoveExtraWhitespaces = removeExtraWhitespaces;
            EscapeWhitespaces = escapeWhitespaces;
            UserDefinedSymbols = userDefinedSymbols ?? Array.Empty<string>();
            userDefined = UserDefinedSymbols.Where(x => x.Length > 0).Select(Encoding.UTF8.GetBytes).ToArray();
        }

        public PrecompiledCharsMap CharsMap { get; }

        public bool AddDummyPrefix { get; }

        public bool RemoveExtraWhitespaces { get; }

        public bool EscapeWhitespaces { get; }

        public IReadOnlyList<string> UserDefinedSymbols { get; }

        public override string Normalize(string text)
        {
            ReadOnlySpan<byte> input = Encoding.UTF8.GetBytes(text);
            var output = new List<byte>(input.Length + 8);
            if (input.Length == 0) return string.Empty;

            byte[] space = EscapeWhitespaces ? Encoding.UTF8.GetBytes(SpaceSymbol) : new[] { (byte)' ' };
            if (RemoveExtraWhitespaces)
            {
                while (input.Length > 0)
                {
                    (byte[] piece, int consumed) = NormalizePrefix(input);
                    if (!(piece.Length == 1 && piece[0] == (byte)' ')) break;
                    input = input.Slice(consumed);
                }
            }

            if (input.Length == 0) return string.Empty;
            if (AddDummyPrefix) output.AddRange(space);

            bool previousSpace = RemoveExtraWhitespaces;
            while (input.Length > 0)
            {
                (byte[] piece, int consumed) = NormalizePrefix(input);
                ReadOnlySpan<byte> normalized = piece;
                while (previousSpace && normalized.Length > 0 && normalized[0] == (byte)' ') normalized = normalized.Slice(1);

                if (normalized.Length > 0)
                {
                    foreach (byte b in normalized)
                    {
                        if (EscapeWhitespaces && b == (byte)' ') output.AddRange(space);
                        else output.Add(b);
                    }

                    previousSpace = normalized[^1] == (byte)' ';
                }

                input = input.Slice(consumed);
                if (!RemoveExtraWhitespaces) previousSpace = false;
            }

            if (RemoveExtraWhitespaces)
            {
                while (output.Count >= space.Length && output.Skip(output.Count - space.Length).SequenceEqual(space)) output.RemoveRange(output.Count - space.Length, space.Length);
            }

            return Encoding.UTF8.GetString(output.ToArray());
        }

        /// <summary>
        /// The normalized form of the start of <paramref name="input"/> and how many bytes it replaces
        /// </summary>
        private (byte[] Piece, int Consumed) NormalizePrefix(ReadOnlySpan<byte> input)
        {
            int longestUser = 0;
            foreach (byte[] symbol in userDefined)
            {
                if (symbol.Length > longestUser && input.StartsWith(symbol)) longestUser = symbol.Length;
            }

            if (longestUser > 0) return (input.Slice(0, longestUser).ToArray(), longestUser);

            if (CharsMap != null)
            {
                int longest = 0, value = 0;
                foreach (var (length, candidate) in CharsMap.CommonPrefixSearch(input))
                {
                    if (length > longest)
                    {
                        longest = length;
                        value = candidate;
                    }
                }

                if (longest > 0) return (CharsMap.Replacement(value).ToArray(), longest);
            }

            int characterLength = Utf8Length(input);
            return characterLength > 0 ? (input.Slice(0, characterLength).ToArray(), characterLength) : ("\uFFFD"u8.ToArray(), 1);
        }

        /// <summary>
        /// Length of the UTF-8 character at the start; 0 when it is malformed
        /// </summary>
        private static int Utf8Length(ReadOnlySpan<byte> input)
        {
            System.Buffers.OperationStatus status = Rune.DecodeFromUtf8(input, out _, out int consumed);
            return status == System.Buffers.OperationStatus.Done ? consumed : 0;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, Type);
            if (CharsMap != null) writer.WriteString("precompiled_charsmap", Convert.ToBase64String(CharsMap.Data));
            writer.WriteBoolean("add_dummy_prefix", AddDummyPrefix);
            writer.WriteBoolean("remove_extra_whitespaces", RemoveExtraWhitespaces);
            writer.WriteBoolean("escape_whitespaces", EscapeWhitespaces);
            writer.WriteStartArray("user_defined_symbols");
            foreach (string symbol in UserDefinedSymbols) writer.WriteStringValue(symbol);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }
}
