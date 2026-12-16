using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Second step of a tokenizer: splits the normalized text into words, which the model then splits into tokens
    /// independently of each other
    /// </summary>
    internal abstract class PreTokenizer
    {
        public List<PreToken> PreTokenize(string text, bool atStart) => Apply(new List<PreToken> { new PreToken(text, atStart) });

        public List<PreToken> Apply(List<PreToken> pieces)
        {
            var output = new List<PreToken>(pieces.Count);
            foreach (PreToken piece in pieces) Split(piece, output);
            return output;
        }

        protected abstract void Split(PreToken piece, List<PreToken> output);

        public abstract void Write(Utf8JsonWriter writer);

        protected static void Start(Utf8JsonWriter writer, string type)
        {
            writer.WriteStartObject();
            writer.WriteString("type", type);
        }
    }

    /// <summary>
    /// BERT's words: split at white space, which is removed, and around every punctuation character
    /// </summary>
    internal sealed class BertPreTokenizer : PreTokenizer
    {
        protected override void Split(PreToken piece, List<PreToken> output)
        {
            var words = new List<PreToken>();
            TextPattern.Split(piece, TextPattern.FindMatches(piece.Text, TextRules.IsWhitespace), SplitBehavior.Removed, false, words);
            foreach (PreToken word in words)
            {
                TextPattern.Split(word, TextPattern.FindMatches(word.Text, TextRules.IsBertPunctuation), SplitBehavior.Isolated, false, output);
            }
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "BertPreTokenizer");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Runs of word characters and runs of other characters except white space
    /// </summary>
    internal sealed class WhitespacePreTokenizer : PreTokenizer
    {
        private static readonly TextPattern Words = TextPattern.FromRegex(@"[\p{L}\p{M}\p{Nd}\p{Pc}]+|[^\p{L}\p{M}\p{Nd}\p{Pc}\s]+");

        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, Words.FindMatches(piece.Text), SplitBehavior.Removed, true, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Whitespace");
            writer.WriteEndObject();
        }
    }

    internal sealed class WhitespaceSplitPreTokenizer : PreTokenizer
    {
        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, TextPattern.FindMatches(piece.Text, TextRules.IsWhitespace), SplitBehavior.Removed, false, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "WhitespaceSplit");
            writer.WriteEndObject();
        }
    }

    internal enum PrependScheme
    {
        Always,
        First,
        Never
    }

    /// <summary>
    /// SentencePiece's spaces: every space becomes the replacement character ("▁"), which is also put before the text,
    /// and the text is split before every replacement character
    /// </summary>
    internal sealed class MetaspacePreTokenizer : PreTokenizer
    {
        public MetaspacePreTokenizer(char replacement, PrependScheme prependScheme, bool split)
        {
            Replacement = replacement;
            Prepend = prependScheme;
            SplitWords = split;
        }

        public char Replacement { get; }

        public PrependScheme Prepend { get; }

        public bool SplitWords { get; }

        protected override void Split(PreToken piece, List<PreToken> output)
        {
            string text = piece.Text.Replace(' ', Replacement);
            bool prepend = Prepend == PrependScheme.Always || (Prepend == PrependScheme.First && piece.AtStart);
            if (prepend && !text.StartsWith(Replacement)) text = Replacement + text;

            var replaced = new PreToken(text, piece.AtStart);
            if (!SplitWords)
            {
                if (text.Length > 0) output.Add(replaced);
                return;
            }

            TextPattern.Split(replaced, TextPattern.FindMatches(text, x => x == Replacement), SplitBehavior.MergedWithNext, false, output);
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Metaspace");
            WriteFields(writer, Replacement, Prepend, SplitWords);
            writer.WriteEndObject();
        }

        public static void WriteFields(Utf8JsonWriter writer, char replacement, PrependScheme prepend, bool split)
        {
            writer.WriteString("replacement", replacement.ToString());
            writer.WriteString("prepend_scheme", prepend.ToString().ToLowerInvariant());
            writer.WriteBoolean("split", split);
        }
    }

    /// <summary>
    /// GPT-2's words (contractions, letters, numbers, other characters, white space; each with the space before it),
    /// each written with one printable character per UTF-8 byte
    /// </summary>
    internal sealed class ByteLevelPreTokenizer : PreTokenizer
    {
        public const string Gpt2Pattern = @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        private static readonly TextPattern Words = TextPattern.FromRegex(Gpt2Pattern);

        public ByteLevelPreTokenizer(bool addPrefixSpace, bool useRegex, bool trimOffsets)
        {
            AddPrefixSpace = addPrefixSpace;
            UseRegex = useRegex;
            TrimOffsets = trimOffsets;
        }

        public bool AddPrefixSpace { get; }

        public bool UseRegex { get; }

        public bool TrimOffsets { get; }

        protected override void Split(PreToken piece, List<PreToken> output)
        {
            string text = piece.Text;
            if (AddPrefixSpace && !text.StartsWith(' ')) text = " " + text;

            var words = new List<PreToken>();
            var prefixed = new PreToken(text, piece.AtStart);
            if (UseRegex) TextPattern.Split(prefixed, Words.FindMatches(text), SplitBehavior.Isolated, false, words);
            else if (text.Length > 0) words.Add(prefixed);

            foreach (PreToken word in words) output.Add(new PreToken(ByteLevelAlphabet.Encode(word.Text), word.AtStart));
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

    internal sealed class SplitPreTokenizer : PreTokenizer
    {
        public SplitPreTokenizer(TextPattern pattern, SplitBehavior behavior, bool invert)
        {
            Pattern = pattern;
            Behavior = behavior;
            Invert = invert;
        }

        public TextPattern Pattern { get; }

        public SplitBehavior Behavior { get; }

        public bool Invert { get; }

        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, Pattern.FindMatches(piece.Text), Behavior, Invert, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Split");
            writer.WritePropertyName("pattern");
            Pattern.Write(writer);
            writer.WriteString("behavior", TextPattern.BehaviorName(Behavior));
            writer.WriteBoolean("invert", Invert);
            writer.WriteEndObject();
        }
    }

    internal sealed class PunctuationPreTokenizer : PreTokenizer
    {
        public PunctuationPreTokenizer(SplitBehavior behavior)
        {
            Behavior = behavior;
        }

        public SplitBehavior Behavior { get; }

        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, TextPattern.FindMatches(piece.Text, TextRules.IsBertPunctuation), Behavior, false, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Punctuation");
            writer.WriteString("behavior", TextPattern.BehaviorName(Behavior));
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Numbers apart from the rest, as runs or one digit each
    /// </summary>
    internal sealed class DigitsPreTokenizer : PreTokenizer
    {
        public DigitsPreTokenizer(bool individualDigits)
        {
            IndividualDigits = individualDigits;
        }

        public bool IndividualDigits { get; }

        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, TextPattern.FindMatches(piece.Text, TextRules.IsNumeric),
                              IndividualDigits ? SplitBehavior.Isolated : SplitBehavior.Contiguous, false, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Digits");
            writer.WriteBoolean("individual_digits", IndividualDigits);
            writer.WriteEndObject();
        }
    }

    internal sealed class CharDelimiterPreTokenizer : PreTokenizer
    {
        public CharDelimiterPreTokenizer(int delimiter)
        {
            Delimiter = delimiter;
        }

        public int Delimiter { get; }

        protected override void Split(PreToken piece, List<PreToken> output) =>
            TextPattern.Split(piece, TextPattern.FindMatches(piece.Text, x => x == Delimiter), SplitBehavior.Removed, false, output);

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "CharDelimiterSplit");
            writer.WriteString("delimiter", char.ConvertFromUtf32(Delimiter));
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Pieces of a fixed number of characters
    /// </summary>
    internal sealed class FixedLengthPreTokenizer : PreTokenizer
    {
        public FixedLengthPreTokenizer(int length)
        {
            if (length < 1) throw new NotSupportedException("A fixed-length pre-tokenizer needs a length of at least 1");
            Length = length;
        }

        public int Length { get; }

        protected override void Split(PreToken piece, List<PreToken> output)
        {
            string text = piece.Text;
            for (int start = 0; start < text.Length;)
            {
                int end = start;
                for (int count = 0; count < Length && end < text.Length; count++) end += TextRules.CodePointLength(text, end);
                output.Add(new PreToken(text.Substring(start, end - start), piece.AtStart && start == 0));
                start = end;
            }
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "FixedLength");
            writer.WriteNumber("length", Length);
            writer.WriteEndObject();
        }
    }

    internal sealed class SequencePreTokenizer : PreTokenizer
    {
        public SequencePreTokenizer(IReadOnlyList<PreTokenizer> preTokenizers)
        {
            PreTokenizers = preTokenizers;
        }

        public IReadOnlyList<PreTokenizer> PreTokenizers { get; }

        protected override void Split(PreToken piece, List<PreToken> output)
        {
            var pieces = new List<PreToken> { piece };
            foreach (PreTokenizer preTokenizer in PreTokenizers) pieces = preTokenizer.Apply(pieces);
            output.AddRange(pieces);
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Sequence");
            writer.WriteStartArray("pretokenizers");
            foreach (PreTokenizer preTokenizer in PreTokenizers) preTokenizer.Write(writer);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }

    internal static class PrependSchemes
    {
        public static PrependScheme Parse(string name) => name switch
        {
            "always" => PrependScheme.Always,
            "first" => PrependScheme.First,
            "never" => PrependScheme.Never,
            _ => throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture, $"The prepend scheme '{name}' is not supported"))
        };
    }
}
