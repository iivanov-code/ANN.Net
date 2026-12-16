using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// A token matched whole in the text before the model splits it: special tokens and the tokens added to a vocabulary
    /// </summary>
    internal sealed record AddedToken(int Id, string Content, bool Special, bool SingleWord = false, bool LeftStrip = false,
                                      bool RightStrip = false, bool Normalized = false);

    /// <summary>
    /// Finds the added tokens in a text, leftmost and longest first: the ones that are not normalized in the raw text,
    /// the others in the normalized text, where their content is normalized too
    /// </summary>
    internal sealed class AddedVocabulary
    {
        private readonly Matcher raw;
        private readonly Matcher normalized;

        public AddedVocabulary(IReadOnlyList<AddedToken> tokens, TextNormalizer normalizer)
        {
            Tokens = tokens ?? Array.Empty<AddedToken>();
            raw = new Matcher(Tokens.Where(x => !x.Normalized).Select(x => (x.Content, x)));
            normalized = new Matcher(Tokens.Where(x => x.Normalized).Select(x => (normalizer == null ? x.Content : normalizer.Normalize(x.Content), x)));
        }

        public IReadOnlyList<AddedToken> Tokens { get; }

        /// <summary>
        /// The text cut into added tokens (with their id) and the text between them (id null), in order
        /// </summary>
        public List<(string Text, int Start, int? Id)> SplitRaw(string text) => Split(text, raw);

        public List<(string Text, int Start, int? Id)> SplitNormalized(string text) => Split(text, normalized);

        private static List<(string Text, int Start, int? Id)> Split(string text, Matcher keys)
        {
            var result = new List<(string Text, int Start, int? Id)>();
            if (keys.Count == 0)
            {
                result.Add((text, 0, null));
                return result;
            }

            int previous = 0;
            int position = 0;
            var matches = new List<(int Length, int Value)>();
            while (position < text.Length)
            {
                // the longest token that starts here
                keys.Trie.CommonPrefixes(text, position, matches);
                if (matches.Count == 0)
                {
                    position++;
                    continue;
                }

                int start = position, stop = position + matches[^1].Length;
                AddedToken token = keys.Tokens[matches[^1].Value];
                if (token.SingleWord && !IsWordBoundary(text, start, stop))
                {
                    // the match is consumed, as the scan of the tokenizers library does not look inside it again
                    position = stop;
                    continue;
                }

                if (token.LeftStrip)
                {
                    int newStart = start;
                    while (newStart > 0 && TextRules.IsWhitespace(text[newStart - 1])) newStart--;
                    start = Math.Max(newStart, previous);
                }

                if (token.RightStrip)
                {
                    while (stop < text.Length && TextRules.IsWhitespace(text[stop])) stop++;
                }

                if (start > previous) result.Add((text.Substring(previous, start - previous), previous, null));
                result.Add((text.Substring(start, stop - start), start, token.Id));
                previous = stop;
                position = stop;
            }

            if (previous < text.Length || result.Count == 0) result.Add((text.Substring(previous), previous, null));
            return result;
        }

        private static bool IsWordBoundary(string text, int start, int stop)
        {
            bool startSpace = start == 0 || !TextRules.IsAlphanumeric(LastCodePoint(text, start));
            bool stopSpace = stop == text.Length || !TextRules.IsAlphanumeric(TextRules.CodePointAt(text, stop, out _));
            return startSpace && stopSpace;
        }

        private static int LastCodePoint(string text, int end) =>
            end >= 2 && char.IsLowSurrogate(text[end - 1]) && char.IsHighSurrogate(text[end - 2])
                ? char.ConvertToUtf32(text[end - 2], text[end - 1])
                : text[end - 1];

        private sealed class Matcher
        {
            public Matcher(IEnumerable<(string Key, AddedToken Token)> keys)
            {
                foreach (var (key, token) in keys)
                {
                    if (key.Length == 0) continue;

                    Trie.Add(key, Tokens.Count);
                    Tokens.Add(token);
                }
            }

            public PrefixTrie Trie { get; } = new PrefixTrie();

            public List<AddedToken> Tokens { get; } = new List<AddedToken>();

            public int Count => Tokens.Count;
        }

        public void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartArray("added_tokens");
            foreach (AddedToken token in Tokens)
            {
                writer.WriteStartObject();
                writer.WriteNumber("id", token.Id);
                writer.WriteString("content", token.Content);
                writer.WriteBoolean("single_word", token.SingleWord);
                writer.WriteBoolean("lstrip", token.LeftStrip);
                writer.WriteBoolean("rstrip", token.RightStrip);
                writer.WriteBoolean("normalized", token.Normalized);
                writer.WriteBoolean("special", token.Special);
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
        }
    }
}
