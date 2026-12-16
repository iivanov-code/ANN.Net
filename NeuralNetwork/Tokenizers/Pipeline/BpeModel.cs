using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Byte pair encoding over the characters of a word as in the tokenizers library: each character becomes its token
    /// (with byte fallback or the unknown token when it has none), then the adjacent pair with the lowest merge rank is
    /// merged until no pair can be
    /// </summary>
    internal sealed class BpeModel : TokenModel
    {
        public const string Type = "BPE";
        private const int CacheCapacity = 10000;

        private readonly TokenVocabulary vocabulary;
        private readonly Dictionary<(int Left, int Right), (int Rank, int Merged)> merges = new Dictionary<(int Left, int Right), (int Rank, int Merged)>();
        private readonly Dictionary<string, int[]> cache = new Dictionary<string, int[]>(StringComparer.Ordinal);

        public BpeModel(TokenVocabulary vocabulary, IReadOnlyList<(string Left, string Right)> merges, string unknownToken,
                        string continuingSubwordPrefix, string endOfWordSuffix, bool fuseUnknown, bool byteFallback, bool ignoreMerges)
        {
            this.vocabulary = vocabulary ?? throw new ArgumentNullException(nameof(vocabulary));
            MergeList = merges ?? throw new ArgumentNullException(nameof(merges));
            UnknownToken = unknownToken;
            ContinuingSubwordPrefix = continuingSubwordPrefix;
            EndOfWordSuffix = endOfWordSuffix;
            FuseUnknown = fuseUnknown;
            ByteFallback = byteFallback;
            IgnoreMerges = ignoreMerges;

            int prefixLength = continuingSubwordPrefix?.Length ?? 0;
            for (int rank = 0; rank < merges.Count; rank++)
            {
                var (left, right) = merges[rank];
                if (right.Length < prefixLength) throw new InvalidDataException($"The merge '{left} {right}' does not start with the continuation prefix");

                int merged = vocabulary.TryGetId(left + right.Substring(prefixLength), out int id)
                    ? id
                    : throw new InvalidDataException($"The merge '{left} {right}' makes a token that is not in the vocabulary");
                // a repeated merge keeps its last rank, as in the tokenizers library
                this.merges[(Id(left), Id(right))] = (rank, merged);
            }
        }

        public override TokenVocabulary Vocabulary => vocabulary;

        public IReadOnlyList<(string Left, string Right)> MergeList { get; }

        public override string UnknownToken { get; }

        public string ContinuingSubwordPrefix { get; }

        public string EndOfWordSuffix { get; }

        public bool FuseUnknown { get; }

        public bool ByteFallback { get; }

        public bool IgnoreMerges { get; }

        private int Id(string token) =>
            vocabulary.TryGetId(token, out int id) ? id : throw new InvalidDataException($"The merge token '{token}' is not in the vocabulary");

        public override void Tokenize(string word, List<int> ids, SubwordSampler sampler)
        {
            if (word.Length == 0) return;

            if (IgnoreMerges && vocabulary.TryGetId(word, out int whole))
            {
                ids.Add(whole);
                return;
            }

            if (!cache.TryGetValue(word, out int[] tokens))
            {
                tokens = Merge(word);
                if (cache.Count >= CacheCapacity) cache.Clear();
                cache[word] = tokens;
            }

            ids.AddRange(tokens);
        }

        private int[] Merge(string word)
        {
            var symbols = new List<int>(word.Length);
            int unknown = -1;
            bool pendingUnknown = false;
            for (int i = 0; i < word.Length;)
            {
                int length = TextRules.CodePointLength(word, i);
                string character = word.Substring(i, length);
                if (i > 0 && ContinuingSubwordPrefix != null) character = ContinuingSubwordPrefix + character;
                if (i + length == word.Length && EndOfWordSuffix != null) character += EndOfWordSuffix;
                i += length;

                if (vocabulary.TryGetId(character, out int id))
                {
                    if (pendingUnknown) symbols.Add(unknown);
                    pendingUnknown = false;
                    symbols.Add(id);
                    continue;
                }

                if (ByteFallback && TryAddBytes(character, symbols)) continue;

                if (UnknownToken == null) continue;

                if (pendingUnknown && !FuseUnknown) symbols.Add(unknown);
                unknown = vocabulary.TryGetId(UnknownToken, out int unknownId)
                    ? unknownId
                    : throw new InvalidOperationException($"The unknown token '{UnknownToken}' is not in the vocabulary");
                pendingUnknown = true;
            }

            if (pendingUnknown) symbols.Add(unknown);
            return MergeAll(symbols);
        }

        /// <summary>
        /// The byte tokens of the UTF-8 form of <paramref name="character"/>, when the vocabulary has all of them
        /// </summary>
        private bool TryAddBytes(string character, List<int> symbols)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(character);
            var byteIds = new int[bytes.Length];
            for (int b = 0; b < bytes.Length; b++)
            {
                if (!vocabulary.TryGetId(ByteFallbackDecoder.ByteToken(bytes[b]), out byteIds[b])) return false;
            }

            symbols.AddRange(byteIds);
            return true;
        }

        /// <summary>
        /// Merges the pair of lowest rank (the leftmost of equal ranks) until none is left, with a priority queue and
        /// stale entries skipped, as the tokenizers library does
        /// </summary>
        private int[] MergeAll(List<int> symbols)
        {
            int count = symbols.Count;
            var next = new int[count];
            var previous = new int[count];
            var removed = new bool[count];
            for (int i = 0; i < count; i++)
            {
                next[i] = i + 1 < count ? i + 1 : -1;
                previous[i] = i - 1;
            }

            var queue = new PriorityQueue<(int Position, int Merged), (int Rank, int Position)>();
            for (int i = 0; i + 1 < count; i++) Enqueue(queue, symbols, i, i + 1);

            while (queue.TryDequeue(out var top, out _))
            {
                int position = top.Position;
                if (removed[position] || next[position] < 0) continue;

                int right = next[position];
                if (!merges.TryGetValue((symbols[position], symbols[right]), out var merge) || merge.Merged != top.Merged) continue;

                symbols[position] = merge.Merged;
                removed[right] = true;
                next[position] = next[right];
                if (next[right] >= 0) previous[next[right]] = position;

                if (previous[position] >= 0) Enqueue(queue, symbols, previous[position], position);
                if (next[position] >= 0) Enqueue(queue, symbols, position, next[position]);
            }

            var result = new List<int>(count);
            for (int i = 0; i >= 0 && i < count; i = next[i]) result.Add(symbols[i]);
            return result.ToArray();
        }

        private void Enqueue(PriorityQueue<(int Position, int Merged), (int Rank, int Position)> queue, List<int> symbols, int left, int right)
        {
            if (merges.TryGetValue((symbols[left], symbols[right]), out var merge)) queue.Enqueue((left, merge.Merged), (merge.Rank, left));
        }

        public override void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("type", Type);
            writer.WriteNull("dropout");
            WriteNullable(writer, "unk_token", UnknownToken);
            WriteNullable(writer, "continuing_subword_prefix", ContinuingSubwordPrefix);
            WriteNullable(writer, "end_of_word_suffix", EndOfWordSuffix);
            writer.WriteBoolean("fuse_unk", FuseUnknown);
            writer.WriteBoolean("byte_fallback", ByteFallback);
            writer.WriteBoolean("ignore_merges", IgnoreMerges);
            vocabulary.WriteObject(writer, "vocab");
            writer.WriteStartArray("merges");
            foreach (var (left, right) in MergeList)
            {
                writer.WriteStartArray();
                writer.WriteStringValue(left);
                writer.WriteStringValue(right);
                writer.WriteEndArray();
            }

            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        private static void WriteNullable(Utf8JsonWriter writer, string name, string value)
        {
            if (value != null) writer.WriteString(name, value);
            else writer.WriteNull(name);
        }
    }
}
