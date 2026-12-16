using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// Builds the pipeline of a tokenizer kind from its settings and learns its vocabulary from a corpus
    /// </summary>
    internal abstract class TokenizerTrainer
    {
        /// <summary>
        /// The pipeline before training: only the special tokens
        /// </summary>
        public abstract TokenizerPipeline Initial();

        public abstract TokenizerPipeline Train(IEnumerable<string> corpus);

        /// <summary>
        /// The special tokens as added tokens with the first ids
        /// </summary>
        protected static List<AddedToken> Specials(IList<string> names) =>
            names.Select((name, id) => new AddedToken(id, name, true)).ToList();

        /// <summary>
        /// How often every word of the pre-tokenizer occurs in the corpus; the special tokens are left out
        /// </summary>
        protected static Dictionary<string, long> CountWords(TokenizerPipeline pipeline, IEnumerable<string> corpus)
        {
            var counts = new Dictionary<string, long>(StringComparer.Ordinal);
            foreach (string text in corpus)
            {
                foreach (var (word, id) in pipeline.Words(text))
                {
                    if (id.HasValue || word.Length == 0) continue;
                    counts[word] = counts.GetValueOrDefault(word) + 1;
                }
            }

            return counts;
        }

        /// <summary>
        /// The code points of <paramref name="word"/> as strings
        /// </summary>
        protected static List<string> Characters(string word)
        {
            var characters = new List<string>(word.Length);
            for (int i = 0; i < word.Length;)
            {
                int length = TextRules.CodePointLength(word, i);
                characters.Add(word.Substring(i, length));
                i += length;
            }

            return characters;
        }

        protected static void ValidateSpecialTokens(IList<string> specialTokens, string unknownToken, int vocabularySize, int reserved, string unknownName)
        {
            if (specialTokens == null) throw new ArgumentNullException(nameof(specialTokens));
            if (specialTokens.Any(string.IsNullOrEmpty)) throw new ArgumentException("Must not contain empty names", nameof(specialTokens));
            if (specialTokens.Distinct(StringComparer.Ordinal).Count() != specialTokens.Count) throw new ArgumentException("Must not contain duplicate names", nameof(specialTokens));
            if (unknownToken == null || !specialTokens.Contains(unknownToken, StringComparer.Ordinal))
                throw new ArgumentException("Must be one of the special tokens", unknownName);
            if (vocabularySize < specialTokens.Count + reserved + 1)
                throw new ArgumentException($"Must be at least {specialTokens.Count + reserved + 1}: the {specialTokens.Count} special tokens, " +
                                            $"{reserved} byte tokens and a character", nameof(vocabularySize));
        }

        /// <summary>
        /// NFKC and lower-casing, as the settings ask; null for neither
        /// </summary>
        protected static TextNormalizer Normalizer(bool compatibility, bool lowercase)
        {
            var normalizers = new List<TextNormalizer>();
            if (compatibility) normalizers.Add(new UnicodeFormNormalizer(NormalizationForm.FormKC));
            if (lowercase) normalizers.Add(new LowercaseNormalizer());
            return normalizers.Count switch
            {
                0 => null,
                1 => normalizers[0],
                _ => new SequenceNormalizer(normalizers)
            };
        }

        protected static TokenDecoder MetaspaceDecoder(bool byteFallback)
        {
            var metaspace = new MetaspaceDecoder(TextRules.MetaSpace, PrependScheme.Always, true);
            return byteFallback ? new SequenceDecoder(new TokenDecoder[] { new ByteFallbackDecoder(), metaspace }) : metaspace;
        }

        protected static IEnumerable<string> ByteTokens() => Enumerable.Range(0, 256).Select(x => ByteFallbackDecoder.ByteToken((byte)x));

        /// <summary>
        /// Replaces every occurrence of the pair in <paramref name="pieces"/> by <paramref name="merged"/>; false when
        /// there was none
        /// </summary>
        protected static bool MergePair(List<string> pieces, string left, string right, string merged)
        {
            bool found = false;
            int write = 0;
            for (int read = 0; read < pieces.Count; read++)
            {
                if (read + 1 < pieces.Count && string.Equals(pieces[read], left, StringComparison.Ordinal) && string.Equals(pieces[read + 1], right, StringComparison.Ordinal))
                {
                    pieces[write++] = merged;
                    read++;
                    found = true;
                }
                else
                {
                    pieces[write++] = pieces[read];
                }
            }

            pieces.RemoveRange(write, pieces.Count - write);
            return found;
        }

        /// <summary>
        /// Counts of the adjacent pairs and of the pieces, every word weighted by its count
        /// </summary>
        protected static Dictionary<(string Left, string Right), long> CountPairs(List<(List<string> Pieces, long Count)> words, Dictionary<string, long> pieceCounts)
        {
            var pairs = new Dictionary<(string Left, string Right), long>();
            pieceCounts?.Clear();
            foreach (var (pieces, count) in words)
            {
                for (int i = 0; i < pieces.Count; i++)
                {
                    if (pieceCounts != null) pieceCounts[pieces[i]] = pieceCounts.GetValueOrDefault(pieces[i]) + count;
                    if (i + 1 < pieces.Count)
                    {
                        var pair = (pieces[i], pieces[i + 1]);
                        pairs[pair] = pairs.GetValueOrDefault(pair) + count;
                    }
                }
            }

            return pairs;
        }

        /// <summary>
        /// Orders pairs so that training is deterministic
        /// </summary>
        protected static int ComparePairs((string Left, string Right) x, (string Left, string Right) y)
        {
            int left = string.CompareOrdinal(x.Left, y.Left);
            return left != 0 ? left : string.CompareOrdinal(x.Right, y.Right);
        }
    }
}
