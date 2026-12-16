using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// WordPiece with BERT's normalization and word splitting. Training starts from every character (as the first
    /// character of a word, or with the continuation prefix) and repeatedly merges the pair of pieces that raises the
    /// likelihood of the corpus most: the pair whose count is largest relative to the counts of its parts,
    /// count(pair) / (count(first) × count(second))
    /// </summary>
    internal sealed class WordPieceTrainer : TokenizerTrainer
    {
        public WordPieceTrainer(WordPieceTokenizerSettings settings)
        {
            Settings = settings ?? throw new ArgumentNullException(nameof(settings));
            ValidateSpecialTokens(settings.SpecialTokens, settings.UnknownToken, settings.VocabularySize, 0, nameof(settings.UnknownToken));
            if (settings.ContinuingSubwordPrefix == null) throw new ArgumentNullException(nameof(settings.ContinuingSubwordPrefix));
            if (settings.MaximumCharactersPerWord < 1) throw new ArgumentException("Must be at least 1", nameof(settings.MaximumCharactersPerWord));
            if (settings.MinimumPairFrequency < 1) throw new ArgumentException("Must be at least 1", nameof(settings.MinimumPairFrequency));
            if (settings.ClassificationToken != null && !settings.SpecialTokens.Contains(settings.ClassificationToken, StringComparer.Ordinal))
                throw new ArgumentException("Must be one of the special tokens", nameof(settings.ClassificationToken));
            if (settings.SeparatorToken != null && !settings.SpecialTokens.Contains(settings.SeparatorToken, StringComparer.Ordinal))
                throw new ArgumentException("Must be one of the special tokens", nameof(settings.SeparatorToken));
        }

        public WordPieceTokenizerSettings Settings { get; }

        public override TokenizerPipeline Initial() => Build(new TokenVocabulary(Settings.SpecialTokens.ToList()));

        /// <summary>
        /// The pipeline of BERT around <paramref name="vocabulary"/>, whose first ids are the special tokens
        /// </summary>
        public TokenizerPipeline Build(TokenVocabulary vocabulary)
        {
            WordPieceTokenizerSettings s = Settings;
            if (!vocabulary.Contains(s.UnknownToken)) throw new InvalidDataException($"The vocabulary has no unknown token '{s.UnknownToken}'");

            var model = new WordPieceModel(vocabulary, s.UnknownToken, s.ContinuingSubwordPrefix, s.MaximumCharactersPerWord);
            // the special tokens the vocabulary holds, with their ids in it
            List<AddedToken> specials = s.SpecialTokens.Where(vocabulary.Contains).Select(x => new AddedToken(vocabulary.Id(x), x, true)).ToList();
            return new TokenizerPipeline(model, new BertNormalizer(s.CleanText, s.HandleChineseCharacters, s.StripAccents, s.LowerCase),
                                         new BertPreTokenizer(), Template(vocabulary), new WordPieceDecoder(s.ContinuingSubwordPrefix, true), specials);
        }

        /// <summary>
        /// [CLS] $A [SEP] with the tokens the vocabulary holds; null when it holds neither
        /// </summary>
        private TemplatePostProcessor Template(TokenVocabulary vocabulary)
        {
            string classification = Settings.ClassificationToken != null && vocabulary.Contains(Settings.ClassificationToken) ? Settings.ClassificationToken : null;
            string separator = Settings.SeparatorToken != null && vocabulary.Contains(Settings.SeparatorToken) ? Settings.SeparatorToken : null;
            if (classification == null && separator == null) return null;

            var items = new List<TemplateItem>();
            var special = new Dictionary<string, (IReadOnlyList<string> Tokens, IReadOnlyList<int> Ids)>(StringComparer.Ordinal);
            foreach (string token in new[] { classification, separator })
            {
                if (token != null) special[token] = (new[] { token }, new[] { vocabulary.Id(token) });
            }

            if (classification != null) items.Add(new TemplateItem(false, classification, 0));
            items.Add(new TemplateItem(true, "A", 0));
            if (separator != null) items.Add(new TemplateItem(false, separator, 0));
            var pair = new List<TemplateItem>(items) { new TemplateItem(true, "B", 1) };
            if (separator != null) pair.Add(new TemplateItem(false, separator, 1));
            return new TemplatePostProcessor(items, pair, special);
        }

        public override TokenizerPipeline Train(IEnumerable<string> corpus)
        {
            string prefix = Settings.ContinuingSubwordPrefix;
            Dictionary<string, long> counts = CountWords(Initial(), corpus);

            var vocabulary = new List<string>(Settings.SpecialTokens);
            var known = new HashSet<string>(vocabulary, StringComparer.Ordinal);
            var words = new List<(List<string> Pieces, long Count)>(counts.Count);
            var alphabet = new SortedSet<string>(StringComparer.Ordinal);
            foreach (var (word, count) in counts.OrderBy(x => x.Key, StringComparer.Ordinal))
            {
                List<string> pieces = Characters(word);
                for (int i = 1; i < pieces.Count; i++) pieces[i] = prefix + pieces[i];
                alphabet.UnionWith(pieces);
                words.Add((pieces, count));
            }

            foreach (string piece in alphabet)
            {
                if (known.Add(piece)) vocabulary.Add(piece);
            }

            var pieceCounts = new Dictionary<string, long>(StringComparer.Ordinal);
            while (vocabulary.Count < Settings.VocabularySize)
            {
                Dictionary<(string Left, string Right), long> pairs = CountPairs(words, pieceCounts);
                (string Left, string Right) best = default;
                double bestScore = -1;
                long bestCount = 0;
                foreach (var (pair, count) in pairs)
                {
                    if (count < Settings.MinimumPairFrequency) continue;

                    double score = count / ((double)pieceCounts[pair.Left] * pieceCounts[pair.Right]);
                    // ties: the more frequent pair, then the lowest pair, so that training is deterministic
                    if (score > bestScore || (score == bestScore && (count > bestCount || (count == bestCount && ComparePairs(pair, best) < 0))))
                    {
                        best = pair;
                        bestScore = score;
                        bestCount = count;
                    }
                }

                if (bestScore < 0) break;

                string right = best.Right.StartsWith(prefix, StringComparison.Ordinal) ? best.Right.Substring(prefix.Length) : best.Right;
                string merged = best.Left + right;
                if (known.Add(merged)) vocabulary.Add(merged);
                foreach (var (pieces, _) in words) MergePair(pieces, best.Left, best.Right, merged);
            }

            return Build(new TokenVocabulary(vocabulary));
        }
    }

    /// <summary>
    /// Byte pair encoding over characters in the style of SentencePiece: the words of the corpus start with "▁", the
    /// vocabulary starts from their characters and the most frequent adjacent pair is merged until the vocabulary is
    /// full; unknown characters fall back to byte tokens
    /// </summary>
    internal sealed class SentencePieceBpeTrainer : TokenizerTrainer
    {
        public SentencePieceBpeTrainer(SentencePieceBpeTokenizerSettings settings)
        {
            Settings = settings ?? throw new ArgumentNullException(nameof(settings));
            ValidateSpecialTokens(settings.SpecialTokens, settings.UnknownToken, settings.VocabularySize, settings.ByteFallback ? 256 : 0,
                                  nameof(settings.UnknownToken));
            if (settings.MinimumPairFrequency < 1) throw new ArgumentException("Must be at least 1", nameof(settings.MinimumPairFrequency));
        }

        public SentencePieceBpeTokenizerSettings Settings { get; }

        public override TokenizerPipeline Initial() => Build(BaseVocabulary(), new List<(string Left, string Right)>());

        private List<string> BaseVocabulary()
        {
            var vocabulary = new List<string>(Settings.SpecialTokens);
            if (Settings.ByteFallback) vocabulary.AddRange(ByteTokens().Where(x => !vocabulary.Contains(x, StringComparer.Ordinal)));
            return vocabulary;
        }

        public TokenizerPipeline Build(List<string> vocabulary, List<(string Left, string Right)> merges)
        {
            var model = new BpeModel(new TokenVocabulary(vocabulary), merges, Settings.UnknownToken, null, null, true, Settings.ByteFallback, false);
            return new TokenizerPipeline(model, Normalizer(Settings.CompatibilityNormalization, Settings.LowerCase),
                                         new MetaspacePreTokenizer(TextRules.MetaSpace, PrependScheme.Always, true), null,
                                         MetaspaceDecoder(Settings.ByteFallback), Specials(Settings.SpecialTokens));
        }

        public override TokenizerPipeline Train(IEnumerable<string> corpus)
        {
            Dictionary<string, long> counts = CountWords(Initial(), corpus);
            List<string> vocabulary = BaseVocabulary();
            var known = new HashSet<string>(vocabulary, StringComparer.Ordinal);

            var words = counts.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => (Pieces: Characters(x.Key), x.Value)).ToList();
            var characterCounts = new Dictionary<string, long>(StringComparer.Ordinal);
            foreach (var (pieces, count) in words)
            {
                foreach (string piece in pieces) characterCounts[piece] = characterCounts.GetValueOrDefault(piece) + count;
            }

            // the most frequent characters first
            foreach (string character in characterCounts.OrderByDescending(x => x.Value).ThenBy(x => x.Key, StringComparer.Ordinal).Select(x => x.Key))
            {
                if (known.Add(character)) vocabulary.Add(character);
            }

            var merges = new List<(string Left, string Right)>();
            while (vocabulary.Count < Settings.VocabularySize)
            {
                Dictionary<(string Left, string Right), long> pairs = CountPairs(words, null);
                (string Left, string Right) best = default;
                long bestCount = 0;
                foreach (var (pair, count) in pairs)
                {
                    if (count > bestCount || (count == bestCount && ComparePairs(pair, best) < 0))
                    {
                        best = pair;
                        bestCount = count;
                    }
                }

                if (bestCount < Settings.MinimumPairFrequency || bestCount == 0) break;

                string merged = best.Left + best.Right;
                if (known.Add(merged)) vocabulary.Add(merged);
                merges.Add(best);
                foreach (var (pieces, _) in words) MergePair(pieces, best.Left, best.Right, merged);
            }

            return Build(vocabulary, merges);
        }
    }
}
