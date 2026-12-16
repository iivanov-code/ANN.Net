using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// Unigram language model training as in SentencePiece: the seed vocabulary is every character and the most frequent
    /// substrings of the words; expectation-maximization fits the log probabilities of the pieces (the expected counts
    /// over all segmentations, with SentencePiece's Bayesian update), then the pieces whose removal lowers the likelihood
    /// of the corpus least are pruned, until the vocabulary has the requested size. Single characters are never pruned
    /// </summary>
    internal sealed class UnigramTrainer : TokenizerTrainer
    {
        private const double ExpectedFrequencyThreshold = 0.5;

        public UnigramTrainer(UnigramTokenizerSettings settings)
        {
            Settings = settings ?? throw new ArgumentNullException(nameof(settings));
            ValidateSpecialTokens(settings.SpecialTokens, settings.UnknownToken, settings.VocabularySize, settings.ByteFallback ? 256 : 0,
                                  nameof(settings.UnknownToken));
            if (settings.MaximumPieceLength < 1) throw new ArgumentException("Must be at least 1", nameof(settings.MaximumPieceLength));
            if (settings.SeedSize < 1) throw new ArgumentException("Must be at least 1", nameof(settings.SeedSize));
            if (!(settings.ShrinkingFactor > 0 && settings.ShrinkingFactor < 1)) throw new ArgumentException("Must be in (0, 1)", nameof(settings.ShrinkingFactor));
            if (settings.EmIterations < 1) throw new ArgumentException("Must be at least 1", nameof(settings.EmIterations));
        }

        public UnigramTokenizerSettings Settings { get; }

        /// <summary>
        /// Average log-likelihood of a word after every expectation step of the last training, one list per round
        /// between two prunings
        /// </summary>
        public List<List<double>> LogLikelihoods { get; } = new List<List<double>>();

        public override TokenizerPipeline Initial() => Build(new List<(string Piece, double Score)>());

        private int ReservedCount => Settings.SpecialTokens.Count + (Settings.ByteFallback ? 256 : 0);

        /// <summary>
        /// The pipeline around the special tokens, the byte tokens and <paramref name="pieces"/>
        /// </summary>
        public TokenizerPipeline Build(List<(string Piece, double Score)> pieces)
        {
            var vocabulary = Settings.SpecialTokens.Select(x => (x, 0.0)).ToList();
            if (Settings.ByteFallback) vocabulary.AddRange(ByteTokens().Select(x => (x, 0.0)));
            vocabulary.AddRange(pieces);
            var model = new UnigramModel(vocabulary, Settings.SpecialTokens.IndexOf(Settings.UnknownToken), Settings.ByteFallback);
            return new TokenizerPipeline(model, Normalizer(Settings.CompatibilityNormalization, Settings.LowerCase),
                                         new MetaspacePreTokenizer(TextRules.MetaSpace, PrependScheme.Always, true), null,
                                         MetaspaceDecoder(Settings.ByteFallback), Specials(Settings.SpecialTokens));
        }

        public override TokenizerPipeline Train(IEnumerable<string> corpus)
        {
            LogLikelihoods.Clear();
            var words = CountWords(Initial(), corpus).OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => (Word: x.Key, Count: (double)x.Value)).ToList();
            if (words.Count == 0) return Initial();

            HashSet<string> characters = new HashSet<string>(StringComparer.Ordinal);
            List<(string Piece, double Score)> pieces = Seed(words, characters);
            int target = Math.Max(Settings.VocabularySize - ReservedCount, characters.Count);
            int desired = (int)(target * 1.1);

            while (true)
            {
                var round = new List<double>();
                LogLikelihoods.Add(round);
                for (int iteration = 0; iteration < Settings.EmIterations; iteration++)
                {
                    var model = new UnigramModel(pieces, null, false);
                    double[] expected = ExpectationStep(model, words, out double likelihood);
                    round.Add(likelihood);
                    pieces = MaximizationStep(pieces, expected, characters);
                }

                if (pieces.Count <= desired) break;

                int before = pieces.Count;
                pieces = Prune(pieces, words, target);
                if (pieces.Count >= before) break;
            }

            return Build(Finalize(pieces, characters, target));
        }

        /// <summary>
        /// Every character and the most frequent substrings (by count × length), with log probabilities
        /// </summary>
        private List<(string Piece, double Score)> Seed(List<(string Word, double Count)> words, HashSet<string> characters)
        {
            var characterCounts = new Dictionary<string, double>(StringComparer.Ordinal);
            var substringCounts = new Dictionary<string, double>(StringComparer.Ordinal);
            foreach (var (word, count) in words)
            {
                List<string> chars = Characters(word);
                for (int start = 0; start < chars.Count; start++)
                {
                    characterCounts[chars[start]] = characterCounts.GetValueOrDefault(chars[start]) + count;
                    string substring = chars[start];
                    for (int end = start + 1; end < chars.Count && end - start < Settings.MaximumPieceLength; end++)
                    {
                        substring += chars[end];
                        substringCounts[substring] = substringCounts.GetValueOrDefault(substring) + count;
                    }
                }
            }

            characters.UnionWith(characterCounts.Keys);
            var seed = characterCounts.Select(x => (Piece: x.Key, Score: x.Value)).ToList();
            seed.AddRange(substringCounts.Where(x => x.Value >= 2)
                                         .Select(x => (Piece: x.Key, Score: x.Value * TextRules.CountCodePoints(x.Key)))
                                         .OrderByDescending(x => x.Score).ThenBy(x => x.Piece, StringComparer.Ordinal)
                                         .Take(Math.Max(0, Settings.SeedSize - seed.Count)));

            double logSum = Math.Log(seed.Sum(x => x.Score));
            return seed.OrderByDescending(x => x.Score).ThenBy(x => x.Piece, StringComparer.Ordinal)
                       .Select(x => (x.Piece, Math.Log(x.Score) - logSum)).ToList();
        }

        /// <summary>
        /// Expected count of every piece over all segmentations of all words; <paramref name="likelihood"/> is the
        /// average log-likelihood of a word
        /// </summary>
        private static double[] ExpectationStep(UnigramModel model, List<(string Word, double Count)> words, out double likelihood)
        {
            var expected = new double[model.Vocabulary.Count];
            double total = words.Sum(x => x.Count);
            likelihood = 0;
            foreach (var (word, count) in words)
            {
                var lattice = new UnigramLattice(word);
                lattice.Populate(model);
                likelihood += lattice.PopulateMarginal(count, expected) / total;
            }

            return expected;
        }

        /// <summary>
        /// New log probabilities from the expected counts, with the digamma function of SentencePiece's Bayesian update;
        /// pieces expected less than half a time are dropped, characters always kept
        /// </summary>
        internal static List<(string Piece, double Score)> MaximizationStep(List<(string Piece, double Score)> pieces, double[] expected,
                                                                            HashSet<string> characters)
        {
            var kept = new List<(string Piece, double Count)>(pieces.Count);
            for (int id = 0; id < pieces.Count; id++)
            {
                double count = expected[id];
                if (characters.Contains(pieces[id].Piece)) count = Math.Max(count, ExpectedFrequencyThreshold);
                else if (count < ExpectedFrequencyThreshold) continue;

                kept.Add((pieces[id].Piece, count));
            }

            double logSum = Digamma(kept.Sum(x => x.Count));
            return kept.Select(x => (x.Piece, Digamma(x.Count) - logSum)).ToList();
        }

        /// <summary>
        /// Keeps the pieces whose removal lowers the likelihood most: the frequency of a piece in the best segmentations
        /// is moved to the pieces of its own best alternative segmentation
        /// </summary>
        private List<(string Piece, double Score)> Prune(List<(string Piece, double Score)> pieces, List<(string Word, double Count)> words, int target)
        {
            var model = new UnigramModel(pieces, null, false);
            var alwaysKeep = new bool[pieces.Count];
            var alternatives = new List<int>[pieces.Count];
            for (int id = 0; id < pieces.Count; id++)
            {
                alternatives[id] = new List<int>();
                var lattice = new UnigramLattice(pieces[id].Piece);
                lattice.Populate(model);
                var nbest = lattice.NBest(2);
                if (nbest.Count == 1)
                {
                    alwaysKeep[id] = true;
                }
                else if (nbest[0].Path.Count >= 2)
                {
                    alwaysKeep[id] = false;
                }
                else
                {
                    alwaysKeep[id] = true;
                    alternatives[id].AddRange(nbest[1].Path.Select(x => x.Id));
                }
            }

            var frequency = new double[pieces.Count];
            var inverted = new List<int>[pieces.Count];
            for (int id = 0; id < pieces.Count; id++) inverted[id] = new List<int>();
            double sentenceSum = 0;
            for (int w = 0; w < words.Count; w++)
            {
                var lattice = new UnigramLattice(words[w].Word);
                lattice.Populate(model);
                sentenceSum += words[w].Count;
                foreach (UnigramLattice.Node node in lattice.Viterbi())
                {
                    frequency[node.Id] += words[w].Count;
                    inverted[node.Id].Add(w);
                }
            }

            double sum = frequency.Sum();
            double logSum = Math.Log(sum);
            var kept = new List<(string Piece, double Score)>();
            var candidates = new List<(int Id, double Loss)>();
            for (int id = 0; id < pieces.Count; id++)
            {
                if (frequency[id] == 0 && !alwaysKeep[id]) continue;

                if (alternatives[id].Count == 0)
                {
                    kept.Add(pieces[id]);
                    continue;
                }

                double f = inverted[id].Sum(w => words[w].Count);
                if (f == 0 || double.IsNaN(f)) continue;

                f /= sentenceSum;
                double logProbability = Math.Log(frequency[id]) - logSum;
                double logSumAlternative = Math.Log(sum + (frequency[id] * (alternatives[id].Count - 1)));
                double logProbabilityAlternative = alternatives[id].Sum(n => Math.Log(frequency[n] + frequency[id]) - logSumAlternative);
                candidates.Add((id, f * (logProbability - logProbabilityAlternative)));
            }

            int desired = (int)(target * 1.1);
            int prunedSize = Math.Max(desired, (int)(pieces.Count * Settings.ShrinkingFactor));
            foreach (var (id, _) in candidates.OrderByDescending(x => x.Loss).ThenBy(x => x.Id))
            {
                if (kept.Count >= prunedSize) break;
                kept.Add(pieces[id]);
            }

            return kept;
        }

        /// <summary>
        /// Every character, then the pieces of highest score up to the target size, ordered by score
        /// </summary>
        private static List<(string Piece, double Score)> Finalize(List<(string Piece, double Score)> pieces, HashSet<string> characters, int target)
        {
            double minimum = pieces.Count == 0 ? 0 : pieces.Min(x => x.Score);
            var scores = pieces.ToDictionary(x => x.Piece, x => x.Score, StringComparer.Ordinal);
            var result = new List<(string Piece, double Score)>();
            double penalty = 0;
            foreach (string character in characters.OrderBy(x => x, StringComparer.Ordinal))
            {
                if (scores.TryGetValue(character, out double score))
                {
                    result.Add((character, score));
                }
                else
                {
                    result.Add((character, minimum + penalty));
                    penalty += 0.0001;
                }
            }

            foreach (var (piece, score) in pieces.OrderByDescending(x => x.Score).ThenBy(x => x.Piece, StringComparer.Ordinal))
            {
                if (result.Count >= target) break;
                if (characters.Contains(piece)) continue;
                result.Add((piece, score));
            }

            return result.OrderByDescending(x => x.Score).ThenBy(x => x.Piece, StringComparer.Ordinal).ToList();
        }

        /// <summary>
        /// The digamma function (derivative of the log of the gamma function), by recurrence and asymptotic series
        /// </summary>
        internal static double Digamma(double x)
        {
            double result = 0;
            while (x < 7)
            {
                result -= 1 / x;
                x += 1;
            }

            x -= 0.5;
            double xx = 1 / x, xx2 = xx * xx, xx4 = xx2 * xx2;
            return result + Math.Log(x) + (xx2 / 24) - (7.0 / 960 * xx4) + (31.0 / 8064 * xx4 * xx2) - (127.0 / 30720 * xx4 * xx4);
        }
    }
}
