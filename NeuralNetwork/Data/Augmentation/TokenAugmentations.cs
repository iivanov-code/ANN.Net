using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Token ids after augmentation, with what is needed to keep targets aligned: optional per-token labels that move
    /// with their tokens, the original position of every token, and which tokens masking chose (the positions a masked
    /// language model predicts) with the tokens they replaced
    /// </summary>
    public sealed class TokenSequence
    {
        private readonly int[] tokens, unmasked, labels, sources;
        private readonly bool[] masked;

        /// <summary>
        /// Tokens as they are, with per-token <paramref name="labels"/> (for sequence labelling) or none
        /// </summary>
        public TokenSequence(IReadOnlyList<int> tokens, IReadOnlyList<int> labels = null)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            if (labels != null && labels.Count != tokens.Count) throw new ArgumentException("Every token needs a label", nameof(labels));
            this.tokens = tokens.ToArray();
            unmasked = this.tokens;
            this.labels = labels?.ToArray();
            sources = Enumerable.Range(0, this.tokens.Length).ToArray();
            masked = new bool[this.tokens.Length];
        }

        internal TokenSequence(int[] tokens, int[] unmasked, int[] labels, int[] sources, bool[] masked)
        {
            this.tokens = tokens;
            this.unmasked = unmasked;
            this.labels = labels;
            this.sources = sources;
            this.masked = masked;
        }

        public int Count => tokens.Length;

        public IReadOnlyList<int> Tokens => tokens;

        /// <summary>
        /// The per-token labels, moved, deleted and inserted with their tokens; null without labels
        /// </summary>
        public IReadOnlyList<int> Labels => labels;

        /// <summary>
        /// The position every token had in the original sequence; -1 for inserted tokens
        /// </summary>
        public IReadOnlyList<int> Sources => sources;

        /// <summary>
        /// Whether masking chose the token: replaced by the mask token, by a random token, or kept as it was
        /// </summary>
        public IReadOnlyList<bool> Masked => masked;

        /// <summary>
        /// The token every position held before masking replaced it
        /// </summary>
        public IReadOnlyList<int> Unmasked => unmasked;

        /// <summary>
        /// Targets of a masked language model: the token before masking at the chosen positions,
        /// <paramref name="ignore"/> at the others
        /// </summary>
        public int[] MaskedTargets(int ignore = -1)
        {
            var result = new int[tokens.Length];
            for (int i = 0; i < result.Length; i++) result[i] = masked[i] ? unmasked[i] : ignore;
            return result;
        }

        internal int Token(int i) => tokens[i];

        internal bool IsMasked(int i) => masked[i];

        internal bool HasLabels => labels != null;

        /// <summary>
        /// A new sequence of the given positions in order; a negative position is an inserted token
        /// </summary>
        internal TokenSequence Pick(IReadOnlyList<int> positions, IReadOnlyList<int> inserted, int insertedLabel)
        {
            int n = positions.Count;
            var newTokens = new int[n];
            var newUnmasked = new int[n];
            int[] newLabels = labels == null ? null : new int[n];
            var newSources = new int[n];
            var newMasked = new bool[n];
            for (int i = 0, k = 0; i < n; i++)
            {
                int p = positions[i];
                if (p < 0)
                {
                    newTokens[i] = newUnmasked[i] = inserted[k++];
                    if (newLabels != null) newLabels[i] = insertedLabel;
                    newSources[i] = -1;
                    continue;
                }

                newTokens[i] = tokens[p];
                newUnmasked[i] = unmasked[p];
                if (newLabels != null) newLabels[i] = labels[p];
                newSources[i] = sources[p];
                newMasked[i] = masked[p];
            }

            return new TokenSequence(newTokens, newUnmasked, newLabels, newSources, newMasked);
        }

        /// <summary>
        /// A copy with the tokens at the chosen positions replaced and marked as masked
        /// </summary>
        internal TokenSequence Mask(IReadOnlyDictionary<int, int> replacements)
        {
            var newTokens = (int[])tokens.Clone();
            var newMasked = (bool[])masked.Clone();
            foreach (KeyValuePair<int, int> x in replacements)
            {
                newTokens[x.Key] = x.Value;
                newMasked[x.Key] = true;
            }

            return new TokenSequence(newTokens, unmasked, labels, sources, newMasked);
        }
    }

    /// <summary>
    /// Augments a sequence of token ids
    /// </summary>
    public interface ITokenAugmentation : IAugmentation
    {
        TokenSequence Apply(TokenSequence sequence, Random random);
    }

    /// <summary>
    /// A token step that leaves some tokens (begin, end, separator, padding) alone
    /// </summary>
    public abstract class TokenAugmentation : AugmentationStep, ITokenAugmentation
    {
        protected TokenAugmentation(float probability)
            : base(probability)
        {
        }

        /// <summary>
        /// Tokens never masked, deleted or swapped
        /// </summary>
        public IReadOnlyCollection<int> ProtectedTokens { get; init; } = Array.Empty<int>();

        public abstract TokenSequence Apply(TokenSequence sequence, Random random);

        internal bool Free(TokenSequence sequence, int i) => !ProtectedTokens.Contains(sequence.Token(i)) && !sequence.IsMasked(i);
    }

    /// <summary>
    /// BERT masking: every token is chosen with chance <see cref="Rate"/>; a chosen token becomes the mask token with
    /// chance <see cref="MaskShare"/>, a random token of the vocabulary with chance <see cref="RandomShare"/>, and stays
    /// as it was otherwise (80/10/10 by default). For masked language models and denoising: train on
    /// <see cref="TokenSequence.Tokens"/> with <see cref="TokenSequence.MaskedTargets"/> as targets. Labels of sequence
    /// labelling stay aligned
    /// </summary>
    public sealed class TokenMasking : TokenAugmentation
    {
        public TokenMasking(int maskToken, int vocabularySize, float rate = 0.15f, float maskShare = 0.8f, float randomShare = 0.1f, float probability = 1)
            : base(probability)
        {
            if (vocabularySize < 1) throw new ArgumentOutOfRangeException(nameof(vocabularySize), vocabularySize, "The vocabulary must hold a token");
            if (!(rate >= 0 && rate <= 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be in [0, 1]");
            if (!(maskShare >= 0 && randomShare >= 0 && maskShare + randomShare <= 1)) throw new ArgumentOutOfRangeException(nameof(maskShare), "The shares must be non-negative and add up to at most 1");
            MaskToken = maskToken;
            VocabularySize = vocabularySize;
            Rate = rate;
            MaskShare = maskShare;
            RandomShare = randomShare;
        }

        public int MaskToken { get; }

        public int VocabularySize { get; }

        public float Rate { get; }

        public float MaskShare { get; }

        public float RandomShare { get; }

        public override TokenSequence Apply(TokenSequence sequence, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var replacements = new Dictionary<int, int>();
            for (int i = 0; i < sequence.Count; i++)
            {
                if (!Free(sequence, i) || random.NextDouble() >= Rate) continue;

                double u = random.NextDouble();
                if (u < MaskShare)
                {
                    replacements[i] = MaskToken;
                }
                else if (u < MaskShare + RandomShare)
                {
                    replacements[i] = random.Next(VocabularySize);
                }
                else
                {
                    replacements[i] = sequence.Token(i);
                }
            }

            return sequence.Mask(replacements);
        }
    }

    /// <summary>
    /// Span masking (SpanBERT): spans of geometric length (mean <see cref="MeanSpanLength"/>, at most
    /// <see cref="MaxSpanLength"/>) are replaced by the mask token until about <see cref="Rate"/> of the tokens are
    /// masked. Every masked token keeps its place (spans are not collapsed into one sentinel), so the targets are those
    /// of <see cref="TokenMasking"/>
    /// </summary>
    public sealed class SpanMasking : TokenAugmentation
    {
        public SpanMasking(int maskToken, float rate = 0.15f, float meanSpanLength = 3, int maxSpanLength = 10, float probability = 1)
            : base(probability)
        {
            if (!(rate >= 0 && rate <= 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be in [0, 1]");
            if (!(meanSpanLength >= 1) || float.IsInfinity(meanSpanLength)) throw new ArgumentOutOfRangeException(nameof(meanSpanLength), meanSpanLength, "Must be at least 1");
            if (maxSpanLength < 1) throw new ArgumentOutOfRangeException(nameof(maxSpanLength), maxSpanLength, "Must be at least 1");
            MaskToken = maskToken;
            Rate = rate;
            MeanSpanLength = meanSpanLength;
            MaxSpanLength = maxSpanLength;
        }

        public int MaskToken { get; }

        public float Rate { get; }

        public float MeanSpanLength { get; }

        public int MaxSpanLength { get; }

        public override TokenSequence Apply(TokenSequence sequence, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            int budget = (int)Math.Round(Rate * sequence.Count);
            var replacements = new Dictionary<int, int>();
            double p = 1 / (double)MeanSpanLength;
            for (int attempt = 0; replacements.Count < budget && attempt < 10 * sequence.Count; attempt++)
            {
                int length = p >= 1 ? 1 : 1 + (int)Math.Floor(Math.Log(1 - random.NextDouble()) / Math.Log(1 - p));
                length = Math.Min(Math.Min(length, MaxSpanLength), Math.Min(budget - replacements.Count, sequence.Count));
                int start = random.Next(sequence.Count - length + 1);
                for (int i = start; i < start + length; i++)
                {
                    if (Free(sequence, i)) replacements[i] = MaskToken;
                }
            }

            return sequence.Mask(replacements);
        }
    }

    /// <summary>
    /// Deletes every token with chance <see cref="Rate"/> (EDA's random deletion), never all of them. Labels go with
    /// their tokens; use it on whole texts before cutting next-token windows, or for sequence-level targets
    /// </summary>
    public sealed class TokenDeletion : TokenAugmentation
    {
        public TokenDeletion(float rate = 0.1f, float probability = 1)
            : base(probability)
        {
            if (!(rate >= 0 && rate <= 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be in [0, 1]");
            Rate = rate;
        }

        public float Rate { get; }

        public override TokenSequence Apply(TokenSequence sequence, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var kept = new List<int>(sequence.Count);
            for (int i = 0; i < sequence.Count; i++)
            {
                if (!ProtectedTokens.Contains(sequence.Token(i)) && random.NextDouble() < Rate) continue;
                kept.Add(i);
            }

            if (kept.Count == 0 && sequence.Count > 0) kept.Add(random.Next(sequence.Count));
            return sequence.Pick(kept, Array.Empty<int>(), 0);
        }
    }

    /// <summary>
    /// Swaps <see cref="Count"/> random pairs of tokens (EDA's random swap); labels go with their tokens
    /// </summary>
    public sealed class TokenSwap : TokenAugmentation
    {
        public TokenSwap(int count = 1, float probability = 1)
            : base(probability)
        {
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one swap is needed");
            Count = count;
        }

        public int Count { get; }

        public override TokenSequence Apply(TokenSequence sequence, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var free = new List<int>();
            for (int i = 0; i < sequence.Count; i++)
            {
                if (!ProtectedTokens.Contains(sequence.Token(i))) free.Add(i);
            }

            int[] order = Enumerable.Range(0, sequence.Count).ToArray();
            if (free.Count < 2) return sequence.Pick(order, Array.Empty<int>(), 0);

            for (int swap = 0; swap < Count; swap++)
            {
                int a = random.Next(free.Count), b = random.Next(free.Count - 1);
                if (b >= a) b++;
                (order[free[a]], order[free[b]]) = (order[free[b]], order[free[a]]);
            }

            return sequence.Pick(order, Array.Empty<int>(), 0);
        }
    }

    /// <summary>
    /// Inserts <see cref="Count"/> tokens at random places (EDA's random insertion): a random token of the vocabulary
    /// when <see cref="VocabularySize"/> is set, otherwise a copy of a random token of the sequence. Inserted tokens get
    /// the label <see cref="InsertedLabel"/> and the source -1
    /// </summary>
    public sealed class TokenInsertion : TokenAugmentation
    {
        public TokenInsertion(int count = 1, int? vocabularySize = null, int insertedLabel = -1, float probability = 1)
            : base(probability)
        {
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one insertion is needed");
            if (vocabularySize < 1) throw new ArgumentOutOfRangeException(nameof(vocabularySize), vocabularySize, "The vocabulary must hold a token");
            Count = count;
            VocabularySize = vocabularySize;
            InsertedLabel = insertedLabel;
        }

        public int Count { get; }

        public int? VocabularySize { get; }

        public int InsertedLabel { get; }

        public override TokenSequence Apply(TokenSequence sequence, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            ArgumentNullException.ThrowIfNull(random);
            var positions = Enumerable.Range(0, sequence.Count).ToList();
            var inserted = new List<int>();
            if (sequence.Count == 0 && VocabularySize == null) return sequence.Pick(positions, inserted, InsertedLabel);

            for (int k = 0; k < Count; k++)
            {
                int token = VocabularySize is int size ? random.Next(size) : sequence.Token(random.Next(sequence.Count));
                int at = random.Next(positions.Count + 1);
                positions.Insert(at, -1);

                // the inserted tokens are read in order of their places
                int before = 0;
                for (int i = 0; i < at; i++)
                {
                    if (positions[i] < 0) before++;
                }

                inserted.Insert(before, token);
            }

            return sequence.Pick(positions, inserted, InsertedLabel);
        }
    }

    /// <summary>
    /// Token steps applied one after another, each with its probability, from seeded random numbers
    /// </summary>
    public sealed class TokenAugmentationPipeline : IEnumerable<ITokenAugmentation>
    {
        private readonly List<ITokenAugmentation> steps = new List<ITokenAugmentation>();
        private int? seed;
        private Random random;

        /// <summary>
        /// Seed of the pipeline's own random numbers; null draws one. Setting it starts them again
        /// </summary>
        public int? Seed
        {
            get => seed;
            set
            {
                seed = value;
                random = null;
            }
        }

        public int Count => steps.Count;

        public void Add(ITokenAugmentation step) => steps.Add(step ?? throw new ArgumentNullException(nameof(step)));

        /// <summary>
        /// Augments <paramref name="tokens"/> (with aligned <paramref name="labels"/> or none), drawing from
        /// <paramref name="random"/> or, when it is null, the pipeline's own seeded random numbers
        /// </summary>
        public TokenSequence Apply(IReadOnlyList<int> tokens, IReadOnlyList<int> labels = null, Random random = null)
        {
            random ??= this.random ??= AugmentationRandom.Create(seed);
            var sequence = new TokenSequence(tokens, labels);
            foreach (ITokenAugmentation step in steps)
            {
                if (Draw.Chance(random, step.Probability)) sequence = step.Apply(sequence, random);
            }

            return sequence;
        }

        /// <summary>
        /// Starts the pipeline's own random numbers again from <see cref="Seed"/>
        /// </summary>
        public void Reset() => random = null;

        public IEnumerator<ITokenAugmentation> GetEnumerator() => steps.GetEnumerator();

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
