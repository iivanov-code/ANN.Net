using System.Collections.Generic;
using System.ComponentModel;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Unigram language model tokenizer as in SentencePiece: words start with "▁" (U+2581), which stands for the space
    /// before them, and the text is split into the most likely sequence of pieces
    /// </summary>
    public class UnigramTokenizerSettings
    {
        /// <summary>
        /// Target vocabulary size, special tokens and byte tokens included. Training always keeps every character of the
        /// corpus, so a corpus with more distinct characters ends with a larger vocabulary
        /// </summary>
        [DefaultValue(8000)]
        public int VocabularySize { get; set; } = 8000;

        /// <summary>
        /// Reserved tokens, given the first ids in order. They are matched as whole tokens in the text and never split
        /// </summary>
        public IList<string> SpecialTokens { get; set; } = new List<string> { "<unk>", "<s>", "</s>" };

        /// <summary>
        /// Token of the characters the vocabulary does not hold; must be one of the special tokens
        /// </summary>
        [DefaultValue("<unk>")]
        public string UnknownToken { get; set; } = "<unk>";

        /// <summary>
        /// Adds the 256 byte tokens &lt;0x00&gt; ... &lt;0xFF&gt; and encodes unknown characters as their UTF-8 bytes
        /// instead of the unknown token, so that every text round trips
        /// </summary>
        public bool ByteFallback { get; set; }

        /// <summary>
        /// Applies Unicode compatibility normalization (NFKC) to the text first
        /// </summary>
        [DefaultValue(true)]
        public bool CompatibilityNormalization { get; set; } = true;

        /// <summary>
        /// Lower-cases the text (culture-invariant, full Unicode mapping)
        /// </summary>
        public bool LowerCase { get; set; }

        /// <summary>
        /// Longest piece, in characters, that training considers
        /// </summary>
        [DefaultValue(16)]
        public int MaximumPieceLength { get; set; } = 16;

        /// <summary>
        /// Number of substrings, the most frequent ones, that training starts from
        /// </summary>
        [DefaultValue(1000000)]
        public int SeedSize { get; set; } = 1000000;

        /// <summary>
        /// Fraction of the pieces kept by each pruning step of training, in (0, 1)
        /// </summary>
        [DefaultValue(0.75)]
        public double ShrinkingFactor { get; set; } = 0.75;

        /// <summary>
        /// Expectation-maximization iterations between two pruning steps
        /// </summary>
        [DefaultValue(2)]
        public int EmIterations { get; set; } = 2;

        /// <summary>
        /// Subword regularization; null encodes every text with its most likely segmentation
        /// </summary>
        public SubwordSamplingSettings Sampling { get; set; }
    }
}
