using System.Collections.Generic;
using System.ComponentModel;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Byte pair encoding over characters in the style of SentencePiece: words start with "▁" (U+2581), which stands
    /// for the space before them, merges join characters into longer pieces and unknown characters fall back to their
    /// UTF-8 bytes
    /// </summary>
    public class SentencePieceBpeTokenizerSettings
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
        [DefaultValue(true)]
        public bool ByteFallback { get; set; } = true;

        /// <summary>
        /// Applies Unicode compatibility normalization (NFKC) to the text first
        /// </summary>
        public bool CompatibilityNormalization { get; set; }

        /// <summary>
        /// Lower-cases the text (culture-invariant, full Unicode mapping)
        /// </summary>
        public bool LowerCase { get; set; }

        /// <summary>
        /// Training stops when the most frequent adjacent pair occurs fewer times than this
        /// </summary>
        [DefaultValue(2)]
        public int MinimumPairFrequency { get; set; } = 2;
    }
}
