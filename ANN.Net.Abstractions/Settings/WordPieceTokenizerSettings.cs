using System.Collections.Generic;
using System.ComponentModel;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// WordPiece tokenizer with the text cleaning and word splitting of BERT
    /// </summary>
    public class WordPieceTokenizerSettings
    {
        /// <summary>
        /// Target vocabulary size, special tokens included. Training always keeps every character of the corpus, so a
        /// corpus with more distinct characters ends with a larger vocabulary
        /// </summary>
        [DefaultValue(30000)]
        public int VocabularySize { get; set; } = 30000;

        /// <summary>
        /// Reserved tokens, given the first ids in order. They are matched as whole tokens in the text and never split
        /// </summary>
        public IList<string> SpecialTokens { get; set; } = new List<string> { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" };

        /// <summary>
        /// Token of the words that cannot be split into pieces of the vocabulary; must be one of the special tokens
        /// </summary>
        [DefaultValue("[UNK]")]
        public string UnknownToken { get; set; } = "[UNK]";

        /// <summary>
        /// Token put before the text when the special tokens are added; null for none. Must be a special token
        /// </summary>
        [DefaultValue("[CLS]")]
        public string ClassificationToken { get; set; } = "[CLS]";

        /// <summary>
        /// Token put after the text when the special tokens are added; null for none. Must be a special token
        /// </summary>
        [DefaultValue("[SEP]")]
        public string SeparatorToken { get; set; } = "[SEP]";

        /// <summary>
        /// Prefix of the pieces that continue a word
        /// </summary>
        [DefaultValue("##")]
        public string ContinuingSubwordPrefix { get; set; } = "##";

        /// <summary>
        /// Words of more characters (Unicode code points) than this become the unknown token
        /// </summary>
        [DefaultValue(100)]
        public int MaximumCharactersPerWord { get; set; } = 100;

        /// <summary>
        /// Lower-cases the text (culture-invariant, full Unicode mapping)
        /// </summary>
        [DefaultValue(true)]
        public bool LowerCase { get; set; } = true;

        /// <summary>
        /// Removes accents (decomposes the text and drops the non-spacing marks); null follows <see cref="LowerCase"/>
        /// as BERT does
        /// </summary>
        public bool? StripAccents { get; set; }

        /// <summary>
        /// Surrounds every CJK ideograph with spaces so that each is a word
        /// </summary>
        [DefaultValue(true)]
        public bool HandleChineseCharacters { get; set; } = true;

        /// <summary>
        /// Removes control characters and turns every kind of white space into a space
        /// </summary>
        [DefaultValue(true)]
        public bool CleanText { get; set; } = true;

        /// <summary>
        /// Training stops when no adjacent pair of pieces occurs at least this many times
        /// </summary>
        [DefaultValue(2)]
        public int MinimumPairFrequency { get; set; } = 2;
    }
}
