using System.Text.Json;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// A WordPiece, unigram or SentencePiece tokenizer, or one loaded from the files of another library: its steps in the
    /// tokenizer.json format, and the settings it trains with
    /// </summary>
    internal sealed class SubwordTokenizerDocument
    {
        /// <summary>
        /// Vocabulary, scores, merges, added tokens and every step, as in a tokenizer.json file
        /// </summary>
        public JsonElement Pipeline { get; set; }

        public WordPieceTokenizerSettings WordPiece { get; set; }

        public UnigramTokenizerSettings Unigram { get; set; }

        public SentencePieceBpeTokenizerSettings SentencePieceBpe { get; set; }

        public SubwordSamplingSettings Sampling { get; set; }

        public RandomDocument Random { get; set; }
    }
}
