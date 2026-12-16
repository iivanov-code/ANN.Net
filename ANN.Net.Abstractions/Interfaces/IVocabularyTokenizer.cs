using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A tokenizer whose tokens are strings of a vocabulary: WordPiece, unigram, SentencePiece and the tokenizers loaded
    /// from the files of other libraries. Unlike what <see cref="ITokenizer.SpecialTokens"/> says of tokenizers in
    /// general, these find their special and added tokens written in the text, as the libraries they come from do:
    /// "a [MASK] b" encodes [MASK] as its one id
    /// </summary>
    public interface IVocabularyTokenizer : ITokenizer
    {
        /// <summary>
        /// The token that stands for text the vocabulary cannot represent; null when the tokenizer has none
        /// </summary>
        string UnknownToken { get; }

        /// <summary>
        /// The id of <paramref name="token"/>, or null when it is not in the vocabulary
        /// </summary>
        int? TokenToId(string token);

        /// <summary>
        /// The token of <paramref name="id"/>, or null when no token has that id
        /// </summary>
        string IdToToken(int id);

        /// <summary>
        /// The tokens of <see cref="ITokenizer.Encode"/> as strings
        /// </summary>
        IReadOnlyList<string> Tokenize(string text);

        /// <summary>
        /// Like <see cref="ITokenizer.Encode"/>; with <paramref name="addSpecialTokens"/> the post-processor of the
        /// tokenizer also adds its special tokens around the text (for example [CLS] ... [SEP])
        /// </summary>
        int[] Encode(string text, bool addSpecialTokens);

        /// <summary>
        /// Like <see cref="ITokenizer.Decode"/>; with <paramref name="skipSpecialTokens"/> the special tokens are left out
        /// </summary>
        string Decode(IEnumerable<int> tokens, bool skipSpecialTokens);
    }
}
