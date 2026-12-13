using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// fastText embedding network: word2vec with negative sampling where a word is represented by its own vector
    /// together with the vectors of its character n-grams, so words outside the vocabulary get a vector too.
    /// The token ids of <see cref="IEmbeddingNetwork"/> are the positions of the words in <see cref="Words"/>,
    /// and the embedding of a token is the mean of its word vector and its n-gram vectors
    /// </summary>
    public interface IFastTextNetwork : IEmbeddingNetwork
    {
        /// <summary>
        /// The vocabulary; the position of a word is its token id
        /// </summary>
        IReadOnlyList<string> Words { get; }

        /// <summary>
        /// Number of rows the character n-grams are hashed into; 0 when subwords are off
        /// </summary>
        int BucketCount { get; }

        /// <summary>
        /// Token id of the word, or -1 when the word is not in the vocabulary
        /// </summary>
        int GetToken(string word);

        /// <summary>
        /// Token ids of the words that are in the vocabulary, in order; the other words are left out
        /// </summary>
        int[] Encode(IEnumerable<string> words);

        /// <summary>
        /// The character n-grams of the word, from the shortest at every position, with &lt; and &gt;
        /// marking its start and end: "where" with n from 3 to 4 gives "&lt;wh", "&lt;whe", "whe", "wher", ...
        /// Empty when subwords are off
        /// </summary>
        IReadOnlyList<string> GetSubwords(string word);

        /// <summary>
        /// Vector of any word: the embedding of its token for a word of the vocabulary, the mean of its n-gram vectors
        /// for any other word, and the zero vector for a word outside the vocabulary that has no n-grams
        /// </summary>
        Quad[] GetWordVector(string word);

        /// <summary>
        /// Cosine similarity of the vectors of two words, which do not have to be in the vocabulary
        /// </summary>
        Quad CosineSimilarity(string first, string second);

        /// <summary>
        /// The words of the vocabulary whose vectors are closest to the vector of the given word, most similar first.
        /// The word does not have to be in the vocabulary; when it is, it is left out of the result
        /// </summary>
        IReadOnlyList<(string Word, Quad Similarity)> MostSimilar(string word, int count);

        /// <summary>
        /// One training pass over sentences of words, as <see cref="IEmbeddingNetwork.Train"/> does over token ids.
        /// Words outside the vocabulary are left out of the sentences. Returns the mean loss per sample
        /// </summary>
        Quad Train(IEnumerable<string[]> sentences);
    }
}
