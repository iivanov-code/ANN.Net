using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Embeddings
{
    internal static class WordVocabulary
    {
        /// <summary>
        /// The distinct words that occur at least <paramref name="minCount"/> times, the most frequent first and words
        /// with the same count in ordinal order, so the result does not depend on the order of the sentences
        /// </summary>
        public static IReadOnlyList<string> Build(IEnumerable<string[]> sentences, int minCount)
        {
            if (sentences == null) throw new ArgumentNullException(nameof(sentences));
            if (minCount < 1) throw new ArgumentOutOfRangeException(nameof(minCount), "Must be greater than 0");

            Dictionary<string, long> counts = new Dictionary<string, long>(StringComparer.Ordinal);
            foreach (string[] sentence in sentences)
            {
                if (sentence == null) throw new ArgumentException("Sentences must not contain null", nameof(sentences));

                foreach (string word in sentence)
                {
                    if (string.IsNullOrEmpty(word)) throw new ArgumentException("Words must not be null or empty", nameof(sentences));

                    counts[word] = counts.TryGetValue(word, out long count) ? count + 1 : 1;
                }
            }

            return counts.Where(pair => pair.Value >= minCount)
                         .OrderByDescending(pair => pair.Value)
                         .ThenBy(pair => pair.Key, StringComparer.Ordinal)
                         .Select(pair => pair.Key)
                         .ToList();
        }
    }
}
