using System;
using System.Collections.Generic;
using System.Text;

namespace ANN.Net.Embeddings
{
    /// <summary>
    /// Character n-grams of a word and the hash that maps them to rows, as in fastText
    /// </summary>
    internal static class Subwords
    {
        public const char BEGIN_OF_WORD = '<';
        public const char END_OF_WORD = '>';

        private const uint FNV_OFFSET_BASIS = 2166136261;
        private const uint FNV_PRIME = 16777619;

        /// <summary>
        /// The n-grams of length <paramref name="minN"/> to <paramref name="maxN"/> of the word wrapped in &lt; and &gt;,
        /// counted in characters (a surrogate pair is one character), from the shortest at every position.
        /// A single &lt; or &gt; is never an n-gram. Empty when <paramref name="maxN"/> is 0
        /// </summary>
        public static List<string> Extract(string word, int minN, int maxN)
        {
            if (word == null) throw new ArgumentNullException(nameof(word));

            List<string> ngrams = new List<string>();
            if (maxN < 1)
            {
                return ngrams;
            }

            string marked = BEGIN_OF_WORD + word + END_OF_WORD;

            // start of every character in the marked word, and its end as the last entry
            List<int> starts = new List<int>(marked.Length + 1);
            for (int i = 0; i < marked.Length; i++)
            {
                starts.Add(i);
                if (char.IsHighSurrogate(marked[i]) && i + 1 < marked.Length && char.IsLowSurrogate(marked[i + 1]))
                {
                    i++;
                }
            }

            int length = starts.Count;
            starts.Add(marked.Length);

            for (int i = 0; i < length; i++)
            {
                for (int n = 1; n <= maxN && i + n <= length; n++)
                {
                    if (n < minN) continue;
                    if (n == 1 && (i == 0 || i + n == length)) continue;

                    ngrams.Add(marked.Substring(starts[i], starts[i + n] - starts[i]));
                }
            }

            return ngrams;
        }

        /// <summary>
        /// 32 bit FNV-1a hash of the UTF-8 bytes of the text
        /// </summary>
        public static uint Hash(string text)
        {
            if (text == null) throw new ArgumentNullException(nameof(text));

            uint hash = FNV_OFFSET_BASIS;
            foreach (byte value in Encoding.UTF8.GetBytes(text))
            {
                hash ^= value;
                hash *= FNV_PRIME;
            }

            return hash;
        }
    }
}
