using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// The vocabulary of a tokenizer and the algorithm that splits a word into its tokens
    /// </summary>
    internal abstract class TokenModel
    {
        public abstract TokenVocabulary Vocabulary { get; }

        /// <summary>
        /// Token of what the vocabulary cannot represent; null for none
        /// </summary>
        public virtual string UnknownToken => null;

        /// <summary>
        /// Tokens of the model that are special without being added tokens (the control tokens of SentencePiece)
        /// </summary>
        public virtual IEnumerable<int> SpecialIds => Enumerable.Empty<int>();

        /// <summary>
        /// Adds the ids of the tokens of <paramref name="word"/>; <paramref name="sampler"/> draws a segmentation when
        /// the model supports it and it is not null
        /// </summary>
        public abstract void Tokenize(string word, List<int> ids, SubwordSampler sampler);

        /// <summary>
        /// Writes the model in the tokenizer.json format
        /// </summary>
        public abstract void Write(Utf8JsonWriter writer);
    }

    /// <summary>
    /// Tokens by id and ids by token; ids may have gaps
    /// </summary>
    internal sealed class TokenVocabulary
    {
        private readonly Dictionary<string, int> ids;
        private readonly string[] tokens;

        /// <summary>
        /// The position of every token is its id; of repeated tokens the last position is the id
        /// </summary>
        public TokenVocabulary(IReadOnlyList<string> tokens)
        {
            this.tokens = tokens.ToArray();
            ids = new Dictionary<string, int>(tokens.Count, StringComparer.Ordinal);
            for (int i = 0; i < tokens.Count; i++)
            {
                if (tokens[i] == null) throw new InvalidDataException("A token of the vocabulary is missing");
                ids[tokens[i]] = i;
            }
        }

        public TokenVocabulary(IEnumerable<KeyValuePair<string, int>> entries)
        {
            ids = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var (token, id) in entries)
            {
                if (id < 0) throw new InvalidDataException($"The token '{token}' has the negative id {id}");
                if (!ids.TryAdd(token, id)) throw new InvalidDataException($"The token '{token}' appears twice in the vocabulary");
            }

            tokens = new string[ids.Count == 0 ? 0 : ids.Values.Max() + 1];
            foreach (var (token, id) in ids)
            {
                if (tokens[id] != null) throw new InvalidDataException($"The tokens '{tokens[id]}' and '{token}' have the same id {id}");
                tokens[id] = token;
            }
        }

        /// <summary>
        /// Largest id + 1
        /// </summary>
        public int Count => tokens.Length;

        public bool TryGetId(string token, out int id) => ids.TryGetValue(token, out id);

        public bool Contains(string token) => ids.ContainsKey(token);

        public int Id(string token) => ids.TryGetValue(token, out int id) ? id : throw new InvalidDataException($"The token '{token}' is not in the vocabulary");

        public string Token(int id) => id >= 0 && id < tokens.Length ? tokens[id] : null;

        public IReadOnlyList<string> Tokens => tokens;

        /// <summary>
        /// {"token": id, ...} in the order of the ids
        /// </summary>
        public void WriteObject(Utf8JsonWriter writer, string name)
        {
            writer.WriteStartObject(name);
            for (int id = 0; id < tokens.Length; id++)
            {
                if (tokens[id] != null && ids[tokens[id]] == id) writer.WriteNumber(tokens[id], id);
            }

            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// A trie over UTF-16 units that finds every key that starts at a position of a text
    /// </summary>
    internal sealed class PrefixTrie
    {
        private readonly Dictionary<long, int> children = new Dictionary<long, int>();
        private readonly List<int> values = new List<int> { -1 };

        public void Add(string key, int value)
        {
            int node = 0;
            foreach (char c in key)
            {
                long edge = ((long)node << 16) | c;
                if (!children.TryGetValue(edge, out int child))
                {
                    child = values.Count;
                    values.Add(-1);
                    children.Add(edge, child);
                }

                node = child;
            }

            values[node] = value;
        }

        /// <summary>
        /// Fills <paramref name="results"/> with the keys that start at <paramref name="start"/>, shortest first, as their
        /// length and value
        /// </summary>
        public void CommonPrefixes(string text, int start, List<(int Length, int Value)> results, int maximumLength = int.MaxValue)
        {
            results.Clear();
            int node = 0;
            for (int i = start; i < text.Length && i - start < maximumLength; i++)
            {
                if (!children.TryGetValue(((long)node << 16) | text[i], out node)) return;
                if (values[node] >= 0) results.Add((i - start + 1, values[node]));
            }
        }
    }

    /// <summary>
    /// The random draws and the settings of subword regularization
    /// </summary>
    internal sealed class SubwordSampler
    {
        public SubwordSampler(Random random, double alpha, int nBestSize)
        {
            Random = random;
            Alpha = alpha;
            NBestSize = nBestSize;
        }

        public Random Random { get; }

        public double Alpha { get; }

        public int NBestSize { get; }
    }
}
