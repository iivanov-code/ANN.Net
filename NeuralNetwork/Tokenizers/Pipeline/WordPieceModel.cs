using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// WordPiece: a word is split greedily into the longest piece of the vocabulary that starts it, then the longest
    /// piece (with the continuation prefix) that starts the rest, and so on; a word that cannot be split completely, or
    /// that is too long, is the unknown token
    /// </summary>
    internal sealed class WordPieceModel : TokenModel
    {
        public const string Type = "WordPiece";

        private readonly TokenVocabulary vocabulary;

        public WordPieceModel(TokenVocabulary vocabulary, string unknownToken, string continuingSubwordPrefix, int maximumCharactersPerWord)
        {
            this.vocabulary = vocabulary ?? throw new ArgumentNullException(nameof(vocabulary));
            UnknownToken = unknownToken ?? throw new InvalidDataException("A WordPiece model needs an unknown token");
            ContinuingSubwordPrefix = continuingSubwordPrefix ?? string.Empty;
            MaximumCharactersPerWord = maximumCharactersPerWord;
        }

        public override TokenVocabulary Vocabulary => vocabulary;

        public override string UnknownToken { get; }

        public string ContinuingSubwordPrefix { get; }

        public int MaximumCharactersPerWord { get; }

        public override void Tokenize(string word, List<int> ids, SubwordSampler sampler)
        {
            if (word.Length == 0) return;

            if (TextRules.CountCodePoints(word) > MaximumCharactersPerWord)
            {
                ids.Add(UnknownId());
                return;
            }

            int count = ids.Count;
            int start = 0;
            while (start < word.Length)
            {
                int end = word.Length;
                int found = -1;
                while (start < end)
                {
                    string piece = word.Substring(start, end - start);
                    if (start > 0) piece = ContinuingSubwordPrefix + piece;
                    if (vocabulary.TryGetId(piece, out found)) break;

                    found = -1;
                    // shorter by one code point
                    end -= char.IsLowSurrogate(word[end - 1]) && end - 2 >= start && char.IsHighSurrogate(word[end - 2]) ? 2 : 1;
                }

                if (found < 0)
                {
                    ids.RemoveRange(count, ids.Count - count);
                    ids.Add(UnknownId());
                    return;
                }

                ids.Add(found);
                start = end;
            }
        }

        private int UnknownId() =>
            vocabulary.TryGetId(UnknownToken, out int id) ? id : throw new InvalidOperationException($"The unknown token '{UnknownToken}' is not in the vocabulary");

        public override void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("type", Type);
            writer.WriteString("unk_token", UnknownToken);
            writer.WriteString("continuing_subword_prefix", ContinuingSubwordPrefix);
            writer.WriteNumber("max_input_chars_per_word", MaximumCharactersPerWord);
            vocabulary.WriteObject(writer, "vocab");
            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// Every word is one token of the vocabulary, or the unknown token
    /// </summary>
    internal sealed class WordLevelModel : TokenModel
    {
        public const string Type = "WordLevel";

        private readonly TokenVocabulary vocabulary;

        public WordLevelModel(TokenVocabulary vocabulary, string unknownToken)
        {
            this.vocabulary = vocabulary ?? throw new ArgumentNullException(nameof(vocabulary));
            UnknownToken = unknownToken;
        }

        public override TokenVocabulary Vocabulary => vocabulary;

        public override string UnknownToken { get; }

        public override void Tokenize(string word, List<int> ids, SubwordSampler sampler)
        {
            if (vocabulary.TryGetId(word, out int id))
            {
                ids.Add(id);
            }
            else if (UnknownToken != null && vocabulary.TryGetId(UnknownToken, out int unknown))
            {
                ids.Add(unknown);
            }
            else
            {
                throw new InvalidOperationException($"The word '{word}' is not in the vocabulary and the vocabulary has no unknown token");
            }
        }

        public override void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("type", Type);
            vocabulary.WriteObject(writer, "vocab");
            if (UnknownToken != null) writer.WriteString("unk_token", UnknownToken);
            else writer.WriteNull("unk_token");
            writer.WriteEndObject();
        }
    }
}
