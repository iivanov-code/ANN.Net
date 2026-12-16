using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Tokenizers;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net
{
    /// <summary>
    /// Loads the pretrained vocabularies of other libraries, so that the ids match those that networks imported from
    /// them (for example with <see cref="OnnxImporter"/>) were trained on. The tokenizers save and load with
    /// <see cref="ModelSerializer"/> like the ones the library trains. A file that needs a component the library does
    /// not implement is refused with a <see cref="NotSupportedException"/> naming it, rather than loaded with a step
    /// missing
    /// </summary>
    public static class TokenizerLoader
    {
        /// <summary>
        /// A tokenizer.json file of the Hugging Face tokenizers library: WordPiece, unigram, BPE (byte-level or with
        /// SentencePiece's "▁" and byte fallback) and word-level models, their added tokens, normalizers,
        /// pre-tokenizers, post-processors and decoders. Truncation and padding settings are ignored
        /// </summary>
        /// <param name="sampling">Subword regularization of unigram models; null encodes with the most likely
        /// segmentation</param>
        public static IVocabularyTokenizer FromHuggingFace(string filePath, SubwordSamplingSettings sampling = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.OpenRead(filePath);
            return FromHuggingFace(stream, sampling);
        }

        public static IVocabularyTokenizer FromHuggingFace(Stream stream, SubwordSamplingSettings sampling = null)
        {
            ArgumentNullException.ThrowIfNull(stream);

            try
            {
                using JsonDocument document = JsonDocument.Parse(stream, new JsonDocumentOptions { MaxDepth = 256 });
                return new SubwordTokenizer(TokenizerJsonReader.Read(document.RootElement, false), null, sampling);
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException("The tokenizer.json file is not valid JSON", exception);
            }
            catch (InvalidOperationException exception)
            {
                throw new InvalidDataException($"The tokenizer.json file is not valid: {exception.Message}", exception);
            }
        }

        /// <summary>
        /// A SentencePiece model file (.model) of a unigram or BPE model, with its normalization rules, byte fallback,
        /// user-defined and control pieces. Encodings and decodings are those of the SentencePiece library: control
        /// pieces such as &lt;s&gt; are not recognized in the text, unknown pieces decode to " ⁇ "
        /// </summary>
        /// <param name="sampling">Subword regularization of unigram models; null encodes with the most likely
        /// segmentation</param>
        public static IVocabularyTokenizer FromSentencePiece(string filePath, SubwordSamplingSettings sampling = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            return FromSentencePiece(File.ReadAllBytes(filePath), sampling);
        }

        public static IVocabularyTokenizer FromSentencePiece(Stream stream, SubwordSamplingSettings sampling = null)
        {
            ArgumentNullException.ThrowIfNull(stream);

            using var memory = new MemoryStream();
            stream.CopyTo(memory);
            return FromSentencePiece(memory.ToArray(), sampling);
        }

        private static SubwordTokenizer FromSentencePiece(byte[] data, SubwordSamplingSettings sampling) =>
            new SubwordTokenizer(SentencePieceModelReader.Read(data), null, sampling);

        /// <summary>
        /// A BERT vocab.txt file (one token per line, the line number is the id) with BERT's normalization and word
        /// splitting. <paramref name="settings"/> gives the lower-casing, accent stripping, unknown token, special tokens
        /// and continuation prefix (the defaults are those of uncased BERT); its vocabulary size is ignored. The special
        /// tokens the vocabulary holds are matched whole in the text
        /// </summary>
        public static IVocabularyTokenizer FromWordPieceVocabulary(string filePath, WordPieceTokenizerSettings settings = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.OpenRead(filePath);
            return FromWordPieceVocabulary(stream, settings);
        }

        public static IVocabularyTokenizer FromWordPieceVocabulary(Stream stream, WordPieceTokenizerSettings settings = null)
        {
            ArgumentNullException.ThrowIfNull(stream);

            var tokens = new List<string>();
            using (var reader = new StreamReader(stream, Encoding.UTF8, true, 4096, leaveOpen: true))
            {
                for (string line = reader.ReadLine(); line != null; line = reader.ReadLine()) tokens.Add(line.TrimEnd('\r', '\n'));
            }

            if (tokens.Count == 0) throw new InvalidDataException("The vocabulary file is empty");

            var trainer = new WordPieceTrainer(settings ?? new WordPieceTokenizerSettings());
            return new SubwordTokenizer(trainer.Build(new TokenVocabulary(tokens)));
        }

        /// <summary>
        /// The vocab.json and merges.txt files of a byte-level BPE vocabulary (GPT-2 style: every byte written as a
        /// printable character, the space as "Ġ"), with GPT-2's word splitting. Tokens of the vocabulary written as
        /// &lt;|...|&gt; are matched whole in the text as special tokens
        /// </summary>
        public static IVocabularyTokenizer FromBpeVocabulary(string vocabularyFilePath, string mergesFilePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(vocabularyFilePath);
            ArgumentException.ThrowIfNullOrEmpty(mergesFilePath);

            using FileStream vocabulary = File.OpenRead(vocabularyFilePath);
            using FileStream merges = File.OpenRead(mergesFilePath);
            return FromBpeVocabulary(vocabulary, merges);
        }

        public static IVocabularyTokenizer FromBpeVocabulary(Stream vocabulary, Stream merges)
        {
            ArgumentNullException.ThrowIfNull(vocabulary);
            ArgumentNullException.ThrowIfNull(merges);

            TokenVocabulary tokens;
            try
            {
                using JsonDocument document = JsonDocument.Parse(vocabulary);
                if (document.RootElement.ValueKind != JsonValueKind.Object) throw new InvalidDataException("The vocabulary file must map tokens to ids");
                tokens = new TokenVocabulary(document.RootElement.EnumerateObject().Select(x => new KeyValuePair<string, int>(x.Name, x.Value.GetInt32())));
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException("The vocabulary file is not valid JSON", exception);
            }

            var pairs = new List<(string Left, string Right)>();
            using (var reader = new StreamReader(merges, Encoding.UTF8, true, 4096, leaveOpen: true))
            {
                for (string line = reader.ReadLine(); line != null; line = reader.ReadLine())
                {
                    if (line.StartsWith("#version", StringComparison.Ordinal) || line.Length == 0) continue;

                    string[] parts = line.Split(' ');
                    if (parts.Length != 2) throw new InvalidDataException($"The merge '{line}' is not two tokens separated by a space");
                    pairs.Add((parts[0], parts[1]));
                }
            }

            var model = new BpeModel(tokens, pairs, null, null, null, false, false, false);
            List<AddedToken> specials = tokens.Tokens.Select((token, id) => (Token: token, Id: id))
                                              .Where(x => x.Token != null && x.Token.Length > 4 && x.Token.StartsWith("<|", StringComparison.Ordinal)
                                                          && x.Token.EndsWith("|>", StringComparison.Ordinal))
                                              .Select(x => new AddedToken(x.Id, x.Token, true)).ToList();
            var pipeline = new TokenizerPipeline(model, null, new ByteLevelPreTokenizer(false, true, true), new ByteLevelPostProcessor(true, false, true),
                                                 new ByteLevelDecoder(true, true, true), specials);
            return new SubwordTokenizer(pipeline);
        }

        /// <summary>
        /// Writes a tokenizer of the library (trained, or loaded from tokenizer.json, vocab.txt or vocab.json files) as a
        /// tokenizer.json file that the tokenizers library reads. Tokenizers loaded from SentencePiece model files use
        /// steps of their own and cannot be written
        /// </summary>
        public static void SaveHuggingFace(IVocabularyTokenizer tokenizer, string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.Create(filePath);
            SaveHuggingFace(tokenizer, stream);
        }

        public static void SaveHuggingFace(IVocabularyTokenizer tokenizer, Stream stream)
        {
            ArgumentNullException.ThrowIfNull(tokenizer);
            ArgumentNullException.ThrowIfNull(stream);

            if (tokenizer is not SubwordTokenizer subword) throw new NotSupportedException($"Saving a {tokenizer.GetType().Name} as tokenizer.json is not supported");
            if (subword.Pipeline.Model is ScoredBpeModel || subword.Pipeline.Model is UnigramModel { SentencePiece: true })
                throw new NotSupportedException("A tokenizer loaded from a SentencePiece model file cannot be written as tokenizer.json");

            byte[] json = subword.Pipeline.ToJson();
            stream.Write(json, 0, json.Length);
        }
    }
}
