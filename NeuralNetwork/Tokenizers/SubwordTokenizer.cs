using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Serialization;
using ANN.Net.Tokenizers.Pipeline;
using ANN.Net.Utils;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// The steps of a tokenizer, as in the tokenizers library: added tokens are cut out of the text, the rest is
    /// normalized, split into words, and every word into tokens by the model; the post-processor adds special tokens
    /// and the decoder turns tokens back into text
    /// </summary>
    internal sealed class TokenizerPipeline
    {
        public TokenizerPipeline(TokenModel model, TextNormalizer normalizer = null, PreTokenizer preTokenizer = null, PostProcessor postProcessor = null,
                                 TokenDecoder decoder = null, IReadOnlyList<AddedToken> addedTokens = null)
        {
            Model = model ?? throw new ArgumentNullException(nameof(model));
            Normalizer = normalizer;
            PreTokenizer = preTokenizer;
            PostProcessor = postProcessor;
            Decoder = decoder;
            Added = new AddedVocabulary(addedTokens ?? Array.Empty<AddedToken>(), normalizer);
        }

        public TokenModel Model { get; }

        public TextNormalizer Normalizer { get; }

        public PreTokenizer PreTokenizer { get; }

        public PostProcessor PostProcessor { get; }

        public TokenDecoder Decoder { get; }

        public AddedVocabulary Added { get; }

        /// <summary>
        /// The words the model receives, with the ids of the added tokens between them
        /// </summary>
        public IEnumerable<(string Word, int? Id)> Words(string text)
        {
            foreach (var (section, sectionStart, sectionId) in Added.SplitRaw(text))
            {
                if (sectionId.HasValue)
                {
                    yield return (null, sectionId);
                    continue;
                }

                if (section.Length == 0) continue;

                bool atStart = sectionStart == 0;
                string normalized = Normalizer == null ? section : Normalizer.Normalize(section, ref atStart);
                foreach (var (part, partStart, partId) in Added.SplitNormalized(normalized))
                {
                    if (partId.HasValue)
                    {
                        yield return (null, partId);
                        continue;
                    }

                    if (part.Length == 0) continue;

                    bool partAtStart = atStart && partStart == 0;
                    if (PreTokenizer == null)
                    {
                        yield return (part, null);
                        continue;
                    }

                    foreach (PreToken word in PreTokenizer.PreTokenize(part, partAtStart)) yield return (word.Text, null);
                }
            }
        }

        public void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("version", "1.0");
            writer.WriteNull("truncation");
            writer.WriteNull("padding");
            Added.Write(writer);
            writer.WritePropertyName("normalizer");
            if (Normalizer != null) Normalizer.Write(writer);
            else writer.WriteNullValue();
            writer.WritePropertyName("pre_tokenizer");
            if (PreTokenizer != null) PreTokenizer.Write(writer);
            else writer.WriteNullValue();
            writer.WritePropertyName("model");
            Model.Write(writer);
            writer.WritePropertyName("post_processor");
            if (PostProcessor != null) PostProcessor.Write(writer);
            else writer.WriteNullValue();
            writer.WritePropertyName("decoder");
            if (Decoder != null) Decoder.Write(writer);
            else writer.WriteNullValue();
            writer.WriteEndObject();
        }

        /// <summary>
        /// The pipeline in the tokenizer.json format
        /// </summary>
        public byte[] ToJson()
        {
            using var stream = new MemoryStream();
            using (var writer = new Utf8JsonWriter(stream))
            {
                Write(writer);
            }

            return stream.ToArray();
        }
    }

    /// <summary>
    /// Tokenizer over a vocabulary of strings: WordPiece, unigram and BPE models trained by the library or loaded from
    /// the files of other libraries
    /// </summary>
    internal sealed class SubwordTokenizer : IVocabularyTokenizer
    {
        private TokenizerPipeline pipeline;
        private Dictionary<string, int> specialTokens;
        private HashSet<int> specialIds;
        private Dictionary<int, string> addedById;
        private Dictionary<string, int> addedByContent;
        private SubwordSamplingSettings sampling;
        private ReplayableRandom random;

        public SubwordTokenizer(TokenizerPipeline pipeline, TokenizerTrainer trainer = null, SubwordSamplingSettings sampling = null, ReplayableRandom random = null)
        {
            Trainer = trainer;
            SetPipeline(pipeline ?? throw new ArgumentNullException(nameof(pipeline)));
            SetSampling(sampling, random);
        }

        public TokenizerPipeline Pipeline => pipeline;

        /// <summary>
        /// Learns the vocabulary of <see cref="Train"/>; null for tokenizers loaded from files
        /// </summary>
        public TokenizerTrainer Trainer { get; }

        public SubwordSamplingSettings Sampling => sampling;

        public ReplayableRandom Random => random;

        public int VocabularySize { get; private set; }

        public IReadOnlyDictionary<string, int> SpecialTokens => specialTokens;

        public string UnknownToken => pipeline.Model.UnknownToken;

        private void SetPipeline(TokenizerPipeline value)
        {
            pipeline = value;
            addedById = new Dictionary<int, string>();
            addedByContent = new Dictionary<string, int>(StringComparer.Ordinal);
            specialTokens = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (AddedToken token in value.Added.Tokens)
            {
                // like the reference, a normalized added token reads back as its normalized form
                addedById[token.Id] = token.Normalized && value.Normalizer != null ? value.Normalizer.Normalize(token.Content) : token.Content;
                addedByContent[token.Content] = token.Id;
                if (token.Special) specialTokens[token.Content] = token.Id;
            }

            foreach (int id in value.Model.SpecialIds) specialTokens.TryAdd(value.Model.Vocabulary.Token(id), id);
            specialIds = new HashSet<int>(specialTokens.Values);
            VocabularySize = Math.Max(value.Model.Vocabulary.Count, addedById.Count == 0 ? 0 : addedById.Keys.Max() + 1);
        }

        /// <summary>
        /// Turns subword regularization on (settings not null) or off; only unigram models can sample
        /// </summary>
        public void SetSampling(SubwordSamplingSettings settings, ReplayableRandom resumed = null)
        {
            if (settings != null)
            {
                if (pipeline.Model is not UnigramModel) throw new ArgumentException("Only unigram tokenizers can sample segmentations", nameof(settings));
                if (!(settings.Alpha > 0) || double.IsInfinity(settings.Alpha)) throw new ArgumentException("Must be positive", nameof(settings.Alpha));
            }

            sampling = settings;
            random = settings == null ? null : resumed ?? ReplayableRandom.Create(settings.Seed);
        }

        public void Train(IEnumerable<string> corpus)
        {
            if (corpus == null) throw new ArgumentNullException(nameof(corpus));
            if (Trainer == null) throw new InvalidOperationException("A tokenizer loaded from a pretrained vocabulary cannot be trained again");

            SetPipeline(Trainer.Train(corpus.Where(x => x != null).Select(TextRules.Sanitize)));
        }

        public int[] Encode(string text) => Encode(text, false);

        public int[] Encode(string text, bool addSpecialTokens)
        {
            if (text == null) throw new ArgumentNullException(nameof(text));

            SubwordSampler sampler = sampling == null ? null : new SubwordSampler(random, sampling.Alpha, sampling.NBestSize);
            var ids = new List<int>();
            foreach (var (word, id) in pipeline.Words(TextRules.Sanitize(text)))
            {
                if (id.HasValue) ids.Add(id.Value);
                else pipeline.Model.Tokenize(word, ids, sampler);
            }

            if (addSpecialTokens && pipeline.PostProcessor != null) ids = pipeline.PostProcessor.Process(ids);
            return ids.ToArray();
        }

        public IReadOnlyList<string> Tokenize(string text) => Encode(text).Select(IdToToken).ToList();

        public string Decode(IEnumerable<int> tokens) => Decode(tokens, false);

        public string Decode(IEnumerable<int> tokens, bool skipSpecialTokens)
        {
            if (tokens == null) throw new ArgumentNullException(nameof(tokens));

            var strings = new List<string>();
            foreach (int id in tokens)
            {
                string token = IdToToken(id) ?? throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} is not in the vocabulary of size {VocabularySize}");
                if (skipSpecialTokens && specialIds.Contains(id)) continue;
                strings.Add(token);
            }

            return pipeline.Decoder == null ? string.Join(" ", strings) : string.Concat(pipeline.Decoder.DecodeChain(strings));
        }

        public int? TokenToId(string token)
        {
            if (token == null) throw new ArgumentNullException(nameof(token));

            if (addedByContent.TryGetValue(token, out int added)) return added;
            return pipeline.Model.Vocabulary.TryGetId(token, out int id) ? id : null;
        }

        public string IdToToken(int id) => addedById.TryGetValue(id, out string added) ? added : pipeline.Model.Vocabulary.Token(id);

        internal SubwordTokenizerDocument ToDocument()
        {
            using JsonDocument json = JsonDocument.Parse(pipeline.ToJson());
            return new SubwordTokenizerDocument
            {
                Pipeline = json.RootElement.Clone(),
                WordPiece = (Trainer as WordPieceTrainer)?.Settings,
                Unigram = (Trainer as UnigramTrainer)?.Settings,
                SentencePieceBpe = (Trainer as SentencePieceBpeTrainer)?.Settings,
                Sampling = sampling,
                Random = random == null ? null : new RandomDocument { Seed = random.Seed, Draws = random.Draws }
            };
        }

        internal static SubwordTokenizer FromDocument(SubwordTokenizerDocument document)
        {
            TokenizerTrainer trainer = null;
            if (document.WordPiece != null) trainer = new WordPieceTrainer(document.WordPiece);
            else if (document.Unigram != null) trainer = new UnigramTrainer(document.Unigram);
            else if (document.SentencePieceBpe != null) trainer = new SentencePieceBpeTrainer(document.SentencePieceBpe);

            if (document.Pipeline.ValueKind != JsonValueKind.Object) throw new InvalidDataException("The file has no tokenizer steps");

            TokenizerPipeline pipeline;
            try
            {
                pipeline = TokenizerJsonReader.Read(document.Pipeline, true);
            }
            catch (InvalidOperationException exception)
            {
                throw new InvalidDataException($"The tokenizer steps are not valid: {exception.Message}", exception);
            }

            ReplayableRandom resumed = document.Random == null ? null : ReplayableRandom.Resume(document.Random.Seed, document.Random.Draws);
            return new SubwordTokenizer(pipeline, trainer, document.Sampling, resumed);
        }
    }
}
