using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// The kinds of pieces of a SentencePiece model
    /// </summary>
    internal enum PieceType
    {
        Normal = 1,
        Unknown = 2,
        Control = 3,
        UserDefined = 4,
        Unused = 5,
        Byte = 6
    }

    /// <summary>
    /// Unigram language model: every piece has a log probability (its score) and a text is split into the pieces whose
    /// scores sum highest (Viterbi), or into a random segmentation drawn by its probability (subword regularization).
    /// Runs of characters no piece covers become one unknown token, or their UTF-8 bytes with byte fallback.
    /// With <see cref="Types"/> the model follows SentencePiece: control, unknown and byte pieces are never matched in
    /// the text, unused pieces are skipped and user-defined pieces always win
    /// </summary>
    internal sealed class UnigramModel : TokenModel
    {
        public const string Type = "Unigram";
        public const double UnknownPenalty = 10.0;

        // SentencePiece starts the highest score at FLT_MIN, the smallest positive float
        private const double SmallestPositiveFloat = 1.17549435E-38;

        private readonly TokenVocabulary vocabulary;
        private readonly double[] scores;
        private readonly PrefixTrie trie = new PrefixTrie();
        private readonly int maximumPieceLength;

        public UnigramModel(IReadOnlyList<(string Piece, double Score)> pieces, int? unknownId, bool byteFallback, IReadOnlyList<PieceType> types = null)
        {
            if (pieces == null) throw new ArgumentNullException(nameof(pieces));
            if (types != null && types.Count != pieces.Count) throw new InvalidDataException("Every piece needs a type");
            if (unknownId is < 0 || unknownId >= pieces.Count) throw new InvalidDataException($"The unknown id {unknownId} is not a piece");

            vocabulary = new TokenVocabulary(pieces.Select(x => x.Piece).ToList());
            scores = pieces.Select(x => x.Score).ToArray();
            Types = types?.ToArray();
            UnknownId = unknownId ?? -1;
            ByteFallback = byteFallback;

            MinimumScore = double.PositiveInfinity;
            MaximumScore = Types == null ? double.NegativeInfinity : SmallestPositiveFloat;
            for (int id = 0; id < pieces.Count; id++)
            {
                PieceType type = Types?[id] ?? PieceType.Normal;
                if (type is PieceType.Normal or PieceType.UserDefined || Types == null)
                {
                    trie.Add(pieces[id].Piece, id);
                    maximumPieceLength = Math.Max(maximumPieceLength, pieces[id].Piece.Length);
                }

                if (type == PieceType.Normal)
                {
                    MinimumScore = Math.Min(MinimumScore, scores[id]);
                    MaximumScore = Math.Max(MaximumScore, scores[id]);
                }
            }

            if (double.IsPositiveInfinity(MinimumScore)) MinimumScore = 0;
        }

        public override TokenVocabulary Vocabulary => vocabulary;

        public IReadOnlyList<double> Scores => scores;

        public IReadOnlyList<PieceType> Types { get; }

        public bool SentencePiece => Types != null;

        public int UnknownId { get; }

        public bool ByteFallback { get; }

        public double MinimumScore { get; }

        public double MaximumScore { get; }

        public double UnknownScore => MinimumScore - UnknownPenalty;

        public override string UnknownToken => UnknownId >= 0 ? vocabulary.Token(UnknownId) : null;

        public override IEnumerable<int> SpecialIds =>
            Types == null ? Enumerable.Empty<int>() : Enumerable.Range(0, Types.Count).Where(x => Types[x] is PieceType.Control or PieceType.Unknown);

        public override void Tokenize(string word, List<int> ids, SubwordSampler sampler)
        {
            if (word.Length == 0) return;

            List<(int Start, int End, int Id)> segments = sampler == null ? Viterbi(word) : Sample(word, sampler);
            AddIds(word, segments, ids);
        }

        /// <summary>
        /// The ids of the segments, with each run of unknown segments fused into one unknown token or its bytes
        /// </summary>
        internal void AddIds(string word, List<(int Start, int End, int Id)> segments, List<int> ids)
        {
            int runStart = -1, runEnd = -1;
            foreach (var (start, end, id) in segments)
            {
                if (id == UnknownId && UnknownId >= 0)
                {
                    if (runStart < 0) runStart = start;
                    runEnd = end;
                    continue;
                }

                if (runStart >= 0) AddUnknown(word.Substring(runStart, runEnd - runStart), ids);
                runStart = -1;
                ids.Add(id);
            }

            if (runStart >= 0) AddUnknown(word.Substring(runStart, runEnd - runStart), ids);
        }

        private void AddUnknown(string text, List<int> ids)
        {
            if (ByteFallback)
            {
                byte[] bytes = Encoding.UTF8.GetBytes(text);
                var byteIds = new int[bytes.Length];
                bool all = true;
                for (int i = 0; i < bytes.Length && all; i++) all = vocabulary.TryGetId(ByteFallbackDecoder.ByteToken(bytes[i]), out byteIds[i]);
                if (all)
                {
                    ids.AddRange(byteIds);
                    return;
                }
            }

            ids.Add(UnknownId);
        }

        /// <summary>
        /// Score of the piece <paramref name="id"/> in a lattice
        /// </summary>
        internal double NodeScore(int id, int length) =>
            Types != null && Types[id] == PieceType.UserDefined ? length * MaximumScore - 0.1 : scores[id];

        /// <summary>
        /// The pieces that start at <paramref name="position"/>, as their length and id, unused pieces left out
        /// </summary>
        internal void Candidates(string text, int position, List<(int Length, int Value)> results)
        {
            trie.CommonPrefixes(text, position, results, maximumPieceLength);
            if (Types != null) results.RemoveAll(x => Types[x.Value] == PieceType.Unused);
        }

        /// <summary>
        /// The most likely segmentation, by dynamic programming over the end positions. As in the reference
        /// implementations, a piece replaces the best way found to reach its end only when it scores strictly higher, so
        /// of equally likely pieces that end at the same place the one starting earliest (the longest) wins
        /// </summary>
        public List<(int Start, int End, int Id)> Viterbi(string text)
        {
            int length = text.Length;
            var best = new double[length + 1];
            var starts = new int[length + 1];
            var ids = new int[length + 1];
            Array.Fill(starts, -1);
            starts[0] = 0;
            var candidates = new List<(int Length, int Value)>();

            for (int position = 0; position < length;)
            {
                int characterLength = TextRules.CodePointLength(text, position);
                if (starts[position] < 0)
                    throw new InvalidOperationException($"The text '{text}' cannot be split into pieces: the vocabulary has no unknown token");

                double score = best[position];
                bool single = false;
                Candidates(text, position, candidates);
                foreach (var (pieceLength, id) in candidates)
                {
                    Relax(position, position + pieceLength, id, score + NodeScore(id, pieceLength));
                    single |= pieceLength == characterLength;
                }

                if (!single && UnknownId >= 0) Relax(position, position + characterLength, UnknownId, score + UnknownScore);
                position += characterLength;
            }

            if (starts[length] < 0)
                throw new InvalidOperationException($"The text '{text}' cannot be split into pieces: the vocabulary has no unknown token");

            var segments = new List<(int Start, int End, int Id)>();
            for (int end = length; end > 0; end = starts[end]) segments.Add((starts[end], end, ids[end]));
            segments.Reverse();
            return segments;

            void Relax(int start, int end, int id, double candidate)
            {
                if (end == 0) return;
                if (starts[end] < 0 || candidate > best[end])
                {
                    best[end] = candidate;
                    starts[end] = start;
                    ids[end] = id;
                }
            }
        }

        private List<(int Start, int End, int Id)> Sample(string text, SubwordSampler sampler)
        {
            var lattice = new UnigramLattice(text);
            lattice.Populate(this);
            List<UnigramLattice.Node> path;
            if (sampler.NBestSize is 0 or < 0)
            {
                path = lattice.Sample(sampler.Alpha, sampler.Random);
            }
            else
            {
                List<(List<UnigramLattice.Node> Path, double Score)> nbest = lattice.NBest(sampler.NBestSize);
                var weights = nbest.Select(x => sampler.Alpha * x.Score).ToArray();
                double maximum = weights.Max();
                double total = weights.Sum(x => Math.Exp(x - maximum));
                double draw = sampler.Random.NextDouble() * total;
                int chosen = nbest.Count - 1;
                for (int i = 0; i < nbest.Count; i++)
                {
                    draw -= Math.Exp(weights[i] - maximum);
                    if (draw < 0)
                    {
                        chosen = i;
                        break;
                    }
                }

                path = nbest[chosen].Path;
            }

            return path.Select(x => (x.Position, x.Position + x.Length, x.Id)).ToList();
        }

        public override void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("type", Type);
            if (UnknownId >= 0) writer.WriteNumber("unk_id", UnknownId);
            else writer.WriteNull("unk_id");
            writer.WriteStartArray("vocab");
            for (int id = 0; id < scores.Length; id++)
            {
                writer.WriteStartArray();
                writer.WriteStringValue(vocabulary.Token(id));
                writer.WriteNumberValue(scores[id]);
                writer.WriteEndArray();
            }

            writer.WriteEndArray();
            writer.WriteBoolean("byte_fallback", ByteFallback);
            if (Types != null)
            {
                // not part of the tokenizers format: the SentencePiece rules
                writer.WriteStartArray("sentencepiece_types");
                foreach (PieceType type in Types) writer.WriteNumberValue((int)type);
                writer.WriteEndArray();
            }

            writer.WriteEndObject();
        }
    }
}
