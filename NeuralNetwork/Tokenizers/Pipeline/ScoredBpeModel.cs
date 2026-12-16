using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Byte pair encoding of SentencePiece model files: the text starts as characters (user-defined symbols whole), then
    /// the adjacent pair whose concatenation is the piece of highest score is merged (the leftmost of equal scores)
    /// until no concatenation is a piece. Merges into unused pieces are undone at the end, and characters without a
    /// piece become their bytes with byte fallback, otherwise the unknown token
    /// </summary>
    internal sealed class ScoredBpeModel : TokenModel
    {
        public const string Type = "SentencePieceBpe";

        private readonly TokenVocabulary vocabulary;
        private readonly double[] scores;
        private readonly PieceType[] types;
        private readonly Dictionary<string, int> mergeable = new Dictionary<string, int>(StringComparer.Ordinal);
        private readonly string[] userDefined;

        public ScoredBpeModel(IReadOnlyList<(string Piece, double Score)> pieces, IReadOnlyList<PieceType> types, int unknownId, bool byteFallback)
        {
            if (pieces == null) throw new ArgumentNullException(nameof(pieces));
            if (types == null || types.Count != pieces.Count) throw new InvalidDataException("Every piece needs a type");
            if (unknownId < 0 || unknownId >= pieces.Count) throw new InvalidDataException($"The unknown id {unknownId} is not a piece");

            vocabulary = new TokenVocabulary(pieces.Select(x => x.Piece).ToList());
            scores = pieces.Select(x => x.Score).ToArray();
            this.types = types.ToArray();
            UnknownId = unknownId;
            ByteFallback = byteFallback;
            for (int id = 0; id < pieces.Count; id++)
            {
                if (this.types[id] is PieceType.Normal or PieceType.UserDefined or PieceType.Unused) mergeable[pieces[id].Piece] = id;
            }

            userDefined = Enumerable.Range(0, pieces.Count).Where(x => this.types[x] == PieceType.UserDefined).Select(x => pieces[x].Piece)
                                    .Where(x => x.Length > 0).ToArray();
        }

        public override TokenVocabulary Vocabulary => vocabulary;

        public IReadOnlyList<double> Scores => scores;

        public IReadOnlyList<PieceType> Types => types;

        public int UnknownId { get; }

        public bool ByteFallback { get; }

        public override string UnknownToken => vocabulary.Token(UnknownId);

        public override IEnumerable<int> SpecialIds => Enumerable.Range(0, types.Length).Where(x => types[x] is PieceType.Control or PieceType.Unknown);

        public override void Tokenize(string word, List<int> ids, SubwordSampler sampler)
        {
            if (word.Length == 0) return;

            var symbols = new List<string>();
            for (int i = 0; i < word.Length;)
            {
                int length = TextRules.CodePointLength(word, i);
                foreach (string symbol in userDefined)
                {
                    if (symbol.Length > length && string.CompareOrdinal(word, i, symbol, 0, symbol.Length) == 0) length = symbol.Length;
                }

                symbols.Add(word.Substring(i, length));
                i += length;
            }

            int count = symbols.Count;
            var previous = new int[count];
            var next = new int[count];
            for (int i = 0; i < count; i++)
            {
                previous[i] = i - 1;
                next[i] = i + 1 < count ? i + 1 : -1;
            }

            var reverseMerges = new Dictionary<string, (string Left, string Right)>(StringComparer.Ordinal);
            var agenda = new PriorityQueue<(int Left, int Right, int Size), (double NegativeScore, int Left)>();
            for (int i = 1; i < count; i++) Consider(i - 1, i);

            while (agenda.TryDequeue(out var top, out _))
            {
                string left = symbols[top.Left], right = symbols[top.Right];
                if (left.Length == 0 || right.Length == 0 || left.Length + right.Length != top.Size) continue;

                symbols[top.Left] = left + right;
                symbols[top.Right] = string.Empty;
                next[top.Left] = next[top.Right];
                if (next[top.Right] >= 0) previous[next[top.Right]] = top.Left;

                if (previous[top.Left] >= 0) Consider(previous[top.Left], top.Left);
                if (next[top.Left] >= 0) Consider(top.Left, next[top.Left]);
            }

            int start = ids.Count;
            for (int i = 0; i >= 0 && i < count; i = next[i]) Resegment(symbols[i], ids, reverseMerges, start);

            void Consider(int left, int right)
            {
                string piece = symbols[left] + symbols[right];
                if (!mergeable.TryGetValue(piece, out int id)) return;

                agenda.Enqueue((left, right, piece.Length), (-scores[id], left));
                if (types[id] == PieceType.Unused) reverseMerges[piece] = (symbols[left], symbols[right]);
            }
        }

        private void Resegment(string piece, List<int> ids, Dictionary<string, (string Left, string Right)> reverseMerges, int start)
        {
            if (!vocabulary.TryGetId(piece, out int id))
            {
                AddUnknown(piece, ids, start);
                return;
            }

            if (types[id] == PieceType.Unused && reverseMerges.TryGetValue(piece, out var parts))
            {
                Resegment(parts.Left, ids, reverseMerges, start);
                Resegment(parts.Right, ids, reverseMerges, start);
                return;
            }

            if (types[id] == PieceType.Unknown) AddUnknown(piece, ids, start);
            else ids.Add(id);
        }

        private void AddUnknown(string text, List<int> ids, int start)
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

            // like the reference, a run of unknown pieces becomes a single unknown token
            if (ids.Count > start && ids[^1] == UnknownId) return;
            ids.Add(UnknownId);
        }

        public override void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            writer.WriteString("type", Type);
            writer.WriteNumber("unk_id", UnknownId);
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
            writer.WriteStartArray("sentencepiece_types");
            foreach (PieceType type in types) writer.WriteNumberValue((int)type);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }
}
