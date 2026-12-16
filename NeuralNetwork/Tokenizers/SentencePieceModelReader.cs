using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Onnx;
using ANN.Net.Tokenizers.Pipeline;

namespace ANN.Net.Tokenizers
{
    /// <summary>
    /// Reads SentencePiece model files (the ModelProto protocol buffer): the pieces with their scores and types, the
    /// model type and byte fallback of the trainer spec, and the normalizer spec with its precompiled rules
    /// </summary>
    internal static class SentencePieceModelReader
    {
        private const int UnigramType = 1, BpeType = 2, WordType = 3, CharType = 4;

        public static TokenizerPipeline Read(ReadOnlySpan<byte> data)
        {
            var pieces = new List<(string Piece, double Score)>();
            var types = new List<PieceType>();
            var trainer = new TrainerSpec();
            var normalizer = new NormalizerSpec();
            NormalizerSpec denormalizer = null;

            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        ReadPiece(reader.Bytes(), pieces, types);
                        break;
                    case 2:
                        trainer = ReadTrainerSpec(reader.Bytes());
                        break;
                    case 3:
                        normalizer = ReadNormalizerSpec(reader.Bytes());
                        break;
                    case 5:
                        denormalizer = ReadNormalizerSpec(reader.Bytes());
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            if (pieces.Count == 0) throw new InvalidDataException("The SentencePiece model has no pieces");
            if (trainer.ModelType is WordType or CharType)
                throw new NotSupportedException($"SentencePiece {(trainer.ModelType == WordType ? "word" : "character")} models are not supported, only unigram and BPE models");
            if (trainer.ModelType is not (UnigramType or BpeType)) throw new NotSupportedException($"The SentencePiece model type {trainer.ModelType} is not supported");
            if (trainer.TreatWhitespaceAsSuffix) throw new NotSupportedException("SentencePiece models that treat white space as a suffix are not supported");
            if (denormalizer?.CharsMap is { Length: > 0 }) throw new NotSupportedException("SentencePiece models with denormalization rules are not supported");

            int unknown = types.IndexOf(PieceType.Unknown);
            if (unknown < 0) throw new InvalidDataException("The SentencePiece model has no unknown piece");

            TokenModel model = trainer.ModelType == UnigramType
                ? new UnigramModel(pieces, unknown, trainer.ByteFallback, types)
                : new ScoredBpeModel(pieces, types, unknown, trainer.ByteFallback);
            List<string> userDefined = Enumerable.Range(0, pieces.Count).Where(x => types[x] == PieceType.UserDefined).Select(x => pieces[x].Piece).ToList();
            var textNormalizer = new SentencePieceNormalizer(normalizer.CharsMap, normalizer.AddDummyPrefix, normalizer.RemoveExtraWhitespaces,
                                                             normalizer.EscapeWhitespaces, userDefined);
            var decoder = new SentencePieceDecoder(model.Vocabulary, types, trainer.UnknownSurface, normalizer.AddDummyPrefix, normalizer.RemoveExtraWhitespaces);
            return new TokenizerPipeline(model, textNormalizer, null, null, decoder);
        }

        private static void ReadPiece(ReadOnlySpan<byte> data, List<(string Piece, double Score)> pieces, List<PieceType> types)
        {
            string piece = string.Empty;
            float score = 0;
            var type = PieceType.Normal;
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        piece = reader.String();
                        break;
                    case 2:
                        score = reader.Float();
                        break;
                    case 3:
                        type = (PieceType)reader.Int64();
                        if (!Enum.IsDefined(type)) throw new InvalidDataException($"The piece '{piece}' has the unknown type {(int)type}");
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            pieces.Add((piece, score));
            types.Add(type);
        }

        private static TrainerSpec ReadTrainerSpec(ReadOnlySpan<byte> data)
        {
            var spec = new TrainerSpec();
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 3:
                        spec.ModelType = (int)reader.Int64();
                        break;
                    case 24:
                        spec.TreatWhitespaceAsSuffix = reader.Int64() != 0;
                        break;
                    case 35:
                        spec.ByteFallback = reader.Int64() != 0;
                        break;
                    case 44:
                        spec.UnknownSurface = reader.String();
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            return spec;
        }

        private static NormalizerSpec ReadNormalizerSpec(ReadOnlySpan<byte> data)
        {
            var spec = new NormalizerSpec();
            var reader = new ProtoReader(data);
            while (reader.Next())
            {
                switch (reader.Field)
                {
                    case 1:
                        spec.Name = reader.String();
                        break;
                    case 2:
                        spec.CharsMap = reader.Bytes().ToArray();
                        break;
                    case 3:
                        spec.AddDummyPrefix = reader.Int64() != 0;
                        break;
                    case 4:
                        spec.RemoveExtraWhitespaces = reader.Int64() != 0;
                        break;
                    case 5:
                        spec.EscapeWhitespaces = reader.Int64() != 0;
                        break;
                    default:
                        reader.Skip();
                        break;
                }
            }

            return spec;
        }

        private sealed class TrainerSpec
        {
            public int ModelType { get; set; } = UnigramType;

            public bool TreatWhitespaceAsSuffix { get; set; }

            public bool ByteFallback { get; set; }

            public string UnknownSurface { get; set; }
        }

        private sealed class NormalizerSpec
        {
            public string Name { get; set; }

            public byte[] CharsMap { get; set; }

            public bool AddDummyPrefix { get; set; } = true;

            public bool RemoveExtraWhitespaces { get; set; } = true;

            public bool EscapeWhitespaces { get; set; } = true;
        }
    }
}
