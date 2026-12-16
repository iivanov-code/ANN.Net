using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// The normalization rules of SentencePiece compiled into a double-array trie (darts-clone) over UTF-8 bytes, followed
    /// by the null-terminated replacement strings the trie points to
    /// </summary>
    internal sealed class PrecompiledCharsMap
    {
        private readonly uint[] units;
        private readonly byte[] normalized;

        public PrecompiledCharsMap(byte[] data)
        {
            Data = data ?? throw new ArgumentNullException(nameof(data));
            if (data.Length < 4) throw new InvalidDataException("The precompiled character map is too short");

            uint trieSize = BinaryPrimitives.ReadUInt32LittleEndian(data);
            if (trieSize % 4 != 0 || trieSize > data.Length - 4 || trieSize == 0) throw new InvalidDataException("The precompiled character map has an invalid trie size");

            units = new uint[trieSize / 4];
            for (int i = 0; i < units.Length; i++) units[i] = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(4 + i * 4));
            normalized = data.AsSpan(4 + (int)trieSize).ToArray();
        }

        public byte[] Data { get; }

        /// <summary>
        /// The keys that are prefixes of <paramref name="key"/>, shortest first, as their length and the replacement
        /// </summary>
        public List<(int Length, int Value)> CommonPrefixSearch(ReadOnlySpan<byte> key)
        {
            var results = new List<(int Length, int Value)>();
            long position = 0;
            uint unit = Unit(position);
            position ^= Offset(unit);
            for (int i = 0; i < key.Length; i++)
            {
                byte c = key[i];
                if (c == 0) break;

                position ^= c;
                // outside the array nothing matches
                if (position >= units.Length) return results;

                unit = units[position];
                if ((unit & ((1u << 31) | 0xFF)) != c) return results;

                position ^= Offset(unit);
                if (((unit >> 8) & 1) == 1) results.Add((i + 1, (int)(Unit(position) & ((1u << 31) - 1))));
            }

            return results;
        }

        /// <summary>
        /// The replacement that starts at <paramref name="value"/>, up to its terminating zero
        /// </summary>
        public ReadOnlySpan<byte> Replacement(int value)
        {
            if (value < 0 || value > normalized.Length) throw new InvalidDataException("The precompiled character map points outside its strings");

            ReadOnlySpan<byte> rest = normalized.AsSpan(value);
            int end = rest.IndexOf((byte)0);
            return end < 0 ? rest : rest.Slice(0, end);
        }

        private uint Unit(long position)
        {
            if (position < 0 || position >= units.Length) throw new InvalidDataException("The precompiled character map has an invalid trie");
            return units[position];
        }

        private static long Offset(uint unit) => (long)(unit >> 10) << (int)((unit & (1u << 9)) >> 6);
    }
}
