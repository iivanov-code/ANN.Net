using System.Collections.Generic;
using System.Text;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// The printable character of every byte used by byte-level BPE vocabularies: printable Latin-1 bytes stand for
    /// themselves, the others (control characters, the space, ...) for U+0100 onwards in byte order, so the space is "Ġ"
    /// </summary>
    internal static class ByteLevelAlphabet
    {
        private static readonly char[] ByteToChar = Build();
        private static readonly Dictionary<char, byte> CharToByte = Invert();

        public static char Character(byte value) => ByteToChar[value];

        public static bool TryGetByte(char c, out byte value) => CharToByte.TryGetValue(c, out value);

        /// <summary>
        /// The characters of the UTF-8 bytes of <paramref name="text"/>
        /// </summary>
        public static string Encode(string text)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(text);
            var chars = new char[bytes.Length];
            for (int i = 0; i < bytes.Length; i++) chars[i] = ByteToChar[bytes[i]];
            return new string(chars);
        }

        /// <summary>
        /// The bytes of a token whose every character stands for a byte; false when one does not
        /// </summary>
        public static bool TryDecode(string token, List<byte> bytes)
        {
            int count = bytes.Count;
            foreach (char c in token)
            {
                if (!CharToByte.TryGetValue(c, out byte value))
                {
                    bytes.RemoveRange(count, bytes.Count - count);
                    return false;
                }

                bytes.Add(value);
            }

            return true;
        }

        private static char[] Build()
        {
            var map = new char[256];
            int next = 0;
            for (int b = 0; b < 256; b++)
            {
                bool printable = b is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;
                map[b] = printable ? (char)b : (char)(256 + next++);
            }

            return map;
        }

        private static Dictionary<char, byte> Invert()
        {
            var map = new Dictionary<char, byte>(256);
            for (int b = 0; b < 256; b++) map[ByteToChar[b]] = (byte)b;
            return map;
        }
    }
}
