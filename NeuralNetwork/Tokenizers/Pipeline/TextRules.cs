using System;
using System.Globalization;
using System.Text;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Character classes and transformations as the tokenizers of other libraries define them, on Unicode code points
    /// </summary>
    internal static class TextRules
    {
        public const char MetaSpace = '\u2581';

        /// <summary>
        /// The code point at <paramref name="index"/> and its length in UTF-16 units (2 for a surrogate pair)
        /// </summary>
        public static int CodePointAt(string text, int index, out int length)
        {
            char c = text[index];
            if (char.IsHighSurrogate(c) && index + 1 < text.Length && char.IsLowSurrogate(text[index + 1]))
            {
                length = 2;
                return char.ConvertToUtf32(c, text[index + 1]);
            }

            length = 1;
            return c;
        }

        /// <summary>
        /// Length in UTF-16 units of the code point that starts at <paramref name="index"/>
        /// </summary>
        public static int CodePointLength(string text, int index) =>
            char.IsHighSurrogate(text[index]) && index + 1 < text.Length && char.IsLowSurrogate(text[index + 1]) ? 2 : 1;

        public static int CountCodePoints(string text)
        {
            int count = 0;
            for (int i = 0; i < text.Length; i += CodePointLength(text, i)) count++;
            return count;
        }

        /// <summary>
        /// Text with every unpaired surrogate replaced by U+FFFD, as UTF-8 cannot hold them
        /// </summary>
        public static string Sanitize(string text)
        {
            char[] chars = null;
            for (int i = 0; i < text.Length; i++)
            {
                if (!char.IsSurrogate(text[i])) continue;

                if (CodePointLength(text, i) == 2)
                {
                    i++;
                    continue;
                }

                chars ??= text.ToCharArray();
                chars[i] = '\uFFFD';
            }

            return chars == null ? text : new string(chars);
        }

        public static UnicodeCategory Category(int codePoint) => CharUnicodeInfo.GetUnicodeCategory(codePoint);

        /// <summary>
        /// The White_Space property
        /// </summary>
        public static bool IsWhitespace(int codePoint) => codePoint <= char.MaxValue && char.IsWhiteSpace((char)codePoint);

        /// <summary>
        /// Control, format, private use, surrogate and unassigned code points other than tab, line feed and carriage
        /// return
        /// </summary>
        public static bool IsControl(int codePoint)
        {
            if (codePoint is '\t' or '\n' or '\r') return false;

            return Category(codePoint) is UnicodeCategory.Control or UnicodeCategory.Format or UnicodeCategory.Surrogate
                or UnicodeCategory.PrivateUse or UnicodeCategory.OtherNotAssigned;
        }

        /// <summary>
        /// ASCII punctuation (which includes symbols such as $ and +) or a Unicode punctuation character
        /// </summary>
        public static bool IsBertPunctuation(int codePoint)
        {
            if (codePoint is >= 33 and <= 47 or >= 58 and <= 64 or >= 91 and <= 96 or >= 123 and <= 126) return true;

            return IsPunctuation(codePoint);
        }

        public static bool IsPunctuation(int codePoint) =>
            Category(codePoint) is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation
                or UnicodeCategory.OpenPunctuation or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation
                or UnicodeCategory.FinalQuotePunctuation or UnicodeCategory.OtherPunctuation;

        /// <summary>
        /// Decimal digits, letter numbers and other numbers
        /// </summary>
        public static bool IsNumeric(int codePoint) =>
            Category(codePoint) is UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber;

        public static bool IsAlphanumeric(int codePoint) =>
            IsNumeric(codePoint) || Category(codePoint) is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter
                or UnicodeCategory.TitlecaseLetter or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter;

        public static bool IsMark(int codePoint) =>
            Category(codePoint) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark;

        /// <summary>
        /// The CJK ideograph blocks that BERT treats as words of their own
        /// </summary>
        public static bool IsChinese(int codePoint) =>
            codePoint is >= 0x4E00 and <= 0x9FFF or >= 0x3400 and <= 0x4DBF or >= 0x20000 and <= 0x2A6DF
                or >= 0x2A700 and <= 0x2B73F or >= 0x2B740 and <= 0x2B81F or >= 0x2B920 and <= 0x2CEAF
                or >= 0xF900 and <= 0xFAFF or >= 0x2F800 and <= 0x2FA1F;

        /// <summary>
        /// Full lower-case mapping of every code point, without context: invariant lower-casing plus the one
        /// unconditional multi-character mapping, U+0130 → i + U+0307
        /// </summary>
        public static string Lowercase(string text)
        {
            if (text.Contains('\u0130', StringComparison.Ordinal)) text = text.Replace("\u0130", "i\u0307", StringComparison.Ordinal);
            return text.ToLowerInvariant();
        }

        /// <summary>
        /// Decomposes the text and drops the marks that <paramref name="drop"/> selects
        /// </summary>
        public static string StripMarks(string text, Func<int, bool> drop)
        {
            string decomposed = text.Normalize(NormalizationForm.FormD);
            var builder = new StringBuilder(decomposed.Length);
            for (int i = 0; i < decomposed.Length;)
            {
                int codePoint = CodePointAt(decomposed, i, out int length);
                if (!drop(codePoint)) builder.Append(decomposed, i, length);
                i += length;
            }

            return builder.ToString();
        }

        /// <summary>
        /// Unicode normalization of a string that may contain unpaired surrogates
        /// </summary>
        public static string Normalize(string text, NormalizationForm form) => Sanitize(text).Normalize(form);
    }
}
