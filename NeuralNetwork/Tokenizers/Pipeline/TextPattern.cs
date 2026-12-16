using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// What a split does with the parts of the text that match its pattern
    /// </summary>
    internal enum SplitBehavior
    {
        Removed,
        Isolated,
        MergedWithPrevious,
        MergedWithNext,
        Contiguous
    }

    /// <summary>
    /// A word of the pre-tokenizer; <see cref="AtStart"/> when it begins where the text begins
    /// </summary>
    internal readonly record struct PreToken(string Text, bool AtStart);

    /// <summary>
    /// A literal string or a regular expression in the syntax of the tokenizers library (Oniguruma), which is close to
    /// .NET's; possessive quantifiers are rewritten as atomic groups
    /// </summary>
    internal sealed class TextPattern
    {
        private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(10);

        private readonly Regex regex;

        private TextPattern(string literal, string expression)
        {
            Literal = literal;
            Expression = expression;
            if (expression != null)
            {
                try
                {
                    regex = new Regex(ToDotNet(expression), RegexOptions.CultureInvariant, Timeout);
                }
                catch (ArgumentException exception)
                {
                    throw new NotSupportedException($"The regular expression '{expression}' is not supported: {exception.Message}", exception);
                }
            }
        }

        public string Literal { get; }

        public string Expression { get; }

        public static TextPattern FromString(string literal) => new TextPattern(literal ?? throw new ArgumentNullException(nameof(literal)), null);

        public static TextPattern FromRegex(string expression) => new TextPattern(null, expression ?? throw new ArgumentNullException(nameof(expression)));

        /// <summary>
        /// The text cut into the parts that match and the parts between them, in order
        /// </summary>
        public List<(int Start, int End, bool Match)> FindMatches(string text)
        {
            var result = new List<(int Start, int End, bool Match)>();
            if (text.Length == 0 || (Literal != null && Literal.Length == 0))
            {
                result.Add((0, text.Length, false));
                return result;
            }

            int previous = 0;
            if (Literal != null)
            {
                for (int found = text.IndexOf(Literal, StringComparison.Ordinal); found >= 0; found = text.IndexOf(Literal, previous, StringComparison.Ordinal))
                {
                    if (found > previous) result.Add((previous, found, false));
                    result.Add((found, found + Literal.Length, true));
                    previous = found + Literal.Length;
                }
            }
            else
            {
                for (Match match = regex.Match(text); match.Success; match = match.NextMatch())
                {
                    if (match.Index > previous) result.Add((previous, match.Index, false));
                    result.Add((match.Index, match.Index + match.Length, true));
                    previous = match.Index + match.Length;
                }
            }

            if (previous < text.Length) result.Add((previous, text.Length, false));
            return result;
        }

        /// <summary>
        /// Every code point that <paramref name="isMatch"/> selects is a match of its own
        /// </summary>
        public static List<(int Start, int End, bool Match)> FindMatches(string text, Func<int, bool> isMatch)
        {
            var result = new List<(int Start, int End, bool Match)>();
            if (text.Length == 0)
            {
                result.Add((0, 0, false));
                return result;
            }

            int previous = 0;
            for (int i = 0; i < text.Length;)
            {
                int codePoint = TextRules.CodePointAt(text, i, out int length);
                if (isMatch(codePoint))
                {
                    if (i > previous) result.Add((previous, i, false));
                    result.Add((i, i + length, true));
                    previous = i + length;
                }

                i += length;
            }

            if (previous < text.Length) result.Add((previous, text.Length, false));
            return result;
        }

        public string Replace(string text, string content)
        {
            if (Literal != null) return Literal.Length == 0 ? text : text.Replace(Literal, content, StringComparison.Ordinal);

            // the replacement is literal text, not a substitution pattern
            return regex.Replace(text, _ => content);
        }

        /// <summary>
        /// Adds the parts of <paramref name="piece"/> that <paramref name="behavior"/> keeps to <paramref name="output"/>
        /// </summary>
        public static void Split(PreToken piece, List<(int Start, int End, bool Match)> matches, SplitBehavior behavior, bool invert,
                                 List<PreToken> output)
        {
            if (invert)
            {
                for (int i = 0; i < matches.Count; i++) matches[i] = (matches[i].Start, matches[i].End, !matches[i].Match);
            }

            var parts = new List<(int Start, int End)>(matches.Count);
            bool previousMatch = false;
            switch (behavior)
            {
                case SplitBehavior.Removed:
                    foreach (var match in matches)
                    {
                        if (!match.Match) parts.Add((match.Start, match.End));
                    }

                    break;

                case SplitBehavior.Isolated:
                    foreach (var match in matches) parts.Add((match.Start, match.End));
                    break;

                case SplitBehavior.MergedWithPrevious:
                    foreach (var match in matches)
                    {
                        if (match.Match && !previousMatch && parts.Count > 0) parts[^1] = (parts[^1].Start, match.End);
                        else parts.Add((match.Start, match.End));
                        previousMatch = match.Match;
                    }

                    break;

                case SplitBehavior.MergedWithNext:
                    for (int i = matches.Count - 1; i >= 0; i--)
                    {
                        var match = matches[i];
                        if (match.Match && !previousMatch && parts.Count > 0) parts[^1] = (match.Start, parts[^1].End);
                        else parts.Add((match.Start, match.End));
                        previousMatch = match.Match;
                    }

                    parts.Reverse();
                    break;

                case SplitBehavior.Contiguous:
                    foreach (var match in matches)
                    {
                        if (match.Match == previousMatch && parts.Count > 0) parts[^1] = (parts[^1].Start, match.End);
                        else parts.Add((match.Start, match.End));
                        previousMatch = match.Match;
                    }

                    break;

                default:
                    throw new ArgumentOutOfRangeException(nameof(behavior));
            }

            foreach (var (start, end) in parts)
            {
                if (end > start) output.Add(new PreToken(piece.Text.Substring(start, end - start), piece.AtStart && start == 0));
            }
        }

        public static SplitBehavior ParseBehavior(string name) => name switch
        {
            "Removed" or "removed" => SplitBehavior.Removed,
            "Isolated" or "isolated" => SplitBehavior.Isolated,
            "MergedWithPrevious" or "merged_with_previous" => SplitBehavior.MergedWithPrevious,
            "MergedWithNext" or "merged_with_next" => SplitBehavior.MergedWithNext,
            "Contiguous" or "contiguous" => SplitBehavior.Contiguous,
            _ => throw new NotSupportedException($"The split behavior '{name}' is not supported")
        };

        public static string BehaviorName(SplitBehavior behavior) => behavior.ToString();

        /// <summary>
        /// {"String": "..."} or {"Regex": "..."}
        /// </summary>
        public static TextPattern Read(JsonElement element)
        {
            if (element.ValueKind == JsonValueKind.Object)
            {
                if (element.TryGetProperty("String", out JsonElement literal)) return FromString(literal.GetString());
                if (element.TryGetProperty("Regex", out JsonElement expression)) return FromRegex(expression.GetString());
            }
            else if (element.ValueKind == JsonValueKind.String)
            {
                return FromString(element.GetString());
            }

            throw new NotSupportedException($"The pattern {element.GetRawText()} is not supported");
        }

        public void Write(Utf8JsonWriter writer)
        {
            writer.WriteStartObject();
            if (Literal != null) writer.WriteString("String", Literal);
            else writer.WriteString("Regex", Expression);
            writer.WriteEndObject();
        }

        /// <summary>
        /// Rewrites the possessive quantifiers ?+, *+, ++ and {n,m}+ of Oniguruma, which .NET lacks, as atomic groups
        /// </summary>
        internal static string ToDotNet(string expression)
        {
            var builder = new StringBuilder(expression.Length + 8);
            var groupStarts = new Stack<int>();
            int lastAtom = -1;
            for (int i = 0; i < expression.Length; i++)
            {
                char c = expression[i];
                if (c == '\\' && i + 1 < expression.Length)
                {
                    lastAtom = builder.Length;
                    int end = EscapeEnd(expression, i);
                    builder.Append(expression, i, end - i);
                    i = end - 1;
                }
                else if (c == '[')
                {
                    lastAtom = builder.Length;
                    int end = ClassEnd(expression, i);
                    builder.Append(expression, i, end - i);
                    i = end - 1;
                }
                else if (c == '(')
                {
                    groupStarts.Push(builder.Length);
                    builder.Append(c);
                    lastAtom = -1;
                }
                else if (c == ')')
                {
                    builder.Append(c);
                    lastAtom = groupStarts.Count > 0 ? groupStarts.Pop() : -1;
                }
                else if (c is '?' or '*' or '+' or '{' && lastAtom >= 0)
                {
                    int end = c == '{' ? QuantifierEnd(expression, i) : i + 1;
                    if (end < 0)
                    {
                        builder.Append(c);
                        lastAtom = builder.Length - 1;
                        continue;
                    }

                    string quantifier = expression.Substring(i, end - i);
                    i = end - 1;
                    if (end < expression.Length && expression[end] == '+')
                    {
                        // possessive: (?>atom quantifier)
                        builder.Insert(lastAtom, "(?>");
                        builder.Append(quantifier).Append(')');
                        i++;
                    }
                    else
                    {
                        builder.Append(quantifier);
                        if (end < expression.Length && expression[end] == '?')
                        {
                            builder.Append('?');
                            i++;
                        }
                    }

                    lastAtom = -1;
                }
                else
                {
                    lastAtom = c is '|' or '^' or '$' ? -1 : builder.Length;
                    builder.Append(c);
                }
            }

            return builder.ToString();
        }

        private static int EscapeEnd(string expression, int start)
        {
            int end = start + 2;
            char kind = expression[start + 1];
            if (kind is 'p' or 'P' or 'x' or 'u' && end < expression.Length && expression[end] == '{')
            {
                int close = expression.IndexOf('}', end);
                return close < 0 ? expression.Length : close + 1;
            }

            return end;
        }

        private static int ClassEnd(string expression, int start)
        {
            int depth = 0;
            for (int i = start; i < expression.Length; i++)
            {
                char c = expression[i];
                if (c == '\\')
                {
                    i++;
                }
                else if (c == '[')
                {
                    depth++;
                    // a ] right after [ or [^ is a literal
                    if (i + 1 < expression.Length && expression[i + 1] == '^') i++;
                    if (i + 1 < expression.Length && expression[i + 1] == ']') i++;
                }
                else if (c == ']' && --depth == 0)
                {
                    return i + 1;
                }
            }

            return expression.Length;
        }

        private static int QuantifierEnd(string expression, int start)
        {
            int close = expression.IndexOf('}', start);
            if (close < 0) return -1;

            for (int i = start + 1; i < close; i++)
            {
                if (!char.IsAsciiDigit(expression[i]) && expression[i] != ',') return -1;
            }

            return close + 1;
        }
    }
}
