using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace ANN.Net.Data
{
    /// <summary>
    /// How a CSV file is read
    /// </summary>
    public sealed class CsvOptions
    {
        public char Delimiter { get; set; } = ',';

        /// <summary>
        /// Whether the first row names the columns
        /// </summary>
        public bool HasHeader { get; set; } = true;

        /// <summary>
        /// Numbers are parsed with this culture; the invariant culture (a dot for decimals) by default
        /// </summary>
        public CultureInfo Culture { get; set; } = CultureInfo.InvariantCulture;

        /// <summary>
        /// Lines that are empty or only white space are skipped
        /// </summary>
        public bool SkipEmptyLines { get; set; } = true;
    }

    /// <summary>
    /// A table read from CSV (RFC 4180: quoted fields may hold delimiters, line breaks and doubled quotes), with helpers
    /// that turn columns into numbers or one-hot vectors
    /// </summary>
    public sealed class CsvTable
    {
        private readonly CultureInfo culture;

        private CsvTable(IReadOnlyList<string> header, IReadOnlyList<string[]> rows, CultureInfo culture)
        {
            Header = header;
            Rows = rows;
            this.culture = culture;
        }

        /// <summary>
        /// Column names: from the header, or "0", "1", ... without one
        /// </summary>
        public IReadOnlyList<string> Header { get; }

        public IReadOnlyList<string[]> Rows { get; }

        public static CsvTable Load(string path, CsvOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(path);
            using var reader = new StreamReader(path, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return Read(reader, options);
        }

        public static CsvTable Parse(string text, CsvOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(text);
            using var reader = new StringReader(text);
            return Read(reader, options);
        }

        public static CsvTable Read(TextReader reader, CsvOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(reader);
            options ??= new CsvOptions();
            if (options.Delimiter is '"' or '\r' or '\n') throw new ArgumentException("The delimiter cannot be a quote or a line break", nameof(options));

            List<string[]> records = Records(reader, options).ToList();
            string[] header;
            if (options.HasHeader)
            {
                if (records.Count == 0) throw new InvalidDataException("The CSV has no header");
                header = records[0];
                records.RemoveAt(0);
                var duplicate = header.GroupBy(x => x).FirstOrDefault(x => x.Count() > 1);
                if (duplicate != null) throw new InvalidDataException($"The column {duplicate.Key} appears twice");
            }
            else
            {
                header = Enumerable.Range(0, records.Count == 0 ? 0 : records[0].Length).Select(i => i.ToString(CultureInfo.InvariantCulture)).ToArray();
            }

            for (int r = 0; r < records.Count; r++)
            {
                if (records[r].Length != header.Length)
                    throw new InvalidDataException($"Row {r + 1} has {records[r].Length} fields but the table has {header.Length} columns");
            }

            return new CsvTable(header, records, options.Culture ?? CultureInfo.InvariantCulture);
        }

        public int ColumnIndex(string column)
        {
            ArgumentNullException.ThrowIfNull(column);
            for (int i = 0; i < Header.Count; i++)
            {
                if (Header[i] == column) return i;
            }

            throw new ArgumentException($"There is no column {column}", nameof(column));
        }

        /// <summary>
        /// The values of a column as text
        /// </summary>
        public IReadOnlyList<string> Column(string column)
        {
            int index = ColumnIndex(column);
            return Rows.Select(x => x[index]).ToArray();
        }

        /// <summary>
        /// One vector per row of the numbers in <paramref name="columns"/>, in that order; every column when none are given
        /// </summary>
        public Quad[][] Numbers(params string[] columns)
        {
            int[] indexes = (columns == null || columns.Length == 0 ? Header : columns).Select(ColumnIndex).ToArray();
            var result = new Quad[Rows.Count][];
            for (int r = 0; r < Rows.Count; r++)
            {
                result[r] = new Quad[indexes.Length];
                for (int c = 0; c < indexes.Length; c++)
                {
                    string field = Rows[r][indexes[c]].Trim();
                    if (!float.TryParse(field, NumberStyles.Float, culture, out float value))
                        throw new FormatException($"Row {r + 1}, column {Header[indexes[c]]}: '{field}' is not a number");
                    result[r][c] = value;
                }
            }

            return result;
        }

        /// <summary>
        /// The categories of a column as one-hot vectors, and the encoder (categories sorted) to decode them
        /// </summary>
        public (Quad[][] Vectors, CategoryEncoder<string> Encoder) OneHot(string column)
        {
            IReadOnlyList<string> values = Column(column);
            var encoder = CategoryEncoder<string>.Fit(values.Select(x => x.Trim()));
            return (values.Select(x => encoder.Encode(x.Trim())).ToArray(), encoder);
        }

        /// <summary>
        /// Every row as one vector: numeric columns as they are and the other ones one-hot encoded, in column order,
        /// without <paramref name="exclude"/> (such as the target columns)
        /// </summary>
        public Quad[][] Features(params string[] exclude)
        {
            var parts = new List<Quad[][]>();
            foreach (string column in Header)
            {
                if (exclude != null && exclude.Contains(column)) continue;
                parts.Add(IsNumeric(column) ? Numbers(column) : OneHot(column).Vectors);
            }

            return Enumerable.Range(0, Rows.Count).Select(r => parts.SelectMany(x => x[r]).ToArray()).ToArray();
        }

        public bool IsNumeric(string column)
        {
            int index = ColumnIndex(column);
            return Rows.All(x => float.TryParse(x[index].Trim(), NumberStyles.Float, culture, out _));
        }

        private static IEnumerable<string[]> Records(TextReader reader, CsvOptions options)
        {
            var fields = new List<string>();
            var field = new StringBuilder();
            bool quoted = false, fieldStarted = false, any = false;
            int character;
            while ((character = reader.Read()) != -1)
            {
                char c = (char)character;
                if (quoted)
                {
                    if (c != '"')
                    {
                        field.Append(c);
                    }
                    else if (reader.Peek() == '"')
                    {
                        reader.Read();
                        field.Append('"');
                    }
                    else
                    {
                        quoted = false;
                    }

                    continue;
                }

                if (c == '"' && !fieldStarted)
                {
                    quoted = fieldStarted = any = true;
                }
                else if (c == options.Delimiter)
                {
                    fields.Add(field.ToString());
                    field.Clear();
                    fieldStarted = false;
                    any = true;
                }
                else if (c is '\n' or '\r')
                {
                    if (c == '\r' && reader.Peek() == '\n') reader.Read();
                    if (Finish(fields, field, options, out string[] record)) yield return record;
                    fields = new List<string>();
                    fieldStarted = any = false;
                }
                else
                {
                    field.Append(c);
                    fieldStarted = any = true;
                }
            }

            if (quoted) throw new InvalidDataException("A quoted field is not closed");
            if (any && Finish(fields, field, options, out string[] last)) yield return last;
        }

        private static bool Finish(List<string> fields, StringBuilder field, CsvOptions options, out string[] record)
        {
            fields.Add(field.ToString());
            field.Clear();
            record = fields.ToArray();
            bool blank = record.Length == 1 && string.IsNullOrWhiteSpace(record[0]);
            return !(blank && options.SkipEmptyLines);
        }
    }
}
