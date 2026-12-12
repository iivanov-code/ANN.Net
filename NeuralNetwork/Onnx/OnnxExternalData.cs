using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Reads the tensors an ONNX model keeps in external files (data_location EXTERNAL). Every location must name a file
    /// inside the model's directory: absolute paths, drive letters, ".." and symbolic links that lead out of it are refused,
    /// as are offsets and lengths outside the file, with <see cref="InvalidDataException"/>
    /// </summary>
    internal sealed class OnnxExternalData
    {
        private const int MaximumLinks = 40;

        private static readonly StringComparison PathComparison =
            OperatingSystem.IsWindows() || OperatingSystem.IsMacOS() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

        private readonly string directory;
        private string realDirectory;

        /// <param name="directory">The directory of the model; null when the model comes without one</param>
        public OnnxExternalData(string directory)
        {
            this.directory = directory;
        }

        /// <summary>
        /// The bytes of the tensor <paramref name="tensor"/> as its external_data entries (location, offset, length)
        /// describe them
        /// </summary>
        public byte[] Read(string tensor, IReadOnlyDictionary<string, string> entries)
        {
            if (!entries.TryGetValue("location", out string location) || string.IsNullOrEmpty(location))
                throw new InvalidDataException($"The tensor {tensor} keeps its data in an external file but names no location");
            if (this.directory == null)
                throw new InvalidDataException($"The tensor {tensor} keeps its data in the external file {location}; load the model from its file, or pass the directory of its external data");

            string path = this.Resolve(tensor, location);
            long offset = Number(entries, "offset", tensor, location) ?? 0;
            long? requested = Number(entries, "length", tensor, location);

            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
                long size = stream.Length;
                if (offset > size)
                    throw new InvalidDataException($"The tensor {tensor} starts at byte {offset} of {location}, which has {size} bytes");
                long length = requested ?? size - offset;
                if (length > size - offset)
                    throw new InvalidDataException($"The tensor {tensor} takes {length} bytes from byte {offset} of {location}, which has {size} bytes");
                if (length > Array.MaxLength) throw new InvalidDataException($"The tensor {tensor} is too large to load ({length} bytes)");

                var bytes = new byte[length];
                stream.Seek(offset, SeekOrigin.Begin);
                stream.ReadExactly(bytes);
                return bytes;
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                throw new InvalidDataException($"The external data {location} of the tensor {tensor} cannot be read: {exception.Message}", exception);
            }
        }

        /// <summary>
        /// The full path of <paramref name="location"/> after following symbolic links, which must lie inside the directory
        /// </summary>
        private string Resolve(string tensor, string location)
        {
            void Refuse(string why) => throw new InvalidDataException($"The tensor {tensor} names the external data location {location}, which {why}");

            if (location.Contains('\0', StringComparison.Ordinal) || location.Contains(':', StringComparison.Ordinal)) Refuse("is not a relative file name");
            if (location[0] is '/' or '\\' || Path.IsPathRooted(location)) Refuse("is an absolute path; it must be relative to the model's directory");

            string[] parts = location.Split(new[] { '/', '\\' }, StringSplitOptions.RemoveEmptyEntries).Where(x => x != ".").ToArray();
            if (parts.Length == 0) Refuse("names no file");
            if (parts.Any(x => x == "..")) Refuse("leaves the model's directory");

            this.realDirectory ??= RealPath(this.directory, 0);
            string root = this.realDirectory.EndsWith(Path.DirectorySeparatorChar) ? this.realDirectory : this.realDirectory + Path.DirectorySeparatorChar;
            string path = Path.GetFullPath(Path.Combine(new[] { this.realDirectory }.Concat(parts).ToArray()));
            if (!path.StartsWith(root, PathComparison)) Refuse("leaves the model's directory");

            string real = RealPath(path, 0);
            if (!real.StartsWith(root, PathComparison)) Refuse("is a symbolic link out of the model's directory");
            if (!File.Exists(real)) Refuse("does not exist");
            return real;
        }

        /// <summary>
        /// The full path with every symbolic link along it followed
        /// </summary>
        private static string RealPath(string path, int depth)
        {
            if (depth > MaximumLinks) throw new InvalidDataException($"The path {path} has too many levels of symbolic links");

            string full = Path.GetFullPath(path);
            string current = Path.GetPathRoot(full) ?? string.Empty;
            foreach (string part in full[current.Length..].Split(new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar }, StringSplitOptions.RemoveEmptyEntries))
            {
                string next = Path.Combine(current, part);
                var info = new FileInfo(next);
                if (info.LinkTarget != null)
                {
                    FileSystemInfo target = info.ResolveLinkTarget(returnFinalTarget: true);
                    if (target != null) next = RealPath(target.FullName, depth + 1);
                }

                current = next;
            }

            return current;
        }

        private static long? Number(IReadOnlyDictionary<string, string> entries, string key, string tensor, string location)
        {
            if (!entries.TryGetValue(key, out string text)) return null;
            if (!long.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out long value))
                throw new InvalidDataException($"The tensor {tensor} has the {key} \"{text}\" in {location}, which is not a byte count");
            return value;
        }
    }
}
