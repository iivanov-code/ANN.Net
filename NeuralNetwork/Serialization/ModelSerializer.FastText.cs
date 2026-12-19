using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Embeddings;
using ANN.Net.Optimizers;
using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// fastText networks: model files that continue training exactly, and the word vectors in the text format of the
    /// reference implementation (<c>.vec</c>)
    /// </summary>
    public static partial class ModelSerializer
    {
        /// <summary>
        /// Extension of the word vector files of fastText
        /// </summary>
        public const string WordVectorsExtension = "vec";

        private const string FastTextKind = "FastText";

        /// <summary>
        /// Loads a fastText network saved with <see cref="Save(IEmbeddingNetwork, string, SaveOptions)"/>
        /// </summary>
        public static IFastTextNetwork LoadFastText(string filePath) => LoadFile<IFastTextNetwork>(filePath);

        /// <inheritdoc cref="LoadFastText(string)"/>
        public static IFastTextNetwork LoadFastText(Stream stream) => LoadModel<IFastTextNetwork>(stream);

        private static ModelDocument DescribeFastText(FastTextNetwork fastText, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors)
        {
            var rows = fastText.Rows.ToList();
            tensors.AddRange(rows.Select(x => ((TensorValues)(() => x.Values), x.Optimizer)));
            return new ModelDocument
            {
                Kind = FastTextKind,
                FastText = fastText.Settings,
                Words = fastText.Words.ToList(),
                Random = new RandomDocument { Seed = fastText.Random.Seed, Draws = fastText.Random.Draws },
                Tensors = rows.Count
            };
        }

        private static FastTextNetwork BuildFastText(ModelDocument document, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors)
        {
            RandomDocument random = Required(document.Random, "random numbers");
            List<string> words = Required(document.Words, "vocabulary");
            Require(random.Draws >= 0, "The count of random numbers cannot be negative");

            // the rows are read from the file, so they are not drawn
            var fastText = new FastTextNetwork(Required(document.FastText, "fastText settings"), words, new Utils.ReplayableRandom(random.Seed), initialize: false);
            var rows = fastText.Rows.ToList();
            Require(document.Tensors == rows.Count, $"The fastText network has {rows.Count} rows, the file {document.Tensors}");
            tensors.AddRange(rows.Select(x => ((TensorValues)(() => x.Values), x.Optimizer)));
            fastText.RestoreRandom(Resume(random));
            return fastText;
        }

        /// <summary>
        /// Writes the vector of every word of the vocabulary (its own row together with its n-grams, as
        /// <see cref="IFastTextNetwork.GetWordVector"/> gives it) in the text format of the reference implementation:
        /// a line with the number of words and the dimension, then a line per word with the word and its values,
        /// separated by spaces. The values are written in full precision. The binary <c>.bin</c> format of the
        /// reference implementation is not supported; save with <see cref="Save(IEmbeddingNetwork, string, SaveOptions)"/>
        /// to keep the n-grams and continue training
        /// </summary>
        public static void SaveWordVectors(IFastTextNetwork network, string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.Create(filePath);
            SaveWordVectors(network, stream);
        }

        /// <inheritdoc cref="SaveWordVectors(IFastTextNetwork, string)"/>
        public static void SaveWordVectors(IFastTextNetwork network, Stream stream)
        {
            ArgumentNullException.ThrowIfNull(network);
            ArgumentNullException.ThrowIfNull(stream);

            using var writer = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false), 1 << 16, leaveOpen: true) { NewLine = "\n" };
            writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{network.VocabularySize} {network.EmbeddingDimension}"));
            var line = new StringBuilder();
            for (int token = 0; token < network.VocabularySize; token++)
            {
                line.Clear().Append(network.Words[token]);
                foreach (Quad value in network.GetEmbedding(token)) line.Append(' ').Append(((float)value).ToString("R", CultureInfo.InvariantCulture));
                writer.WriteLine(line);
            }
        }

        /// <summary>
        /// Builds a fastText network over the words of a word vector file in the text format of the reference
        /// implementation (<c>.vec</c>), with the dimension of the file. The vectors become the own rows of the words.
        /// Without <paramref name="settings"/> subwords are off, so every word has exactly the vector of the file and other
        /// words have none (the zero vector). With settings that have subwords, the vectors start the word rows and the
        /// n-gram rows start at random, as the pretrained vectors of the reference implementation do, so a word's vector
        /// becomes the vector of the file only once it is trained. The output rows start at zero
        /// </summary>
        public static IFastTextNetwork LoadWordVectors(string filePath, FastTextSettings settings = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.OpenRead(filePath);
            return LoadWordVectors(stream, settings);
        }

        /// <inheritdoc cref="LoadWordVectors(string, FastTextSettings)"/>
        public static IFastTextNetwork LoadWordVectors(Stream stream, FastTextSettings settings = null)
        {
            ArgumentNullException.ThrowIfNull(stream);

            using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, 1 << 16, leaveOpen: true);
            string[] header = Fields(reader.ReadLine() ?? throw new InvalidDataException("The word vector file is empty"));
            int count = 0, dimension = 0;
            Require(header.Length == 2 && int.TryParse(header[0], NumberStyles.None, CultureInfo.InvariantCulture, out count) &&
                    int.TryParse(header[1], NumberStyles.None, CultureInfo.InvariantCulture, out dimension),
                    "The first line of a word vector file holds the number of words and the dimension");
            Require(dimension is >= 1 and <= ushort.MaxValue, $"Invalid dimension {dimension}");

            var words = new List<string>(Math.Min(count, 1 << 20));
            var vectors = new List<Quad[]>(words.Capacity);
            for (int i = 0; i < count; i++)
            {
                string line = reader.ReadLine() ?? throw new InvalidDataException($"The file announces {count} words but holds {i}");
                string[] fields = Fields(line);
                Require(fields.Length == dimension + 1, $"Line {i + 2} holds {fields.Length - 1} values instead of {dimension}");

                var vector = new Quad[dimension];
                for (int d = 0; d < dimension; d++)
                {
                    Require(float.TryParse(fields[d + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out float value) && float.IsFinite(value),
                            $"Line {i + 2} holds an invalid value '{fields[d + 1]}'");
                    vector[d] = value;
                }

                words.Add(fields[0]);
                vectors.Add(vector);
            }

            Require(string.IsNullOrWhiteSpace(reader.ReadToEnd()), $"The file holds more than the {count} words it announces");

            FastTextSettings used = Copy(settings ?? new FastTextSettings { MaxN = 0, BucketCount = 0 });
            used.EmbeddingDimension = (ushort)dimension;
            FastTextNetwork network;
            try
            {
                network = new FastTextNetwork(used, words);
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"The words of the file cannot be a vocabulary: {exception.Message}", exception);
            }

            network.SetWordRows(vectors);
            return network;
        }

        private static string[] Fields(string line) => line.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        private static FastTextSettings Copy(FastTextSettings settings) => new FastTextSettings
        {
            EmbeddingDimension = settings.EmbeddingDimension,
            Architecture = settings.Architecture,
            WindowSize = settings.WindowSize,
            UseDynamicWindow = settings.UseDynamicWindow,
            NegativeSamplesCount = settings.NegativeSamplesCount,
            NoiseDistributionPower = settings.NoiseDistributionPower,
            SubsamplingThreshold = settings.SubsamplingThreshold,
            MinN = settings.MinN,
            MaxN = settings.MaxN,
            BucketCount = settings.BucketCount,
            Seed = settings.Seed,
            OptimizerType = settings.OptimizerType
        };
    }
}
