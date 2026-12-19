using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Embeddings
{
    /// <summary>
    /// fastText with negative sampling: word2vec whose input side represents a word by its own row together with the
    /// rows of its character n-grams, hashed into a fixed number of buckets. The input matrix holds one row per word
    /// followed by one row per bucket; the output matrix holds one row per word.
    /// Every row owns its optimizer and is updated as soon as its gradient is known
    /// </summary>
    [Serializable]
    internal sealed class FastTextNetwork : IFastTextNetwork
    {
        private readonly FastTextSettings settings;
        private readonly int minN;
        private readonly int maxN;
        private readonly int bucketCount;
        private readonly string[] words;
        private readonly Dictionary<string, int> tokensByWord;
        private readonly Quad[][] inputRows;
        private readonly Quad[][] outputRows;
        private readonly ArrayOptimizer[] inputOptimizers;
        private readonly ArrayOptimizer[] outputOptimizers;
        private readonly int[][] wordRows;
        private readonly Quad[] sampleTargets;

        [NonSerialized]
        private ReplayableRandom random;

        private int[] lastInputRows;
        private int[] lastOutputTokens;
        private Quad[] lastHidden;

        public FastTextNetwork(FastTextSettings settings, IEnumerable<string> vocabulary)
            : this(settings, vocabulary, null, initialize: true)
        {
        }

        /// <summary>
        /// A network whose rows are filled from <paramref name="random"/> (by default from the seed of the settings), or
        /// left at zero for a saved network whose rows are loaded next
        /// </summary>
        internal FastTextNetwork(FastTextSettings settings, IEnumerable<string> vocabulary, ReplayableRandom random, bool initialize)
        {
            if (settings == null) throw new ArgumentNullException(nameof(settings));
            if (vocabulary == null) throw new ArgumentNullException(nameof(vocabulary));
            Validate(settings);

            this.settings = settings;
            this.words = vocabulary.ToArray();
            this.tokensByWord = CreateIndex(this.words);

            // the settings can change after the build, but the n-grams and their rows must stay the same
            bool useSubwords = settings.MaxN > 0 && settings.BucketCount > 0;
            this.minN = useSubwords ? settings.MinN : 0;
            this.maxN = useSubwords ? settings.MaxN : 0;
            this.bucketCount = useSubwords ? settings.BucketCount : 0;

            this.Optimizers = new List<LearningRateOptimizer>();
            this.random = random ?? CreateRandom(settings.Seed);

            int vocabularySize = this.words.Length;
            int dimension = settings.EmbeddingDimension;

            this.inputRows = new Quad[vocabularySize + this.bucketCount][];
            this.inputOptimizers = new ArrayOptimizer[this.inputRows.Length];
            this.outputRows = new Quad[vocabularySize][];
            this.outputOptimizers = new ArrayOptimizer[vocabularySize];

            // as in the reference implementation: uniform input vectors in [-1 / dimension, 1 / dimension], zero output vectors
            double limit = 1.0 / dimension;
            for (int row = 0; row < this.inputRows.Length; row++)
            {
                this.inputRows[row] = new Quad[dimension];
                // every row is updated as a whole, so it gets one optimizer
                this.inputOptimizers[row] = ArrayOptimizer.Create(settings.OptimizerType, dimension, this.Optimizers);
                for (int d = 0; initialize && d < dimension; d++)
                {
                    this.inputRows[row][d] = (Quad)(this.random.NextDouble() * 2 * limit - limit);
                }
            }

            for (int token = 0; token < vocabularySize; token++)
            {
                this.outputRows[token] = new Quad[dimension];
                this.outputOptimizers[token] = ArrayOptimizer.Create(settings.OptimizerType, dimension, this.Optimizers);
            }

            // a word of the vocabulary is its own row followed by the rows of its n-grams
            this.wordRows = new int[vocabularySize][];
            for (int token = 0; token < vocabularySize; token++)
            {
                List<int> rows = new List<int> { token };
                rows.AddRange(this.GetSubwordRows(this.words[token]));
                this.wordRows[token] = rows.ToArray();
            }

            // the first output word of a training sample is the real context, the rest are noise
            this.sampleTargets = NegativeSampling.CreateSampleTargets(settings.NegativeSamplesCount);
        }

        public int VocabularySize => this.words.Length;

        public int EmbeddingDimension => this.settings.EmbeddingDimension;

        public IReadOnlyList<string> Words => this.words;

        public int BucketCount => this.bucketCount;

        public Quad[][] Embeddings => this.Embed(Enumerable.Range(0, this.VocabularySize).ToArray());

        public Quad[] Values { get; private set; }

        public Quad[] Errors { get; private set; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        internal ReplayableRandom Random => this.random ?? (this.random = CreateRandom(this.settings.Seed));

        internal void RestoreRandom(ReplayableRandom restored) => this.random = restored;

        /// <summary>
        /// The settings the network works with: those it was built with, with the n-grams and the optimizer type it
        /// has whatever the settings say now
        /// </summary>
        internal FastTextSettings Settings => new FastTextSettings
        {
            EmbeddingDimension = this.settings.EmbeddingDimension,
            Architecture = this.settings.Architecture,
            WindowSize = this.settings.WindowSize,
            UseDynamicWindow = this.settings.UseDynamicWindow,
            NegativeSamplesCount = this.settings.NegativeSamplesCount,
            NoiseDistributionPower = this.settings.NoiseDistributionPower,
            SubsamplingThreshold = this.settings.SubsamplingThreshold,
            MinN = this.maxN > 0 ? (ushort)this.minN : this.settings.MinN,
            MaxN = (ushort)this.maxN,
            BucketCount = this.bucketCount,
            Seed = this.settings.Seed,
            OptimizerType = this.outputOptimizers[0].Type
        };

        /// <summary>
        /// Every input row (the words, then the n-gram buckets) and then every output row, with its optimizer
        /// </summary>
        internal IEnumerable<(Quad[] Values, ArrayOptimizer Optimizer)> Rows =>
            this.inputRows.Zip(this.inputOptimizers).Concat(this.outputRows.Zip(this.outputOptimizers));

        /// <summary>
        /// Sets the own row of every word, as the pretrained vectors of the reference implementation do
        /// </summary>
        internal void SetWordRows(IReadOnlyList<Quad[]> vectors)
        {
            if (vectors.Count != this.VocabularySize) throw new ArgumentException($"Expected {this.VocabularySize} vectors but found {vectors.Count}", nameof(vectors));

            for (int token = 0; token < vectors.Count; token++)
            {
                if (vectors[token].Length != this.EmbeddingDimension)
                    throw new ArgumentException($"The vector of '{this.words[token]}' has {vectors[token].Length} values, not {this.EmbeddingDimension}", nameof(vectors));

                vectors[token].CopyTo(this.inputRows[token], 0);
            }
        }

        public Quad[] Propagate(int[] inputTokens, int[] outputTokens)
        {
            if (inputTokens == null) throw new ArgumentNullException(nameof(inputTokens));
            if (outputTokens == null) throw new ArgumentNullException(nameof(outputTokens));
            if (inputTokens.Length < 1) throw new ArgumentException("At least one input token is required", nameof(inputTokens));
            if (outputTokens.Length < 1) throw new ArgumentException("At least one output token is required", nameof(outputTokens));
            this.ValidateTokens(inputTokens, nameof(inputTokens));
            this.ValidateTokens(outputTokens, nameof(outputTokens));

            int dimension = this.EmbeddingDimension;

            // the hidden vector is the mean of the rows of all input words and all their n-grams
            int[] rows = inputTokens.SelectMany(token => this.wordRows[token]).ToArray();
            Quad[] hidden = this.Mean(rows);

            Quad[] scores = new Quad[outputTokens.Length];
            for (int k = 0; k < outputTokens.Length; k++)
            {
                Quad[] embedding = this.outputRows[outputTokens[k]];
                double logit = 0;
                for (int d = 0; d < dimension; d++)
                {
                    logit += (double)(float)(hidden[d] * embedding[d]);
                }

                scores[k] = NegativeSampling.Sigmoid(logit);
            }

            this.lastInputRows = rows;
            this.lastOutputTokens = outputTokens;
            this.lastHidden = hidden;
            this.Values = scores;
            return scores;
        }

        public Quad Backpropagate(Quad[] targets)
        {
            if (targets == null) throw new ArgumentNullException(nameof(targets));
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (targets.Length != this.lastOutputTokens.Length)
                throw new ArgumentException("Targets count differs from the propagated output tokens count", nameof(targets));

            int dimension = this.EmbeddingDimension;

            Quad totalLoss = 0;
            Quad[] errors = new Quad[targets.Length];
            Quad[] hiddenGradient = new Quad[dimension];

            // the gradient towards the hidden vector uses the output rows before they are updated
            for (int k = 0; k < targets.Length; k++)
            {
                errors[k] = this.Values[k] - targets[k];
                totalLoss += NegativeSampling.Loss(targets[k], this.Values[k]);

                Quad[] embedding = this.outputRows[this.lastOutputTokens[k]];
                for (int d = 0; d < dimension; d++)
                {
                    hiddenGradient[d] += errors[k] * embedding[d];
                }
            }

            this.Errors = errors;

            Quad[] gradient = new Quad[dimension];
            for (int k = 0; k < targets.Length; k++)
            {
                int token = this.lastOutputTokens[k];
                for (int d = 0; d < dimension; d++)
                {
                    gradient[d] = errors[k] * this.lastHidden[d];
                }

                this.outputOptimizers[token].Update(this.outputRows[token], gradient);
            }

            // as in the reference implementation every input row takes the whole gradient of the hidden vector, not a
            // share of it: a word has a dozen or more n-gram rows, and a share would make each of them learn that much
            // slower. A row that occurs several times (a repeated context word, two n-grams in one bucket) takes one
            // step with the gradient times the number of occurrences
            int[] rows = (int[])this.lastInputRows.Clone();
            Array.Sort(rows);
            for (int i = 0; i < rows.Length;)
            {
                int row = rows[i];
                int occurrences = 1;
                while (i + occurrences < rows.Length && rows[i + occurrences] == row)
                {
                    occurrences++;
                }

                for (int d = 0; d < dimension; d++)
                {
                    gradient[d] = hiddenGradient[d] * occurrences;
                }

                this.inputOptimizers[row].Update(this.inputRows[row], gradient);
                i += occurrences;
            }

            return totalLoss;
        }

        public Quad Train(IEnumerable<int[]> sequences)
        {
            if (sequences == null) throw new ArgumentNullException(nameof(sequences));

            List<int[]> corpus = sequences.ToList();
            foreach (int[] sequence in corpus)
            {
                if (sequence == null) throw new ArgumentException("Sequences must not contain null", nameof(sequences));
                this.ValidateTokens(sequence, nameof(sequences));
            }

            long[] counts = new long[this.VocabularySize];
            long totalCount = NegativeSampling.CountTokens(corpus, counts);
            if (totalCount == 0)
            {
                return 0;
            }

            NoiseDistribution noise = new NoiseDistribution(counts, this.settings.NoiseDistributionPower);

            double totalLoss = 0;
            long samplesCount = 0;

            foreach (int[] sequence in corpus)
            {
                int[] tokens = NegativeSampling.Subsample(sequence, counts, totalCount, this.settings.SubsamplingThreshold, this.Random);
                totalLoss += NegativeSampling.ForEachSample(tokens,
                                                            this.settings.Architecture,
                                                            this.settings.WindowSize,
                                                            this.settings.UseDynamicWindow,
                                                            this.Random,
                                                            (inputs, positive) => this.TrainSample(inputs, positive, noise),
                                                            ref samplesCount);
            }

            return samplesCount == 0 ? 0 : (Quad)(totalLoss / samplesCount);
        }

        public Quad Train(IEnumerable<string[]> sentences)
        {
            if (sentences == null) throw new ArgumentNullException(nameof(sentences));

            List<int[]> sequences = new List<int[]>();
            foreach (string[] sentence in sentences)
            {
                if (sentence == null) throw new ArgumentException("Sentences must not contain null", nameof(sentences));
                sequences.Add(this.Encode(sentence));
            }

            return this.Train(sequences);
        }

        public int GetToken(string word)
        {
            if (word == null) throw new ArgumentNullException(nameof(word));

            return this.tokensByWord.TryGetValue(word, out int token) ? token : -1;
        }

        public int[] Encode(IEnumerable<string> words)
        {
            if (words == null) throw new ArgumentNullException(nameof(words));

            List<int> tokens = new List<int>();
            foreach (string word in words)
            {
                if (word == null) throw new ArgumentException("Words must not contain null", nameof(words));

                if (this.tokensByWord.TryGetValue(word, out int token))
                {
                    tokens.Add(token);
                }
            }

            return tokens.ToArray();
        }

        public IReadOnlyList<string> GetSubwords(string word)
        {
            return Subwords.Extract(word, this.minN, this.maxN);
        }

        public Quad[] GetEmbedding(int token)
        {
            this.ValidateToken(token, nameof(token));
            return this.Mean(this.wordRows[token]);
        }

        public Quad[][] Embed(int[] tokens)
        {
            if (tokens == null) throw new ArgumentNullException(nameof(tokens));
            this.ValidateTokens(tokens, nameof(tokens));

            Quad[][] vectors = new Quad[tokens.Length][];
            for (int t = 0; t < tokens.Length; t++)
            {
                vectors[t] = this.Mean(this.wordRows[tokens[t]]);
            }

            return vectors;
        }

        public Quad[] GetWordVector(string word)
        {
            int token = this.GetToken(word);
            if (token >= 0)
            {
                return this.GetEmbedding(token);
            }

            // a word outside the vocabulary has no row of its own, only its n-grams
            int[] rows = this.GetSubwordRows(word).ToArray();
            return rows.Length == 0 ? new Quad[this.EmbeddingDimension] : this.Mean(rows);
        }

        public Quad CosineSimilarity(int first, int second)
        {
            this.ValidateToken(first, nameof(first));
            this.ValidateToken(second, nameof(second));

            return NegativeSampling.CosineSimilarity(this.GetEmbedding(first), this.GetEmbedding(second));
        }

        public Quad CosineSimilarity(string first, string second)
        {
            return NegativeSampling.CosineSimilarity(this.GetWordVector(first), this.GetWordVector(second));
        }

        public IReadOnlyList<(int Token, Quad Similarity)> MostSimilar(int token, int count)
        {
            this.ValidateToken(token, nameof(token));
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), "Must be greater than 0");

            return this.MostSimilar(this.GetEmbedding(token), token, count);
        }

        public IReadOnlyList<(string Word, Quad Similarity)> MostSimilar(string word, int count)
        {
            if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), "Must be greater than 0");

            return this.MostSimilar(this.GetWordVector(word), this.GetToken(word), count)
                       .Select(s => (this.words[s.Token], s.Similarity))
                       .ToList();
        }

        private List<(int Token, Quad Similarity)> MostSimilar(Quad[] vector, int excludedToken, int count)
        {
            List<(int Token, Quad Similarity)> similarities = new List<(int Token, Quad Similarity)>(this.VocabularySize);
            for (int other = 0; other < this.VocabularySize; other++)
            {
                if (other == excludedToken) continue;
                similarities.Add((other, NegativeSampling.CosineSimilarity(vector, this.GetEmbedding(other))));
            }

            return similarities.OrderByDescending(s => s.Similarity)
                               .ThenBy(s => s.Token)
                               .Take(count)
                               .ToList();
        }

        private double TrainSample(int[] inputTokens, int positiveToken, NoiseDistribution noise)
        {
            this.Propagate(inputTokens, NegativeSampling.DrawOutputTokens(positiveToken, this.settings.NegativeSamplesCount, noise, this.Random));
            return this.Backpropagate(this.sampleTargets);
        }

        /// <summary>
        /// Rows of the n-grams of the word: the n-gram hash modulo the number of buckets, after the word rows
        /// </summary>
        private IEnumerable<int> GetSubwordRows(string word)
        {
            return Subwords.Extract(word, this.minN, this.maxN)
                           .Select(ngram => this.VocabularySize + (int)(Subwords.Hash(ngram) % (uint)this.bucketCount));
        }

        /// <summary>
        /// Mean of the input rows; a row listed twice counts twice
        /// </summary>
        private Quad[] Mean(int[] rows)
        {
            int dimension = this.EmbeddingDimension;
            Quad[] mean = new Quad[dimension];
            foreach (int row in rows)
            {
                Quad[] values = this.inputRows[row];
                for (int d = 0; d < dimension; d++)
                {
                    mean[d] += values[d];
                }
            }

            if (rows.Length > 1)
            {
                for (int d = 0; d < dimension; d++)
                {
                    mean[d] /= rows.Length;
                }
            }

            return mean;
        }

        private void ValidateTokens(int[] tokens, string parameterName)
        {
            foreach (int token in tokens)
            {
                this.ValidateToken(token, parameterName);
            }
        }

        private void ValidateToken(int token, string parameterName)
        {
            if (token < 0 || token >= this.VocabularySize)
                throw new ArgumentOutOfRangeException(parameterName, $"Token {token} is outside the vocabulary of size {this.VocabularySize}");
        }

        private static ReplayableRandom CreateRandom(int? seed) => ReplayableRandom.Create(seed);

        private static Dictionary<string, int> CreateIndex(string[] words)
        {
            if (words.Length < 2) throw new ArgumentException("The vocabulary needs at least 2 words", nameof(words));

            Dictionary<string, int> index = new Dictionary<string, int>(words.Length, StringComparer.Ordinal);
            for (int token = 0; token < words.Length; token++)
            {
                string word = words[token];
                if (string.IsNullOrEmpty(word)) throw new ArgumentException("Words must not be null or empty", nameof(words));
                if (!index.TryAdd(word, token)) throw new ArgumentException($"The word '{word}' is in the vocabulary twice", nameof(words));
            }

            return index;
        }

        private static void Validate(FastTextSettings settings)
        {
            if (settings.EmbeddingDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.EmbeddingDimension));
            if (settings.WindowSize < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.WindowSize));
            if (settings.NegativeSamplesCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.NegativeSamplesCount));
            if (settings.NoiseDistributionPower < 0) throw new ArgumentException("Must not be negative", nameof(settings.NoiseDistributionPower));
            if (settings.SubsamplingThreshold < 0) throw new ArgumentException("Must not be negative", nameof(settings.SubsamplingThreshold));
            if (float.IsNaN(settings.NoiseDistributionPower) || float.IsNaN(settings.SubsamplingThreshold))
                throw new ArgumentException("Must be a number", nameof(settings));
            if (settings.BucketCount < 0) throw new ArgumentException("Must not be negative", nameof(settings.BucketCount));
            if (settings.MaxN > 0 && (settings.MinN < 1 || settings.MinN > settings.MaxN))
                throw new ArgumentException("Must be between 1 and MaxN", nameof(settings.MinN));
        }
    }
}
