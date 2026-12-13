using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Settings of a fastText network. The vocabulary is not part of the settings: it is given to the factory as the
    /// list of words, whose positions are the token ids. The defaults follow the reference implementation, except
    /// <see cref="BucketCount"/>
    /// </summary>
    public class FastTextSettings
    {
        /// <summary>
        /// Size of the learned vector of every word and of every n-gram bucket
        /// </summary>
        [DefaultValue(100)]
        public ushort EmbeddingDimension { get; set; } = 100;

        [DefaultValue(Word2VecArchitecture.SkipGram)]
        public Word2VecArchitecture Architecture { get; set; }

        /// <summary>
        /// Number of words on each side of the center word that count as its context
        /// </summary>
        [DefaultValue(5)]
        public ushort WindowSize { get; set; } = 5;

        /// <summary>
        /// When true the window of every center word is shrunk to a random size in [1, WindowSize],
        /// which gives nearby words more weight
        /// </summary>
        [DefaultValue(true)]
        public bool UseDynamicWindow { get; set; } = true;

        /// <summary>
        /// Number of noise words scored against every real context word
        /// </summary>
        [DefaultValue(5)]
        public ushort NegativeSamplesCount { get; set; } = 5;

        /// <summary>
        /// Noise words are drawn with probability proportional to their count raised to this power;
        /// fastText uses 0.5 where word2vec uses 0.75
        /// </summary>
        [DefaultValue(0.5f)]
        public float NoiseDistributionPower { get; set; } = 0.5f;

        /// <summary>
        /// Words more frequent than this fraction of the corpus are randomly dropped from the
        /// training sentences; 0 disables subsampling
        /// </summary>
        [DefaultValue(1e-4f)]
        public float SubsamplingThreshold { get; set; } = 1e-4f;

        /// <summary>
        /// Shortest character n-gram, counting the &lt; and &gt; that mark the start and the end of the word
        /// </summary>
        [DefaultValue(3)]
        public ushort MinN { get; set; } = 3;

        /// <summary>
        /// Longest character n-gram; 0 turns subwords off, so every word only has its own vector as in word2vec
        /// </summary>
        [DefaultValue(6)]
        public ushort MaxN { get; set; } = 6;

        /// <summary>
        /// Number of rows the n-grams are hashed into. Different n-grams can share a row, so fewer rows save memory
        /// at the price of more collisions. The reference implementation uses 2,000,000; the default is smaller because
        /// every row is allocated with its optimizer when the network is built. 0 turns subwords off
        /// </summary>
        [DefaultValue(200_000)]
        public int BucketCount { get; set; } = 200_000;

        /// <summary>
        /// Seed of the random source used for initialization, window shrinking, subsampling
        /// and negative sampling; null gives a different sequence on every run
        /// </summary>
        public int? Seed { get; set; }

        [DefaultValue(OptimizerTypes.Normal)]
        public OptimizerTypes OptimizerType { get; set; }
    }
}
