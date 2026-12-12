using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// How the attention of a transformer works. The defaults are the attention of "Attention Is All You Need": every head
    /// has its own keys and values, positions are sinusoidal encodings added to the inputs, and every position may attend
    /// to every other (or to the earlier ones with a causal mask)
    /// </summary>
    public class AttentionSettings
    {
        /// <summary>
        /// Heads of keys and values, shared by groups of query heads: 0 (the default) gives every query head its own
        /// (multi-head attention), 1 shares one between all (multi-query attention), and a divisor of the heads count in
        /// between gives grouped-query attention. Fewer key and value heads make the key-value cache smaller
        /// </summary>
        public ushort KeyValueHeadsCount { get; set; }

        [DefaultValue(PositionEncodingType.Sinusoidal)]
        public PositionEncodingType PositionEncoding { get; set; }

        /// <summary>
        /// Base of the rotary angles: dimension pair i of a head turns by position · base^(-2i/d)
        /// </summary>
        [DefaultValue(10000f)]
        public float RotaryBase { get; set; } = 10000f;

        /// <summary>
        /// Buckets of relative distance for <see cref="PositionEncodingType.RelativeBias"/>; half of them are for
        /// distances that each get their own bucket
        /// </summary>
        [DefaultValue(32)]
        public ushort RelativeBuckets { get; set; } = 32;

        /// <summary>
        /// Distance from which all larger distances share the last bucket of <see cref="PositionEncodingType.RelativeBias"/>
        /// </summary>
        [DefaultValue(128)]
        public ushort RelativeMaxDistance { get; set; } = 128;

        /// <summary>
        /// Sliding-window attention (Longformer, Mistral): a position attends only to positions less than this many
        /// steps away (before it, with a causal mask). 0 (the default) does not limit it. Decoding keeps only the keys
        /// and values of the window
        /// </summary>
        public ushort WindowSize { get; set; }

        /// <summary>
        /// Block size of a sparse attention pattern (BigBird); 0 (the default) turns it off. Positions are grouped in
        /// blocks of this size, and a block attends to its <see cref="SparseWindowBlocks"/> neighbouring blocks,
        /// <see cref="SparseGlobalBlocks"/> global blocks and <see cref="SparseRandomBlocks"/> random blocks. With a
        /// causal mask only earlier positions remain
        /// </summary>
        public ushort SparseBlockSize { get; set; }

        /// <summary>
        /// Blocks around a query's own block that it attends to: 3 means its own block and one on each side
        /// </summary>
        [DefaultValue(3)]
        public ushort SparseWindowBlocks { get; set; } = 3;

        /// <summary>
        /// The first blocks of the sequence, which attend to every position and to which every position attends
        /// </summary>
        [DefaultValue(1)]
        public ushort SparseGlobalBlocks { get; set; } = 1;

        /// <summary>
        /// Further blocks every query block attends to, chosen at random but always the same for the same block
        /// </summary>
        [DefaultValue(1)]
        public ushort SparseRandomBlocks { get; set; } = 1;

        /// <summary>
        /// Dropout of the attention weights while training, in [0, 1): every weight is dropped with this probability and
        /// the others are scaled by 1 / (1 - rate). 0 (the default) turns it off
        /// </summary>
        public float Dropout { get; set; }

        /// <summary>
        /// Multi-head latent attention (DeepSeek-V2): keys and values are both made from one shared latent vector of this
        /// size per position, and decoding keeps only the latent vectors instead of every key and value. With rotary
        /// positions, a small separate key and query part carries the rotation. 0 (the default) turns it off
        /// </summary>
        public ushort LatentDimension { get; set; }

        [DefaultValue(AttentionAlgorithm.Standard)]
        public AttentionAlgorithm Algorithm { get; set; }

        /// <summary>
        /// Random features of <see cref="AttentionAlgorithm.Linear"/> attention; more approximate soft-max better
        /// </summary>
        [DefaultValue(64)]
        public ushort RandomFeatures { get; set; } = 64;
    }
}
