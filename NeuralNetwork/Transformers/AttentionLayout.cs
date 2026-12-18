using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// The shape of one attention: heads, key and value heads, positions inside the attention, which keys a query sees,
    /// and the algorithm, resolved from <see cref="AttentionSettings"/>
    /// </summary>
    [Serializable]
    internal sealed class AttentionLayout
    {
        // fixed so that a saved network finds the same random blocks again
        private const ulong SparseSeed = 0x5DEECE66DUL;

        public AttentionLayout(int modelDimension, int headsCount, bool causal, bool crossAttention, AttentionSettings settings)
        {
            settings ??= new AttentionSettings();
            Validate(modelDimension, headsCount, settings);

            ModelDimension = modelDimension;
            Heads = headsCount;
            HeadDimension = modelDimension / headsCount;
            KeyValueHeads = settings.KeyValueHeadsCount == 0 ? headsCount : settings.KeyValueHeadsCount;
            Causal = causal && !crossAttention;
            CrossAttention = crossAttention;

            // a cross-attention compares positions of two different sequences, so positions stay out of it
            Position = crossAttention || settings.PositionEncoding == PositionEncodingType.Sinusoidal ? PositionEncodingType.None : settings.PositionEncoding;
            RotaryBase = settings.RotaryBase;
            RelativeBuckets = settings.RelativeBuckets;
            RelativeMaxDistance = settings.RelativeMaxDistance;
            WindowSize = crossAttention ? 0 : settings.WindowSize;
            SparseBlockSize = crossAttention ? 0 : settings.SparseBlockSize;
            SparseWindowBlocks = settings.SparseWindowBlocks;
            SparseGlobalBlocks = settings.SparseGlobalBlocks;
            SparseRandomBlocks = settings.SparseRandomBlocks;
            DropoutRate = settings.Dropout;
            LatentDimension = settings.LatentDimension;
            Algorithm = settings.Algorithm;
            RandomFeatures = settings.RandomFeatures;

            // with latent attention the rotation is carried by a separate part of every query and of a shared key
            RotaryDimension = LatentDimension > 0 && Position == PositionEncodingType.Rotary ? Math.Max(2, (HeadDimension / 2) & ~1) : 0;
            Scale = (Quad)(1 / Math.Sqrt(HeadDimension + RotaryDimension));
        }

        public int ModelDimension { get; }

        public int Heads { get; }

        public int HeadDimension { get; }

        public int KeyValueHeads { get; }

        /// <summary>
        /// Query heads that share one key and value head
        /// </summary>
        public int GroupSize => Heads / KeyValueHeads;

        public int KeyValueDimension => KeyValueHeads * HeadDimension;

        public bool Causal { get; }

        public bool CrossAttention { get; }

        /// <summary>
        /// The position method inside the attention: rotary, ALiBi, relative bias, or none
        /// </summary>
        public PositionEncodingType Position { get; }

        public float RotaryBase { get; }

        public int RelativeBuckets { get; }

        public int RelativeMaxDistance { get; }

        public int WindowSize { get; }

        public int SparseBlockSize { get; }

        public int SparseWindowBlocks { get; }

        public int SparseGlobalBlocks { get; }

        public int SparseRandomBlocks { get; }

        public float DropoutRate { get; }

        public int LatentDimension { get; }

        public bool IsLatent => LatentDimension > 0;

        /// <summary>
        /// Size of the separate rotated part of latent attention, 0 without one
        /// </summary>
        public int RotaryDimension { get; }

        public AttentionAlgorithm Algorithm { get; }

        public int RandomFeatures { get; }

        public Quad Scale { get; }

        public bool Rotary => Position == PositionEncodingType.Rotary;

        /// <summary>
        /// Whether a score gets a bias of the positions (ALiBi or relative)
        /// </summary>
        public bool HasBias => Position is PositionEncodingType.ALiBi or PositionEncodingType.RelativeBias;

        /// <summary>
        /// Whether the attention is the one of "Attention Is All You Need", which compact transformers compute
        /// </summary>
        public bool IsPlain => KeyValueHeads == Heads && Position == PositionEncodingType.None && WindowSize == 0 && SparseBlockSize == 0
                               && DropoutRate == 0 && !IsLatent && Algorithm == AttentionAlgorithm.Standard;

        public static void Validate(int modelDimension, int headsCount, AttentionSettings settings)
        {
            if (settings == null) return;
            if (headsCount < 1 || modelDimension % headsCount != 0) return;   // the network reports these

            int headDimension = modelDimension / headsCount;
            int keyValueHeads = settings.KeyValueHeadsCount == 0 ? headsCount : settings.KeyValueHeadsCount;
            if (keyValueHeads > headsCount || headsCount % keyValueHeads != 0)
                throw new ArgumentException("The heads count must be a multiple of the key and value heads count", nameof(settings.KeyValueHeadsCount));
            if (!Enum.IsDefined(settings.PositionEncoding)) throw new ArgumentException("Unknown position encoding", nameof(settings.PositionEncoding));
            if (!Enum.IsDefined(settings.Algorithm)) throw new ArgumentException("Unknown algorithm", nameof(settings.Algorithm));
            if (settings.PositionEncoding == PositionEncodingType.Rotary && settings.LatentDimension == 0 && headDimension % 2 != 0)
                throw new ArgumentException("Rotary positions need an even head dimension", nameof(settings.PositionEncoding));
            if (!(settings.RotaryBase > 1) || !float.IsFinite(settings.RotaryBase)) throw new ArgumentException("Must be greater than 1", nameof(settings.RotaryBase));
            if (settings.RelativeBuckets < 4) throw new ArgumentException("Must be at least 4", nameof(settings.RelativeBuckets));
            if (settings.RelativeMaxDistance < settings.RelativeBuckets / 2)
                throw new ArgumentException("Must be at least half the buckets", nameof(settings.RelativeMaxDistance));
            if (settings.SparseBlockSize > 0 && (settings.SparseWindowBlocks < 1 || settings.SparseWindowBlocks % 2 == 0))
                throw new ArgumentException("Must be odd: the block itself and as many on each side", nameof(settings.SparseWindowBlocks));
            if (!(settings.Dropout >= 0 && settings.Dropout < 1)) throw new ArgumentException("Must be in [0, 1)", nameof(settings.Dropout));
            if (settings.RandomFeatures < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.RandomFeatures));

            if (settings.Algorithm == AttentionAlgorithm.Linear)
            {
                if (settings.PositionEncoding is PositionEncodingType.ALiBi or PositionEncodingType.RelativeBias)
                    throw new ArgumentException("Linear attention cannot add biases to the scores; use rotary or sinusoidal positions", nameof(settings.PositionEncoding));
                if (settings.WindowSize > 0 || settings.SparseBlockSize > 0)
                    throw new ArgumentException("Linear attention sees every key; it cannot use windows or sparse patterns", nameof(settings.Algorithm));
                if (settings.Dropout > 0) throw new ArgumentException("Linear attention has no weights to drop", nameof(settings.Dropout));
                if (settings.LatentDimension > 0) throw new ArgumentException("Linear attention cannot be combined with latent attention", nameof(settings.LatentDimension));
            }
        }

        /// <summary>
        /// Whether query position <paramref name="query"/> may attend to key position <paramref name="key"/> of a key
        /// sequence of <paramref name="keyLength"/>: the mask (or the causal setting), then the window and the sparse pattern
        /// </summary>
        public bool Allows(int query, int key, int keyLength, AttentionMask mask)
        {
            if (mask != null ? !mask.Allows(query, key) : Causal && key > query) return false;
            if (WindowSize > 0 && Math.Abs(query - key) >= WindowSize) return false;
            return SparseBlockSize == 0 || SparseAllows(query, key, keyLength);
        }

        /// <summary>
        /// The keys a query can attend to lie in [Start, End)
        /// </summary>
        public (int Start, int End) Bounds(int query, int keyLength, AttentionMask mask)
        {
            int start = 0, end = keyLength;
            if (mask == null && Causal) end = Math.Min(end, query + 1);
            if (WindowSize > 0)
            {
                start = Math.Max(start, query - WindowSize + 1);
                end = Math.Min(end, query + WindowSize);
            }

            return (start, Math.Max(start, end));
        }

        /// <summary>
        /// BigBird: neighbouring blocks, global blocks (both ways) and random blocks of the query's block
        /// </summary>
        internal bool SparseAllows(int query, int key, int keyLength)
        {
            int queryBlock = query / SparseBlockSize, keyBlock = key / SparseBlockSize;
            if (Math.Abs(queryBlock - keyBlock) <= (SparseWindowBlocks - 1) / 2) return true;
            if (keyBlock < SparseGlobalBlocks || queryBlock < SparseGlobalBlocks) return true;

            // a causal query draws among the blocks up to its own, so decoding finds the same blocks as a whole sequence
            int pool = Causal ? queryBlock + 1 : (keyLength + SparseBlockSize - 1) / SparseBlockSize;
            for (int r = 0; r < SparseRandomBlocks; r++)
            {
                if ((int)(Hash((ulong)queryBlock, (ulong)r) % (ulong)pool) == keyBlock) return true;
            }

            return false;
        }

        private static ulong Hash(ulong block, ulong draw)
        {
            ulong value = SparseSeed + (block * 0x9E3779B97F4A7C15UL) + (draw * 0xBF58476D1CE4E5B9UL);
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }

        /// <summary>
        /// Rotates the pairs (i, i + d/2) of every head of <paramref name="vector"/> (heads of <paramref name="dimension"/>
        /// values) by the angles of <paramref name="position"/>; <paramref name="inverse"/> turns them back, which is also
        /// the gradient of the rotation
        /// </summary>
        public void Rotate(Span<Quad> vector, int dimension, int position, bool inverse = false)
        {
            int half = dimension / 2;
            for (int offset = 0; offset < vector.Length; offset += dimension)
            {
                for (int i = 0; i < half; i++)
                {
                    double angle = position * Math.Pow(RotaryBase, -2.0 * i / dimension);
                    float cos = (float)Math.Cos(angle), sin = inverse ? -(float)Math.Sin(angle) : (float)Math.Sin(angle);
                    float a = vector[offset + i], b = vector[offset + i + half];
                    vector[offset + i] = (a * cos) - (b * sin);
                    vector[offset + i + half] = (a * sin) + (b * cos);
                }
            }
        }
    }

    /// <summary>
    /// Biases of the scores from the positions: ALiBi slopes, or a learned table of relative distance buckets (T5)
    /// </summary>
    [Serializable]
    internal sealed class PositionBias
    {
        private readonly AttentionLayout layout;
        private readonly double[] slopes;
        private readonly Quad[] table;
        private readonly ArrayOptimizer optimizer;

        [NonSerialized]
        private Quad[] gradients;

        public PositionBias(AttentionLayout layout, OptimizerTypes optimizerType, ICollection<LearningRateOptimizer> optimizers)
        {
            this.layout = layout;
            if (layout.Position == PositionEncodingType.ALiBi)
            {
                this.slopes = Slopes(layout.Heads);
            }
            else
            {
                // zeros, as in T5, so a new network starts without a preference for any distance
                this.table = new Quad[layout.Heads * layout.RelativeBuckets];
                this.optimizer = ArrayOptimizer.Create(optimizerType, this.table.Length, optimizers);
            }
        }

        private PositionBias(PositionBias master, ReplicaContext context)
        {
            this.layout = master.layout;
            this.slopes = master.slopes;
            this.table = master.table;
            if (master.optimizer != null) this.optimizer = context.Link(master.optimizer, master.table, "table");
        }

        public PositionBias Replicate(ReplicaContext context) => new PositionBias(this, context);

        internal Quad[] Table => this.table;

        public Quad Bias(int head, int query, int key)
        {
            if (this.slopes != null) return (Quad)(-this.slopes[head] * Math.Abs(query - key));
            return this.table[(head * this.layout.RelativeBuckets) + this.Bucket(key - query)];
        }

        /// <summary>
        /// Adds the gradient of one score; <see cref="Apply"/> updates the table once the backward pass is done
        /// </summary>
        public void AddGradient(int head, int query, int key, Quad gradient)
        {
            if (this.table == null) return;
            this.gradients ??= new Quad[this.table.Length];
            this.gradients[(head * this.layout.RelativeBuckets) + this.Bucket(key - query)] += gradient;
        }

        public void Apply()
        {
            if (this.table == null) return;
            this.gradients ??= new Quad[this.table.Length];
            this.optimizer.Update(this.table, this.gradients);
            Array.Clear(this.gradients);
        }

        /// <summary>
        /// The bucket of T5 for a key <paramref name="relative"/> positions after the query
        /// </summary>
        internal int Bucket(int relative)
        {
            int buckets = this.layout.RelativeBuckets, result = 0, distance = -relative;
            if (!this.layout.Causal)
            {
                buckets /= 2;
                if (distance < 0) result += buckets;
                distance = Math.Abs(distance);
            }
            else
            {
                distance = Math.Max(distance, 0);
            }

            int exact = buckets / 2;
            if (distance < exact) return result + distance;

            int large = exact + (int)(Math.Log((double)distance / exact) / Math.Log((double)this.layout.RelativeMaxDistance / exact) * (buckets - exact));
            return result + Math.Min(large, buckets - 1);
        }

        /// <summary>
        /// The slopes of ALiBi: a geometric sequence from 2^(-8/h), interleaved for a number of heads that is not a power of 2
        /// </summary>
        internal static double[] Slopes(int heads)
        {
            static double[] PowerOfTwo(int n)
            {
                double start = Math.Pow(2, -Math.Pow(2, -(Math.Log2(n) - 3)));
                var result = new double[n];
                for (int i = 0; i < n; i++) result[i] = Math.Pow(start, i + 1);
                return result;
            }

            if (Math.Log2(heads) % 1 == 0) return PowerOfTwo(heads);

            int closest = 1 << (int)Math.Floor(Math.Log2(heads));
            var slopes = new List<double>(PowerOfTwo(closest));
            double[] doubled = Slopes(2 * closest);
            for (int i = 0; slopes.Count < heads; i += 2) slopes.Add(doubled[i]);
            return slopes.ToArray();
        }
    }
}
