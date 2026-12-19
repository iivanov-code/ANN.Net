using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Optimizers;

namespace ANN.Net.Utils
{
    /// <summary>
    /// Inverted dropout: in training every value is kept with probability 1 - rate and scaled by 1 / (1 - rate), or set
    /// to 0, so the expected value does not change and inference needs no scaling. Outside training the values pass
    /// unchanged.
    /// The mask is not drawn from a shared random generator but computed from the seed, the replica, the number of
    /// earlier training propagations and the position of the value, so batches give the same result on any number of
    /// threads, and the second propagation of a batch trained on a loss of all outputs together drops the same values
    /// as the first
    /// </summary>
    [Serializable]
    internal sealed class Dropout
    {
        private const ulong Golden = 0x9E3779B97F4A7C15UL;

        private readonly ulong stream;
        private readonly Counter counter;
        private readonly Quad scale;

        // the master's own: the counters of its training replicas by the index of the replica, kept here rather than in
        // the replicas so that they outlive the replicas and can be saved with the network
        private readonly List<Counter> replicaCounters = new List<Counter>();

        [NonSerialized]
        private Quad[] mask;

        public Dropout(float rate, ulong seed)
        {
            if (!(rate >= 0 && rate < 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be in [0, 1)");

            Rate = rate;
            Seed = seed;
            scale = 1 / (1 - rate);
            counter = new Counter();
        }

        private Dropout(Dropout master, ReplicaContext context)
        {
            Rate = master.Rate;
            Seed = master.Seed;
            scale = master.scale;
            stream = (ulong)context.Index + 1;

            // a training replica continues the masks of the replica with its index before it; listing the tensors draws none
            counter = context.IsEnumeration ? new Counter() : master.ReplicaCounter(context.Index);
            context.Dropouts.Add(master);

            int index = context.LayerState.Count;
            context.LayerState.Add(counter);

            // the second propagation of a batch replays the masks of the first
            context.Resetters.Add(() => counter.Position = counter.BatchStart);
            context.Finishers.Add(contexts =>
            {
                foreach (ReplicaContext replica in contexts)
                {
                    var state = (Counter)replica.LayerState[index];
                    state.BatchStart = state.Position;
                }
            });
        }

        /// <summary>
        /// Dropout with a seed drawn from the network's random numbers, or null for rate 0, which draws nothing so the
        /// weights of a network without dropout stay as they were
        /// </summary>
        public static Dropout Create(float rate)
        {
            if (rate == 0) return null;
            if (!(rate > 0 && rate < 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be in [0, 1)");

            return new Dropout(rate, (ulong)NetworkUtils.Rand.NextInt64(long.MinValue, long.MaxValue));
        }

        public Dropout Replicate(ReplicaContext context) => new Dropout(this, context ?? throw new ArgumentNullException(nameof(context)));

        /// <summary>
        /// Probability of dropping a value, in [0, 1)
        /// </summary>
        public float Rate { get; }

        public ulong Seed { get; private set; }

        /// <summary>
        /// Training propagations so far, which pick the next mask
        /// </summary>
        public ulong Position => counter.Position;

        /// <summary>
        /// Training propagations so far of every training replica of the network, by the index of the replica, for
        /// mini-batches; empty before the first batch
        /// </summary>
        public IReadOnlyList<ulong> ReplicaPositions => replicaCounters.Select(x => x.Position).ToList();

        /// <summary>
        /// Continues from a saved seed and position, so the masks go on as they would have; with
        /// <paramref name="replicaPositions"/> the masks of the training replicas as well (the replicas of later indexes
        /// start afresh)
        /// </summary>
        public void Restore(ulong seed, ulong position, IReadOnlyList<ulong> replicaPositions = null)
        {
            Seed = seed;
            counter.Position = position;
            counter.BatchStart = position;
            replicaPositions ??= Array.Empty<ulong>();
            for (int i = 0; i < Math.Max(replicaPositions.Count, replicaCounters.Count); i++)
            {
                Counter replica = ReplicaCounter(i);
                replica.Position = i < replicaPositions.Count ? replicaPositions[i] : 0;
                replica.BatchStart = replica.Position;
            }
        }

        /// <summary>
        /// The counter of training replica <paramref name="index"/>
        /// </summary>
        private Counter ReplicaCounter(int index)
        {
            lock (replicaCounters)
            {
                while (replicaCounters.Count <= index) replicaCounters.Add(new Counter());
                return replicaCounters[index];
            }
        }

        /// <summary>
        /// Key of the mask of one training propagation, or null outside training; with <see cref="Factor"/> the mask can be
        /// computed element by element, and again in the backward pass, without being stored
        /// </summary>
        public ulong? NextKey(bool training)
        {
            if (!training || Rate == 0) return null;
            return Mix(Mix(Seed + (stream * Golden)) + (counter.Position++ * Golden));
        }

        /// <summary>
        /// 1 / (1 - rate) for a kept element of the mask of <paramref name="key"/>, 0 for a dropped one
        /// </summary>
        public Quad Factor(ulong key, long index)
        {
            float uniform = (Mix(key + ((ulong)(index + 1) * Golden)) >> 40) * (1f / (1 << 24));
            return uniform >= Rate ? scale : 0;
        }

        /// <summary>
        /// The values with the dropped ones set to 0 and the others scaled; the same array outside training
        /// </summary>
        public Quad[] Apply(Quad[] values, bool training)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (!training || Rate == 0)
            {
                mask = null;
                return values;
            }

            ulong key = Mix(Mix(Seed + (stream * Golden)) + (counter.Position++ * Golden));
            mask = new Quad[values.Length];
            var result = new Quad[values.Length];
            for (int i = 0; i < values.Length; i++)
            {
                // the top 24 bits as a uniform float in [0, 1)
                float uniform = (Mix(key + ((ulong)(i + 1) * Golden)) >> 40) * (1f / (1 << 24));
                if (uniform >= Rate)
                {
                    mask[i] = scale;
                    result[i] = values[i] * scale;
                }
            }

            return result;
        }

        /// <summary>
        /// A sequence as one array of values, token after token
        /// </summary>
        public Quad[][] Apply(Quad[][] sequence, bool training)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            if (!training || Rate == 0)
            {
                mask = null;
                return sequence;
            }

            Quad[] flat = Apply(Flatten(sequence), true);
            return Split(flat, sequence);
        }

        /// <summary>
        /// The gradient with respect to the values before the last <see cref="Apply(Quad[], bool)"/>
        /// </summary>
        public Quad[] Backpropagate(Quad[] gradient)
        {
            ArgumentNullException.ThrowIfNull(gradient);
            if (mask == null) return gradient;
            if (gradient.Length != mask.Length) throw new ArgumentException($"Expected {mask.Length} gradients but found {gradient.Length}", nameof(gradient));

            var result = new Quad[gradient.Length];
            for (int i = 0; i < gradient.Length; i++) result[i] = gradient[i] * mask[i];
            return result;
        }

        public Quad[][] Backpropagate(Quad[][] gradients)
        {
            ArgumentNullException.ThrowIfNull(gradients);
            if (mask == null) return gradients;

            return Split(Backpropagate(Flatten(gradients)), gradients);
        }

        private static Quad[] Flatten(Quad[][] sequence)
        {
            int length = 0;
            foreach (Quad[] token in sequence) length += token.Length;

            var flat = new Quad[length];
            int offset = 0;
            foreach (Quad[] token in sequence)
            {
                token.CopyTo(flat, offset);
                offset += token.Length;
            }

            return flat;
        }

        private static Quad[][] Split(Quad[] flat, Quad[][] shape)
        {
            var result = new Quad[shape.Length][];
            int offset = 0;
            for (int t = 0; t < shape.Length; t++)
            {
                result[t] = flat.AsSpan(offset, shape[t].Length).ToArray();
                offset += shape[t].Length;
            }

            return result;
        }

        /// <summary>
        /// SplitMix64 finalizer
        /// </summary>
        private static ulong Mix(ulong value)
        {
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }

        /// <summary>
        /// Training propagations so far, and how many of them came before the current batch
        /// </summary>
        [Serializable]
        private sealed class Counter
        {
            public ulong Position { get; set; }

            public ulong BatchStart { get; set; }
        }
    }
}
