using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Values of a network tensor, wherever the network keeps them
    /// </summary>
    internal delegate Span<Quad> TensorValues();

    /// <summary>
    /// Built while a training replica is made: every trainable tensor of the network is shared with the replica, and
    /// the replica gets a collector in place of the tensor's optimizer
    /// </summary>
    internal sealed class ReplicaContext
    {
        private readonly List<(ArrayOptimizer Master, ArrayOptimizer Collector, TensorValues Values)> links = new List<(ArrayOptimizer, ArrayOptimizer, TensorValues)>();

        private readonly bool enumerating;

        public ReplicaContext(int index = 0)
        {
            Index = index;
        }

        private ReplicaContext(bool enumerating)
        {
            this.enumerating = enumerating;
        }

        /// <summary>
        /// A context in which building a replica only lists the tensors of the network, in the order a replica links
        /// them: <see cref="Link(ArrayOptimizer, Quad[])"/> keeps the master's optimizer instead of making a collector, so
        /// the "replica" is the network itself. Saving uses it to reach every trainable tensor, and loading to put
        /// them back into a network built from the same settings
        /// </summary>
        public static ReplicaContext ForEnumeration() => new ReplicaContext(enumerating: true);

        /// <summary>
        /// Whether this context only lists the tensors of the network (<see cref="ForEnumeration"/>)
        /// </summary>
        public bool IsEnumeration => enumerating;

        /// <summary>
        /// State of the network that is not trained but changes in training, such as the running averages of batch
        /// normalization, in the order the replica was built; a checkpoint keeps it with the tensors
        /// </summary>
        public List<Quad[]> Buffers { get; } = new List<Quad[]>();

        /// <summary>
        /// The dropouts of the network, in the order the replica was built
        /// </summary>
        public List<Utils.Dropout> Dropouts { get; } = new List<Utils.Dropout>();

        /// <summary>
        /// Position of the replica among the replicas of its network; replica i always trains chunk i of a batch
        /// </summary>
        public int Index { get; }

        public IReadOnlyList<(ArrayOptimizer Master, ArrayOptimizer Collector, TensorValues Values)> Links => links;

        /// <summary>
        /// Per-layer work to finish a batch, such as the running averages of batch normalization
        /// </summary>
        public List<Action<IReadOnlyList<ReplicaContext>>> Finishers { get; } = new List<Action<IReadOnlyList<ReplicaContext>>>();

        /// <summary>
        /// Per-layer work that forgets what the replica recorded while propagating, for batches whose samples are
        /// propagated twice: once for their outputs and once more for their gradients
        /// </summary>
        public List<Action> Resetters { get; } = new List<Action>();

        public ArrayOptimizer Link(ArrayOptimizer master, Quad[] values) => Link(master, () => values);

        public ArrayOptimizer Link(ArrayOptimizer master, Quad[,] values) =>
            Link(master, () => MemoryMarshal.CreateSpan(ref Unsafe.As<byte, Quad>(ref MemoryMarshal.GetArrayDataReference(values)), values.Length));

        /// <summary>
        /// <see cref="Link(ArrayOptimizer, Quad[])"/> for a tensor with a name within the current <see cref="Named{T}"/>
        /// scope; unnamed tensors are numbered within their scope
        /// </summary>
        public ArrayOptimizer Link(ArrayOptimizer master, Quad[] values, string name) => Link(master, () => values, name);

        public ArrayOptimizer Link(ArrayOptimizer master, Quad[,] values, string name) =>
            Link(master, () => MemoryMarshal.CreateSpan(ref Unsafe.As<byte, Quad>(ref MemoryMarshal.GetArrayDataReference(values)), values.Length), name);

        private readonly List<string> names = new List<string>();
        private readonly HashSet<string> used = new HashSet<string>(StringComparer.Ordinal);
        private readonly List<(string Name, int Count)> scopes = new List<(string, int)>();

        /// <summary>
        /// While enumerating, the name of every tensor in <see cref="Links"/>: the scopes it was linked in and its own
        /// name, joined by dots, such as "blocks.0.attention.query.weights"
        /// </summary>
        public IReadOnlyList<string> Names => names;

        /// <summary>
        /// Builds a part of a replica with its tensors named within <paramref name="name"/>; only an enumeration
        /// records the names
        /// </summary>
        public T Named<T>(string name, Func<T> build)
        {
            ArgumentNullException.ThrowIfNull(build);
            if (!enumerating) return build();

            scopes.Add((name, 0));
            try
            {
                return build();
            }
            finally
            {
                scopes.RemoveAt(scopes.Count - 1);
            }
        }

        private string NameOf(string name)
        {
            var parts = new List<string>(scopes.Count + 1);
            foreach (var (scope, _) in scopes) parts.Add(scope);
            if (name == null && scopes.Count > 0)
            {
                var (scope, count) = scopes[^1];
                scopes[^1] = (scope, count + 1);
                name = count.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }

            parts.Add(name ?? names.Count.ToString(System.Globalization.CultureInfo.InvariantCulture));
            string full = string.Join(".", parts);

            // a layer that links two tensors of the same name still gives every tensor its own
            string unique = full;
            for (int i = 1; !used.Add(unique); i++) unique = $"{full}.{i.ToString(System.Globalization.CultureInfo.InvariantCulture)}";
            return unique;
        }

        private ArrayOptimizer Link(ArrayOptimizer master, TensorValues values, string name = null)
        {
            if (enumerating)
            {
                names.Add(NameOf(name));
                links.Add((master, master, values));
                return master;
            }

            ArrayOptimizer collector = ArrayOptimizer.Collector(master);
            links.Add((master, collector, values));
            return collector;
        }

        /// <summary>
        /// State the layers keep per replica, by the index of the layer in the order the replica was built
        /// </summary>
        public List<object> LayerState { get; } = new List<object>();
    }

    /// <summary>
    /// Mini-batch training on several threads. The batch is split into chunks of a fixed size; every chunk runs on a
    /// replica of the network that shares its weights, computing its samples one after the other. The weights do not
    /// change during the batch; afterwards every tensor is updated once with the mean gradient, summed in chunk order.
    /// The result therefore does not depend on the number of threads. With <see cref="BatchOptions.AccumulateGradients"/>
    /// the collectors keep the gradients of the batch and no update happens; the next batch without it updates every
    /// tensor once with the mean gradient of all samples since the last update, as one batch of all of them would
    /// </summary>
    internal sealed class BatchTrainer<TReplica>
    {
        private readonly Func<ReplicaContext, TReplica> createReplica;
        private readonly List<(TReplica Replica, ReplicaContext Context)> replicas = new List<(TReplica, ReplicaContext)>();
        private readonly object padlock = new object();

        // gradient accumulation: the samples whose gradients the collectors hold without an update yet, the replicas
        // that hold them, and whether they are sums of a loss of whole batches (TrainOutputs) rather than means
        private int pendingSamples;
        private int pendingReplicas;
        private bool pendingSums;

        public BatchTrainer(Func<ReplicaContext, TReplica> createReplica)
        {
            this.createReplica = createReplica;
        }

        /// <param name="train">Trains the replica on sample i and returns its loss</param>
        public Quad Train(int samples, BatchOptions options, Func<TReplica, int, Quad> train)
        {
            options = Validate(samples, options);
            lock (padlock)
            {
                if (pendingSums) throw new InvalidOperationException("The accumulated gradients are sums of a batch loss; finish them with the same kind of step");

                var used = Prepare(samples, options);
                var losses = new Quad[samples];
                Run(used, samples, options, (replica, i) => losses[i] = train(replica, i));
                Complete(used, samples, options, sums: false);

                Quad total = 0;
                foreach (Quad loss in losses) total += loss;
                return total / samples;
            }
        }

        /// <summary>
        /// Training step on a loss of all outputs together. The samples are propagated on the replicas for their
        /// outputs, <paramref name="loss"/> gives the gradient with respect to every output, and every sample is
        /// propagated again and backpropagated with its gradient. The weights move by the sum of the gradients
        /// </summary>
        public Quad TrainOutputs(int samples, BatchOptions options, Func<TReplica, int, Quad[]> propagate, BatchLoss loss, Action<TReplica, int, Quad[]> backpropagate)
        {
            ArgumentNullException.ThrowIfNull(loss);
            options = Validate(samples, options);
            lock (padlock)
            {
                if (pendingSamples > 0 && !pendingSums) throw new InvalidOperationException("The accumulated gradients are means of samples; finish them with the same kind of step");

                var used = Prepare(samples, options);
                var outputs = new Quad[samples][];
                Run(used, samples, options, (replica, i) => outputs[i] = (Quad[])propagate(replica, i).Clone());
                foreach (var (_, context) in used)
                {
                    foreach (Action reset in context.Resetters) reset();
                }

                var gradients = new Quad[samples][];
                Quad value = loss(outputs, gradients);
                for (int i = 0; i < samples; i++)
                {
                    if (gradients[i] == null) throw new InvalidOperationException($"The loss gave no gradient for sample {i}");
                }

                Run(used, samples, options, (replica, i) =>
                {
                    propagate(replica, i);
                    backpropagate(replica, i, gradients[i]);
                });
                Complete(used, samples, options, sums: true);
                return value;
            }
        }

        private static BatchOptions Validate(int samples, BatchOptions options)
        {
            options ??= new BatchOptions();
            if (samples < 1) throw new ArgumentException("The batch needs at least one sample", nameof(samples));
            if (options.ChunkSize < 1) throw new ArgumentOutOfRangeException(nameof(options), options.ChunkSize, "The chunk size must be at least 1");
            if (options.MaxDegreeOfParallelism == 0 || options.MaxDegreeOfParallelism < -1)
                throw new ArgumentOutOfRangeException(nameof(options), options.MaxDegreeOfParallelism, "Must be -1 or at least 1");
            if (!(options.MaxGradientNorm >= 0) || float.IsInfinity(options.MaxGradientNorm))
                throw new ArgumentOutOfRangeException(nameof(options), options.MaxGradientNorm, "Must be 0 or a positive number");
            return options;
        }

        /// <summary>
        /// The end of a batch: its per-layer work, and the update with the gradients of all samples since the last one,
        /// unless the batch only accumulates its gradients
        /// </summary>
        private void Complete(List<(TReplica Replica, ReplicaContext Context)> used, int samples, BatchOptions options, bool sums)
        {
            int group = Math.Max(pendingReplicas, used.Count);
            if (options.AccumulateGradients)
            {
                pendingSamples += samples;
                pendingReplicas = group;
                pendingSums = sums;
                Finish(used);
                return;
            }

            int divisor = sums ? 1 : pendingSamples + samples;
            pendingSamples = 0;
            pendingReplicas = 0;
            pendingSums = false;
            Apply(replicas.Take(group).ToList(), divisor, options);
            Finish(used);
        }

        /// <summary>
        /// One replica per chunk, with nothing collected yet except the gradients accumulated for the next update
        /// </summary>
        private List<(TReplica Replica, ReplicaContext Context)> Prepare(int samples, BatchOptions options)
        {
            int chunks = (samples + options.ChunkSize - 1) / options.ChunkSize;
            while (replicas.Count < chunks)
            {
                var context = new ReplicaContext(replicas.Count);
                replicas.Add((createReplica(context), context));
            }

            var used = replicas.Take(chunks).ToList();
            foreach (var (_, context) in used.Skip(pendingReplicas))
            {
                foreach (var link in context.Links) link.Collector.ClearCollected();
            }

            return used;
        }

        /// <summary>
        /// Every chunk on its own replica, its samples one after the other
        /// </summary>
        private static void Run(List<(TReplica Replica, ReplicaContext Context)> used, int samples, BatchOptions options, Action<TReplica, int> work)
        {
            Parallel.For(0, used.Count, new ParallelOptions { MaxDegreeOfParallelism = options.MaxDegreeOfParallelism }, c =>
            {
                int end = Math.Min(samples, (c + 1) * options.ChunkSize);
                for (int i = c * options.ChunkSize; i < end; i++) work(used[c].Replica, i);
            });
        }

        /// <summary>
        /// Updates every tensor once with the collected gradients, added up in chunk order and divided by
        /// <paramref name="divisor"/>, clipped as a whole
        /// </summary>
        private static void Apply(List<(TReplica Replica, ReplicaContext Context)> used, int divisor, BatchOptions options)
        {
            IReadOnlyList<ReplicaContext> contexts = used.Select(x => x.Context).ToList();

            // clipping by the norm of the mean gradient of every tensor together
            float scale = 1;
            if (options.MaxGradientNorm > 0)
            {
                double squared = 0;
                for (int k = 0; k < contexts[0].Links.Count; k++)
                {
                    // frozen tensors take no step, so their gradients do not count
                    if (contexts[0].Links[k].Master.Frozen) continue;
                    squared += ArrayOptimizer.SquaredAverageNorm(contexts.Select(x => x.Links[k].Collector).ToList(), divisor);
                }

                double norm = Math.Sqrt(squared);
                if (norm > options.MaxGradientNorm) scale = (float)(options.MaxGradientNorm / norm);
            }

            for (int k = 0; k < contexts[0].Links.Count; k++)
            {
                var (master, _, values) = contexts[0].Links[k];
                master.ApplyAverage(values(), contexts.Select(x => x.Links[k].Collector).ToList(), divisor, scale);
            }
        }

        /// <summary>
        /// The per-layer work at the end of every batch, such as the running averages of batch normalization
        /// </summary>
        private static void Finish(List<(TReplica Replica, ReplicaContext Context)> used)
        {
            IReadOnlyList<ReplicaContext> contexts = used.Select(x => x.Context).ToList();
            foreach (var finish in contexts[0].Finishers) finish(contexts);
        }
    }
}
