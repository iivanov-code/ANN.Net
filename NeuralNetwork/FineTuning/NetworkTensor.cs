using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Optimizers;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// A trainable tensor of a network with its name; freezing it freezes its optimizer
    /// </summary>
    internal sealed class NetworkTensor : INetworkTensor
    {
        public NetworkTensor(string name, ArrayOptimizer optimizer, TensorValues values)
        {
            Name = name ?? throw new ArgumentNullException(nameof(name));
            Optimizer = optimizer ?? throw new ArgumentNullException(nameof(optimizer));
            Values = values ?? throw new ArgumentNullException(nameof(values));
            Layer = LayerOf(name);
        }

        public string Name { get; }

        public int Length => Optimizer.Length;

        public bool Trainable
        {
            get => !Optimizer.Frozen;
            set => Optimizer.Frozen = !value;
        }

        public int? Layer { get; }

        public ArrayOptimizer Optimizer { get; }

        public TensorValues Values { get; }

        /// <summary>
        /// The number after the first "layers" or "blocks" segment of <paramref name="name"/>, or null
        /// </summary>
        public static int? LayerOf(string name)
        {
            string[] segments = name.Split('.');
            for (int i = 1; i < segments.Length; i++)
            {
                if (segments[i - 1] is "layers" or "blocks" && int.TryParse(segments[i], NumberStyles.None, CultureInfo.InvariantCulture, out int layer)) return layer;
            }

            return null;
        }

        /// <summary>
        /// The tensors an enumeration listed, with the names it recorded
        /// </summary>
        public static List<INetworkTensor> From(ReplicaContext context) =>
            context.Links.Select((x, i) => (INetworkTensor)new NetworkTensor(context.Names[i], x.Master, x.Values)).ToList();

        /// <summary>
        /// The tensors of a part built by <paramref name="replicate"/>, named within <paramref name="scope"/>
        /// </summary>
        public static List<INetworkTensor> Of(string scope, Action<ReplicaContext> replicate)
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            context.Named(scope, () =>
            {
                replicate(context);
                return true;
            });
            return From(context);
        }

        /// <summary>
        /// The tensors of a network inside another one, their names starting with <paramref name="prefix"/>; empty for a
        /// network that cannot freeze its tensors
        /// </summary>
        public static IEnumerable<INetworkTensor> Prefixed(string prefix, object network) =>
            network is IFreezableNetwork freezable ? freezable.Tensors.Select(x => (INetworkTensor)new PrefixedTensor(prefix + "." + x.Name, x)) : Enumerable.Empty<INetworkTensor>();

        /// <summary>
        /// The tensor itself behind a <see cref="Prefixed"/> one
        /// </summary>
        public static NetworkTensor Unwrap(INetworkTensor tensor) => tensor switch
        {
            NetworkTensor own => own,
            PrefixedTensor prefixed => Unwrap(prefixed.Inner),
            _ => throw new NotSupportedException($"The tensor {tensor?.Name} is not a tensor of this library")
        };

        /// <summary>
        /// Makes exactly the tensors named in <paramref name="frozen"/> frozen and every other one trainable
        /// </summary>
        public static void RestoreFrozen(IFreezableNetwork network, IReadOnlyCollection<string> frozen)
        {
            if (frozen == null) return;

            var names = new HashSet<string>(frozen, StringComparer.Ordinal);
            int found = 0;
            foreach (INetworkTensor tensor in network.Tensors)
            {
                bool freeze = names.Contains(tensor.Name);
                if (freeze) found++;
                tensor.Trainable = !freeze;
            }

            if (found != names.Count) throw new System.IO.InvalidDataException("The file freezes tensors the network does not have");
        }

        /// <summary>
        /// Names of the frozen tensors, or null when none is frozen
        /// </summary>
        public static List<string> FrozenNames(IFreezableNetwork network)
        {
            List<string> names = network.Tensors.Where(x => !x.Trainable).Select(x => x.Name).ToList();
            return names.Count == 0 ? null : names;
        }

        private sealed class PrefixedTensor : INetworkTensor
        {
            public PrefixedTensor(string name, INetworkTensor inner)
            {
                Name = name;
                Inner = inner;
                Layer = LayerOf(name);
            }

            public string Name { get; }

            public INetworkTensor Inner { get; }

            public int Length => Inner.Length;

            public bool Trainable
            {
                get => Inner.Trainable;
                set => Inner.Trainable = value;
            }

            public int? Layer { get; }
        }
    }
}
