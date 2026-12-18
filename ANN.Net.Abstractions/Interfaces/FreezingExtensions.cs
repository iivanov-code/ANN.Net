using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Freezing and unfreezing the tensors of a network for fine-tuning. A name matches a tensor when it is the
    /// tensor's name or a prefix of it ending at a dot ("blocks.1" matches "blocks.1.attention.query.weights"); a "*"
    /// stands for one whole segment ("blocks.*.attention" matches the attention of every block). The methods taking
    /// names throw when a name matches no tensor, so a typo does not go unnoticed
    /// </summary>
    public static class FreezingExtensions
    {
        /// <summary>
        /// Freezes every tensor matching one of <paramref name="names"/>; returns how many tensors matched
        /// </summary>
        public static int Freeze(this IFreezableNetwork network, params string[] names) => Set(network, names, trainable: false);

        /// <summary>
        /// Makes every tensor matching one of <paramref name="names"/> trainable again; returns how many tensors matched
        /// </summary>
        public static int Unfreeze(this IFreezableNetwork network, params string[] names) => Set(network, names, trainable: true);

        /// <summary>
        /// Freezes every tensor of layer (or transformer block) <paramref name="layer"/>; see <see cref="INetworkTensor.Layer"/>
        /// </summary>
        public static int Freeze(this IFreezableNetwork network, int layer) => SetLayer(network, layer, trainable: false);

        /// <summary>
        /// Makes every tensor of layer (or transformer block) <paramref name="layer"/> trainable again
        /// </summary>
        public static int Unfreeze(this IFreezableNetwork network, int layer) => SetLayer(network, layer, trainable: true);

        public static void FreezeAll(this IFreezableNetwork network)
        {
            foreach (INetworkTensor tensor in Checked(network).Tensors) tensor.Trainable = false;
        }

        public static void UnfreezeAll(this IFreezableNetwork network)
        {
            foreach (INetworkTensor tensor in Checked(network).Tensors) tensor.Trainable = true;
        }

        /// <summary>
        /// Freezes every tensor except those matching <paramref name="names"/>, which become trainable; for example
        /// <c>FreezeAllExcept("head")</c> trains only the output projection of a transformer
        /// </summary>
        public static void FreezeAllExcept(this IFreezableNetwork network, params string[] names)
        {
            ArgumentNullException.ThrowIfNull(names);
            IReadOnlyList<INetworkTensor> tensors = Checked(network).Tensors;
            var matched = new bool[names.Length];
            foreach (INetworkTensor tensor in tensors)
            {
                bool keep = false;
                for (int n = 0; n < names.Length; n++)
                {
                    if (!Matches(tensor.Name, names[n])) continue;
                    matched[n] = true;
                    keep = true;
                }

                tensor.Trainable = keep;
            }

            ThrowUnmatched(names, matched);
        }

        /// <summary>
        /// Freezes the input end of the network: the tensors of layers (blocks) 0 to <paramref name="count"/> - 1 and the
        /// tensors without a layer that come before the first layer, such as the embeddings of a transformer. The other
        /// tensors keep their state
        /// </summary>
        public static void FreezeFirst(this IFreezableNetwork network, int count)
        {
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count), count, "Must not be negative");

            bool layerSeen = false;
            foreach (INetworkTensor tensor in Checked(network).Tensors)
            {
                layerSeen |= tensor.Layer.HasValue;
                if (tensor.Layer < count || (!tensor.Layer.HasValue && !layerSeen && count > 0)) tensor.Trainable = false;
            }
        }

        /// <summary>
        /// Freezes everything except the last <paramref name="count"/> layers (blocks) and the tensors after them, such
        /// as the final normalization and output head of a transformer; with 0 only the tensors after the last layer
        /// stay trainable. The usual setting for fine-tuning a pretrained network is <c>FreezeAllExceptLast(1)</c> on a
        /// network whose last layer is its head
        /// </summary>
        public static void FreezeAllExceptLast(this IFreezableNetwork network, int count)
        {
            if (count < 0) throw new ArgumentOutOfRangeException(nameof(count), count, "Must not be negative");

            IReadOnlyList<INetworkTensor> tensors = Checked(network).Tensors;
            int layers = tensors.Max(x => x.Layer ?? -1) + 1;
            if (layers == 0) throw new InvalidOperationException("The network has no numbered layers; freeze its tensors by name");

            int first = Math.Max(0, layers - count);
            // the tensors without a layer from the first trainable layer on (from after the last layer for 0) train too
            int start = 0;
            for (int i = 0; i < tensors.Count; i++)
            {
                if (count == 0 && tensors[i].Layer.HasValue) start = i + 1;
            }

            if (count > 0)
            {
                start = 0;
                while (!(tensors[start].Layer >= first)) start++;
            }

            for (int i = 0; i < tensors.Count; i++)
            {
                tensors[i].Trainable = tensors[i].Layer.HasValue ? count > 0 && tensors[i].Layer >= first : i >= start;
            }
        }

        /// <summary>
        /// Number of values that training changes: the lengths of the trainable tensors
        /// </summary>
        public static long TrainableParameterCount(this IFreezableNetwork network) =>
            Checked(network).Tensors.Where(x => x.Trainable).Sum(x => (long)x.Length);

        /// <summary>
        /// Names of the frozen tensors
        /// </summary>
        public static IReadOnlyList<string> FrozenTensorNames(this IFreezableNetwork network) =>
            Checked(network).Tensors.Where(x => !x.Trainable).Select(x => x.Name).ToList();

        /// <summary>
        /// Whether <paramref name="name"/> matches the tensor named <paramref name="tensorName"/>: the same segments, or
        /// its first segments, with "*" standing for any one segment
        /// </summary>
        public static bool Matches(string tensorName, string name)
        {
            ArgumentNullException.ThrowIfNull(tensorName);
            if (string.IsNullOrEmpty(name)) throw new ArgumentException("A name must not be empty", nameof(name));

            string[] segments = tensorName.Split('.');
            string[] pattern = name.Split('.');
            if (pattern.Length > segments.Length) return false;

            for (int i = 0; i < pattern.Length; i++)
            {
                if (pattern[i] != "*" && !string.Equals(pattern[i], segments[i], StringComparison.Ordinal)) return false;
            }

            return true;
        }

        private static int Set(IFreezableNetwork network, string[] names, bool trainable)
        {
            ArgumentNullException.ThrowIfNull(names);
            if (names.Length == 0) throw new ArgumentException("Name at least one tensor or layer", nameof(names));

            var matched = new bool[names.Length];
            int count = 0;
            foreach (INetworkTensor tensor in Checked(network).Tensors)
            {
                bool match = false;
                for (int n = 0; n < names.Length; n++)
                {
                    if (!Matches(tensor.Name, names[n])) continue;
                    matched[n] = true;
                    match = true;
                }

                if (!match) continue;
                tensor.Trainable = trainable;
                count++;
            }

            ThrowUnmatched(names, matched);
            return count;
        }

        private static int SetLayer(IFreezableNetwork network, int layer, bool trainable)
        {
            if (layer < 0) throw new ArgumentOutOfRangeException(nameof(layer), layer, "Must not be negative");

            int count = 0;
            foreach (INetworkTensor tensor in Checked(network).Tensors.Where(x => x.Layer == layer))
            {
                tensor.Trainable = trainable;
                count++;
            }

            if (count == 0) throw new ArgumentOutOfRangeException(nameof(layer), layer, "The network has no layer with trainable tensors at this index");
            return count;
        }

        private static void ThrowUnmatched(string[] names, bool[] matched)
        {
            int missing = Array.IndexOf(matched, false);
            if (missing >= 0) throw new ArgumentException($"No tensor of the network matches \"{names[missing]}\"", nameof(names));
        }

        private static IFreezableNetwork Checked(IFreezableNetwork network) => network ?? throw new ArgumentNullException(nameof(network));
    }
}
