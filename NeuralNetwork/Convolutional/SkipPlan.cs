using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// The values a convolutional network keeps for its skip merges: every name has a slot, filled by the input or by the
    /// output of one layer while the network propagates, and read by the <see cref="SkipMergeLayer"/> layers after it
    /// </summary>
    [Serializable]
    internal sealed class SkipPlan
    {
        public static readonly SkipPlan None = new SkipPlan(Array.Empty<string>(), -1, Array.Empty<int>());

        private readonly int[] layerSlots;

        public SkipPlan(IReadOnlyList<string> names, int inputSlot, int[] layerSlots)
        {
            Names = names;
            InputSlot = inputSlot;
            this.layerSlots = layerSlots;
        }

        /// <summary>
        /// The name of every slot
        /// </summary>
        public IReadOnlyList<string> Names { get; }

        public int SlotCount => Names.Count;

        /// <summary>
        /// The slot of the input of the network, or -1
        /// </summary>
        public int InputSlot { get; }

        public string InputName => InputSlot < 0 ? null : Names[InputSlot];

        /// <summary>
        /// The slot the output of layer <paramref name="layer"/> fills, or -1
        /// </summary>
        public int SlotOf(int layer) => layer < layerSlots.Length ? layerSlots[layer] : -1;

        /// <summary>
        /// The name the output of layer <paramref name="layer"/> is saved as, or null
        /// </summary>
        public string NameOf(int layer) => SlotOf(layer) is int slot and >= 0 ? Names[slot] : null;

        /// <summary>
        /// The slot of every layer, -1 for layers that keep nothing
        /// </summary>
        public IReadOnlyList<int> LayerSlots => layerSlots;

        /// <summary>
        /// Builds the plan while the layers are built: <see cref="Save"/> after every layer that keeps its output
        /// </summary>
        internal sealed class Builder
        {
            private readonly List<string> names = new List<string>();
            private readonly Dictionary<string, (int Slot, Shape Shape)> saved = new Dictionary<string, (int Slot, Shape Shape)>(StringComparer.Ordinal);
            private readonly List<int> slots = new List<int>();
            private int inputSlot = -1;

            /// <summary>
            /// Keeps the input, or with <paramref name="layer"/> the output of that layer, under <paramref name="name"/>
            /// (nothing for null)
            /// </summary>
            public void Save(string name, Shape shape, int? layer, string parameter)
            {
                if (layer.HasValue)
                {
                    while (slots.Count <= layer.Value) slots.Add(-1);
                }

                if (name == null) return;
                if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("A name of saved values must not be empty", parameter);
                if (saved.ContainsKey(name)) throw new ArgumentException($"Two layers save their values as {name}; every name must be unique", parameter);

                int slot = names.Count;
                names.Add(name);
                saved[name] = (slot, shape);
                if (layer.HasValue) slots[layer.Value] = slot;
                else inputSlot = slot;
            }

            /// <summary>
            /// The slot and shape of the values saved as <paramref name="name"/> before
            /// </summary>
            public (int Slot, Shape Shape) Find(string name, string parameter)
            {
                if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("A skip merge needs the name of the saved values it reads in From", parameter);
                if (!saved.TryGetValue(name, out (int Slot, Shape Shape) found))
                    throw new ArgumentException($"No layer before the skip merge saves its values as {name} (SaveAs, or SaveInputAs for the input)", parameter);
                return found;
            }

            public SkipPlan Build(int layers)
            {
                while (slots.Count < layers) slots.Add(-1);
                return names.Count == 0 ? None : new SkipPlan(names.ToList(), inputSlot, slots.ToArray());
            }
        }
    }
}
