using System;
using System.Collections.Generic;
using System.IO;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Convolutional;

namespace ANN.Net.Compact
{
    /// <summary>
    /// Skip connections: operation 21 keeps the values in a slot, operation 22 merges a slot into the values. Only the
    /// operations of the network itself, not those inside blocks, may keep and merge values; <see cref="Run"/> keeps the
    /// slots of every propagation apart
    /// </summary>
    internal sealed partial class CompactConvolutionalNetwork
    {
        /// <summary>
        /// The number of slots the operations fill
        /// </summary>
        private static int Slots(IEnumerable<IOperation> operations)
        {
            int count = 0;
            foreach (IOperation operation in operations)
            {
                if (operation is SkipSave save) count = Math.Max(count, save.Slot + 1);
            }

            return count;
        }

        /// <summary>
        /// Checks while the operations of the network are read that every merge reads a slot an operation before filled
        /// with values of its size
        /// </summary>
        private static void CheckSlots(IOperation operation, Dictionary<int, int> slots)
        {
            if (operation is SkipSave save)
            {
                CompactIO.Require(!slots.ContainsKey(save.Slot), $"Slot {save.Slot} is filled twice");
                slots[save.Slot] = save.InputSize;
            }
            else if (operation is SkipMerge merge)
            {
                CompactIO.Require(slots.TryGetValue(merge.Slot, out int size) && size == merge.SkipSize, $"The merge of slot {merge.Slot} reads values no operation before kept");
            }
        }

        /// <summary>
        /// Operation 21: keeps the values in a slot and passes them on unchanged
        /// </summary>
        private sealed class SkipSave : IOperation
        {
            public SkipSave(int slot, int size)
            {
                Slot = slot;
                InputSize = size;
            }

            public int Slot { get; }

            public int InputSize { get; }

            public int OutputSize => InputSize;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)21);
                writer.Write(Slot);
                writer.Write(InputSize);
            }

            public static SkipSave Read(BinaryReader reader, int depth)
            {
                int slot = reader.ReadInt32(), size = reader.ReadInt32();
                CompactIO.Require(depth == 0 && slot >= 0 && slot < 10_000 && size > 0, "Invalid saved values");
                return new SkipSave(slot, size);
            }

            public long ParameterCount => 0;

            public long SizeInBytes => 0;

            public int Count => 1;

            public float[] Run(float[] input, bool parallel) => throw new InvalidOperationException("The network keeps the values of its slots");
        }

        /// <summary>
        /// Operation 22: concatenates or adds the values of a slot, fitted to the current positions, then the activation
        /// </summary>
        private sealed class SkipMerge : IOperation
        {
            private readonly SkipMergeLayer layer;
            private readonly CompactActivation activation;

            public SkipMerge(SkipMergeLayer layer)
            {
                this.layer = layer;
                activation = Function(layer.ActivationType);
            }

            public int Slot => layer.Slot;

            public int SkipSize => layer.SkipShape.Size;

            public int InputSize => layer.InputShape.Size;

            public int OutputSize => layer.OutputShape.Size;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)22);
                WriteVolume(writer, layer.InputShape);
                WriteVolume(writer, layer.SkipShape);
                writer.Write(layer.Slot);
                writer.Write(layer.Concatenate);
                writer.Write(layer.SkipFirst);
                writer.Write((int)layer.Alignment);
                writer.Write(layer.FirstChannel);
                writer.Write(layer.Channels);
                writer.Write((int)layer.ActivationType);
            }

            public static SkipMerge Read(BinaryReader reader, int depth)
            {
                Shape input = ReadVolume(reader), skip = ReadVolume(reader);
                int slot = reader.ReadInt32();
                bool concatenate = reader.ReadBoolean(), skipFirst = reader.ReadBoolean();
                var alignment = (SkipAlignment)reader.ReadInt32();
                int first = reader.ReadInt32(), channels = reader.ReadInt32();
                ActivationTypes activation = reader.ReadActivation();
                CompactIO.Require(depth == 0 && slot >= 0 && slot < 10_000 && Enum.IsDefined(alignment) && first >= 0 && channels > 0
                                  && (long)(input.Channels + channels) * input.Positions <= int.MaxValue, "Invalid skip merge");
                try
                {
                    return new SkipMerge(new SkipMergeLayer(input, skip, slot, null, concatenate, skipFirst, alignment, first, channels, activation));
                }
                catch (ArgumentException exception)
                {
                    throw new InvalidDataException($"Invalid skip merge: {exception.Message}", exception);
                }
            }

            public long ParameterCount => 0;

            public long SizeInBytes => 0;

            public int Count => 1;

            public float[] Run(float[] input, bool parallel) => throw new InvalidOperationException("The network passes the values of the slot to the merge");

            public float[] Merge(float[] input, float[] skip)
            {
                float[] output = layer.Run(input, skip);
                Activate(activation, output);
                return output;
            }
        }
    }
}
