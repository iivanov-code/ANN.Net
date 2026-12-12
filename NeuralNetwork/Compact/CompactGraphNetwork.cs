using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Compact
{
    /// <summary>
    /// Runs a <see cref="GraphPlan"/>: one row of columns per sample, filled level by level
    /// </summary>
    internal sealed class CompactGraphNetwork : ICompactNetwork, ICompactPartialInputNetwork
    {
        /// <summary>
        /// Samples computed together; their columns stay in the cache while every weight row is applied to all of them
        /// </summary>
        private const int BlockSize = 32;

        [ThreadStatic]
        private static float[] buffer;

        private readonly int inputCount;
        private readonly float[] inputMinimum, inputRange;
        private readonly InputGroup[] inputGroups;
        private readonly Group[] groups;
        private readonly int width;
        private readonly int[] outputColumns;
        // 0: none, 1: divided by the sum, 2: exponential soft-max; old files wrote a bool for the first two
        private readonly byte softMax;
        private readonly int gatherLength;

        public CompactGraphNetwork(GraphPlan plan, CompactOptions options = null)
        {
            options ??= new CompactOptions();
            Precision = options.Precision;

            float threshold = options.Threshold(GraphPruner.Weights(plan));
            if (threshold > 0) plan = GraphPruner.Prune(plan, threshold);

            inputCount = plan.InputCount;
            inputMinimum = plan.InputMinimum;
            inputRange = plan.InputRange;
            inputGroups = plan.InputGroups.Select(g => new InputGroup(g.Positions, CompactActivation.Of(g.Activation))).ToArray();
            groups = plan.Levels.SelectMany(level => level).Select(g => new Group(g, options.Precision)).ToArray();
            width = plan.Width;
            outputColumns = plan.OutputColumns;
            softMax = (byte)(plan.Exponential ? 2 : plan.DivideBySum ? 1 : 0);
            gatherLength = Math.Max(inputCount, groups.Select(g => g.Sources.Length).DefaultIfEmpty(0).Max());
            (ParameterCount, SizeInBytes) = Sizes();
        }

        private CompactGraphNetwork(WeightPrecision precision, int inputCount, float[] inputMinimum, float[] inputRange, InputGroup[] inputGroups,
                                    Group[] groups, int width, int[] outputColumns, byte softMax)
        {
            Precision = precision;
            this.inputCount = inputCount;
            this.inputMinimum = inputMinimum;
            this.inputRange = inputRange;
            this.inputGroups = inputGroups;
            this.groups = groups;
            this.width = width;
            this.outputColumns = outputColumns;
            this.softMax = softMax;
            gatherLength = Math.Max(inputCount, groups.Select(g => g.Sources.Length).DefaultIfEmpty(0).Max());
            (ParameterCount, SizeInBytes) = Sizes();
        }

        private (long Parameters, long Bytes) Sizes()
        {
            long parameters = groups.Sum(g => (g.Weights?.StoredValues ?? 0) + g.Bias.Length) + ((inputMinimum?.Length ?? 0) * 2);
            long bytes = groups.Sum(g => (g.Weights?.SizeInBytes ?? 0) + (4L * (g.Bias.Length + g.Sources.Length)))
                         + ((inputMinimum?.Length ?? 0) * 8L) + (4L * outputColumns.Length);
            return (parameters, bytes);
        }

        internal void Write(BinaryWriter writer)
        {
            writer.Write(inputCount);
            writer.WriteArray(inputMinimum);
            writer.WriteArray(inputRange);
            writer.Write(inputGroups.Length);
            foreach (InputGroup group in inputGroups)
            {
                writer.Write((int)group.Activation.Type);
                writer.WriteArray(group.Positions);
            }

            writer.Write(width);
            writer.Write(groups.Length);
            foreach (Group group in groups) group.Write(writer);
            writer.WriteArray(outputColumns);
            writer.Write(softMax);
        }

        /// <summary>
        /// Reads what <see cref="Write"/> wrote, checking everything an evaluation relies on
        /// </summary>
        internal static CompactGraphNetwork Read(BinaryReader reader, WeightPrecision precision)
        {
            int inputCount = reader.ReadInt32();
            CompactIO.Require(inputCount > 0, "The network has no inputs");

            float[] minimum = reader.ReadArray<float>(true), range = reader.ReadArray<float>(true);
            CompactIO.Require((minimum == null) == (range == null) && (minimum == null || (minimum.Length == inputCount && range.Length == inputCount)),
                              "Invalid input normalization");

            int inputGroupCount = reader.ReadInt32();
            CompactIO.Require(inputGroupCount >= 0 && inputGroupCount <= inputCount, "Invalid input groups");
            var inputGroups = new InputGroup[inputGroupCount];
            var seen = new bool[inputCount];
            for (int g = 0; g < inputGroupCount; g++)
            {
                ActivationTypes activation = reader.ReadActivation();
                int[] positions = reader.ReadArray<int>();
                foreach (int position in positions)
                {
                    CompactIO.Require(position >= 0 && position < inputCount && !seen[position], "Invalid input group position");
                    seen[position] = true;
                }

                inputGroups[g] = new InputGroup(positions, CompactActivation.Of(activation));
            }

            CompactIO.Require(inputGroupCount == 0 || Array.TrueForAll(seen, x => x), "The input groups do not cover every input");

            int width = reader.ReadInt32();
            int groupCount = reader.ReadInt32();
            CompactIO.Require(width >= inputCount && groupCount >= 0 && groupCount <= width, "Invalid columns");
            var groups = new Group[groupCount];
            int next = inputCount;
            for (int g = 0; g < groupCount; g++)
            {
                groups[g] = Group.Read(reader, precision);
                CompactIO.Require(groups[g].FirstColumn == next, "The neuron groups do not follow each other");
                next += groups[g].Bias.Length;
                CompactIO.Require(next <= width, "A neuron group lies outside the columns");
            }

            CompactIO.Require(next == width, "The neuron groups do not fill the columns");

            int[] outputColumns = reader.ReadArray<int>();
            CompactIO.Require(outputColumns.Length > 0 && Array.TrueForAll(outputColumns, c => c >= -1 && c < width), "Invalid output columns");
            byte softMax = reader.ReadByte();
            CompactIO.Require(softMax <= 2, "Invalid soft-max");

            return new CompactGraphNetwork(precision, inputCount, minimum, range, inputGroups, groups, width, outputColumns, softMax);
        }

        public int InputCount => inputCount;

        public int OutputCount => outputColumns.Length;

        public long ParameterCount { get; }

        public WeightPrecision Precision { get; }

        public long SizeInBytes { get; }

        public Quad[] Propagate(params Quad[] values)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {values.Length}", nameof(values));

            var inputs = new float[values.Length];
            for (int i = 0; i < inputs.Length; i++) inputs[i] = values[i];

            var outputs = new float[OutputCount];
            Propagate(inputs, outputs);
            return Array.ConvertAll(outputs, x => (Quad)x);
        }

        public void Propagate(ReadOnlySpan<float> inputs, Span<float> outputs)
        {
            if (inputs.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {inputs.Length}", nameof(inputs));
            if (outputs.Length < OutputCount)
                throw new ArgumentException($"Expected room for {OutputCount} outputs but found {outputs.Length}", nameof(outputs));

            Run(inputs, ReadOnlySpan<bool>.Empty, inputCount, outputs, OutputCount, 1);
        }

        public Quad[] PropagatePartial(Quad?[] values, IReadOnlyList<Quad> defaults = null)
        {
            (Quad[] resolved, bool[] silent) = PartialInputs.Resolve(values, defaults, InputCount);
            var inputs = new float[InputCount];
            var present = new bool[InputCount];
            for (int i = 0; i < inputs.Length; i++)
            {
                inputs[i] = resolved[i];
                present[i] = !silent[i];
            }

            var outputs = new float[OutputCount];
            Run(inputs, present, inputCount, outputs, OutputCount, 1);
            return Array.ConvertAll(outputs, x => (Quad)x);
        }

        public Quad[] PropagatePartial(IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null)
        {
            return PropagatePartial(PartialInputs.FromIndexes(values, InputCount), defaults);
        }

        public void PropagatePartial(ReadOnlySpan<float> inputs, ReadOnlySpan<bool> present, Span<float> outputs)
        {
            if (inputs.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {inputs.Length}", nameof(inputs));
            if (present.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} flags but found {present.Length}", nameof(present));
            if (outputs.Length < OutputCount)
                throw new ArgumentException($"Expected room for {OutputCount} outputs but found {outputs.Length}", nameof(outputs));

            Run(inputs, present, inputCount, outputs, OutputCount, 1);
        }

        public float[][] PropagateBatch(IReadOnlyList<float[]> inputs) => Batch(inputs, null);

        public float[][] PropagatePartialBatch(IReadOnlyList<float[]> inputs, IReadOnlyList<bool[]> present)
        {
            ArgumentNullException.ThrowIfNull(present);
            if (inputs != null && present.Count != inputs.Count) throw new ArgumentException("Every sample needs its flags", nameof(present));
            return Batch(inputs, present);
        }

        private float[][] Batch(IReadOnlyList<float[]> inputs, IReadOnlyList<bool[]> present)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            int count = inputs.Count;
            var results = new float[count][];
            int blocks = (count + BlockSize - 1) / BlockSize;

            void RunBlock(int block)
            {
                int first = block * BlockSize, size = Math.Min(BlockSize, count - first);
                var packed = new float[size * inputCount];
                bool[] flags = present == null ? null : new bool[size * inputCount];
                for (int b = 0; b < size; b++)
                {
                    float[] input = inputs[first + b] ?? throw new ArgumentException($"Sample {first + b} is null", nameof(inputs));
                    if (input.Length != inputCount)
                        throw new ArgumentException($"Sample {first + b} has {input.Length} values instead of {inputCount}", nameof(inputs));
                    input.CopyTo(packed, b * inputCount);

                    if (flags == null) continue;
                    bool[] sample = present[first + b];
                    if (sample?.Length != inputCount)
                        throw new ArgumentException($"Sample {first + b} needs {inputCount} flags", nameof(present));
                    sample.CopyTo(flags, b * inputCount);
                }

                var outputs = new float[size * OutputCount];
                Run(packed, flags, inputCount, outputs, OutputCount, size);
                for (int b = 0; b < size; b++) results[first + b] = outputs.AsSpan(b * OutputCount, OutputCount).ToArray();
            }

            if (blocks > 1) Parallel.For(0, blocks, RunBlock);
            else if (blocks == 1) RunBlock(0);

            return results;
        }

        /// <summary>
        /// <paramref name="count"/> samples, sample b reading its inputs from b * <paramref name="inputStride"/> and
        /// writing its outputs from b * <paramref name="outputStride"/>
        /// </summary>
        /// <param name="present">Whether each input of each sample (b * input count + i) has a value; empty when all have.
        /// A missing input's column is 0, without normalization or activation</param>
        private void Run(ReadOnlySpan<float> inputs, ReadOnlySpan<bool> present, int inputStride, Span<float> outputs, int outputStride, int count)
        {
            int needed = (width + gatherLength) * count;
            if (buffer == null || buffer.Length < needed) buffer = new float[needed];
            Span<float> columns = buffer.AsSpan(0, width * count);
            Span<float> work = buffer.AsSpan(width * count, gatherLength * count);

            for (int b = 0; b < count; b++)
            {
                ReadOnlySpan<float> input = inputs.Slice(b * inputStride, inputCount);
                Span<float> row = columns.Slice(b * width, width);
                Span<float> normalized = work.Slice(0, inputCount);
                for (int i = 0; i < inputCount; i++) normalized[i] = inputMinimum == null ? input[i] : (input[i] - inputMinimum[i]) / inputRange[i];

                ReadOnlySpan<bool> flags = present.IsEmpty ? present : present.Slice(b * inputCount, inputCount);
                if (inputGroups.Length == 0)
                {
                    normalized.CopyTo(row);
                    for (int i = 0; i < flags.Length; i++)
                    {
                        if (!flags[i]) row[i] = 0;
                    }

                    continue;
                }

                int column = 0;
                foreach (InputGroup group in inputGroups)
                {
                    foreach (int position in group.Positions)
                    {
                        row[column++] = !flags.IsEmpty && !flags[position] ? 0 : group.Activation.Apply(normalized[position]);
                    }
                }
            }

            foreach (Group group in groups) group.Run(columns, width, work, count);

            for (int b = 0; b < count; b++)
            {
                Span<float> row = columns.Slice(b * width, width);
                Span<float> output = outputs.Slice(b * outputStride, outputColumns.Length);
                for (int i = 0; i < output.Length; i++) output[i] = outputColumns[i] < 0 ? 0 : row[outputColumns[i]];

                if (softMax == 0) continue;

                if (softMax == 2)
                {
                    Quad[] exponential = new Quad[output.Length];
                    for (int i = 0; i < output.Length; i++) exponential[i] = output[i];
                    Transformers.TransformerUtils.SoftMax(exponential);
                    for (int i = 0; i < output.Length; i++) output[i] = exponential[i];
                    continue;
                }

                Quad total = 0;
                foreach (float value in output) total += value;
                for (int i = 0; i < output.Length; i++) output[i] = (Quad)output[i] / total;
            }
        }

        private sealed record InputGroup(int[] Positions, CompactActivation Activation);

        /// <summary>
        /// Neurons of one level with the same activation: they read <see cref="Sources"/> and write the columns from
        /// <see cref="FirstColumn"/> on
        /// </summary>
        private sealed class Group
        {
            private readonly CompactActivation activation;
            private readonly bool contiguous;

            public Group(GraphPlan.NeuronGroup group, WeightPrecision precision)
                : this(group.Sources, group.Bias, group.FirstColumn, group.Activation,
                       group.Sources.Length == 0 ? null : WeightMatrix.Create(group.Weights, group.Sources.Length, group.Count, precision, owned: true))
            {
            }

            private Group(int[] sources, float[] bias, int firstColumn, ActivationTypes activation, WeightMatrix weights)
            {
                Sources = sources;
                Bias = bias;
                FirstColumn = firstColumn;
                this.activation = CompactActivation.Of(activation);
                Weights = weights;
                contiguous = Sources.Select((c, i) => c - i).Distinct().Count() <= 1;
            }

            public void Write(BinaryWriter writer)
            {
                writer.WriteArray(Sources);
                writer.WriteArray(Bias);
                writer.Write(FirstColumn);
                writer.Write((int)activation.Type);
                writer.Write(Weights != null);
                Weights?.Write(writer);
            }

            public static Group Read(BinaryReader reader, WeightPrecision precision)
            {
                int[] sources = reader.ReadArray<int>();
                float[] bias = reader.ReadArray<float>();
                int firstColumn = reader.ReadInt32();
                ActivationTypes activation = reader.ReadActivation();
                WeightMatrix weights = reader.ReadBoolean() ? WeightMatrix.Read(reader) : null;

                CompactIO.Require(bias.Length > 0, "A neuron group without neurons");
                CompactIO.Require(Array.TrueForAll(sources, c => c >= 0 && c < firstColumn), "A neuron group reads a column that is not computed before it");
                CompactIO.Require(weights == null ? sources.Length == 0 : weights.Rows == sources.Length && weights.Columns == bias.Length && weights.Precision == precision,
                                  "The weights of a neuron group do not match its sources and neurons");
                return new Group(sources, bias, firstColumn, activation, weights);
            }

            public int[] Sources { get; }

            public float[] Bias { get; }

            public int FirstColumn { get; }

            public WeightMatrix Weights { get; }

            public void Run(Span<float> columns, int width, Span<float> work, int count)
            {
                for (int b = 0; b < count; b++) Bias.CopyTo(columns.Slice((b * width) + FirstColumn, Bias.Length));

                if (Weights != null)
                {
                    Span<float> sums = columns.Slice(FirstColumn);
                    if (contiguous)
                    {
                        Weights.MultiplyAddBatch(columns.Slice(Sources[0]), width, sums, width, count);
                    }
                    else
                    {
                        int length = Sources.Length;
                        for (int b = 0; b < count; b++)
                        {
                            Span<float> row = columns.Slice(b * width, width);
                            Span<float> gathered = work.Slice(b * length, length);
                            for (int s = 0; s < length; s++) gathered[s] = row[Sources[s]];
                        }

                        Weights.MultiplyAddBatch(work, length, sums, width, count);
                    }
                }

                for (int b = 0; b < count; b++) activation.Apply(columns.Slice((b * width) + FirstColumn, Bias.Length));
            }
        }
    }
}
