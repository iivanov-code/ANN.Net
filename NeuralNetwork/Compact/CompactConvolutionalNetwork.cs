using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Convolutional;
using ANN.Net.Transformers;
using ANN.Net.Utils;

namespace ANN.Net.Compact
{
    /// <summary>
    /// Inference copy of a convolutional network as plain array operations. Batch normalization uses the running
    /// averages, and a batch normalization that directly follows a convolution without activation is folded into the
    /// convolution's weights and bias, so it disappears
    /// </summary>
    internal sealed partial class CompactConvolutionalNetwork : ICompactNetwork
    {
        private readonly IOperation[] operations;
        private readonly bool softMax;
        private readonly int slots;

        public CompactConvolutionalNetwork(ConvolutionalNetwork network, CompactOptions options = null)
        {
            options ??= new CompactOptions();
            Precision = options.Precision;
            operations = Compile(network.Layers, options, network.Skips).ToArray();
            slots = Slots(operations);

            // weights are pruned and stored once the threshold over all of them is known
            float threshold = options.Threshold(operations.SelectMany(x => x.Weights));
            foreach (IOperation operation in operations) operation.Seal(threshold, options.Precision);

            softMax = network.OutputApplySoftMax;
            InputCount = network.InputSize;
            OutputCount = network.OutputDimension;
            ParameterCount = operations.Sum(x => x.ParameterCount);
            SizeInBytes = operations.Sum(x => x.SizeInBytes);
        }

        private CompactConvolutionalNetwork(IOperation[] operations, bool softMax, int inputCount, int outputCount, WeightPrecision precision)
        {
            this.operations = operations;
            this.softMax = softMax;
            slots = Slots(operations);
            InputCount = inputCount;
            OutputCount = outputCount;
            Precision = precision;
            ParameterCount = operations.Sum(x => x.ParameterCount);
            SizeInBytes = operations.Sum(x => x.SizeInBytes);
        }

        internal void Write(BinaryWriter writer)
        {
            writer.Write(InputCount);
            writer.Write(OutputCount);
            writer.Write(softMax);
            WriteOperations(writer, operations);
        }

        /// <summary>
        /// Reads what <see cref="Write"/> wrote, checking that every operation fits the one before it
        /// </summary>
        internal static CompactConvolutionalNetwork Read(BinaryReader reader, WeightPrecision precision)
        {
            int inputCount = reader.ReadInt32(), outputCount = reader.ReadInt32();
            bool softMax = reader.ReadBoolean();
            CompactIO.Require(inputCount > 0 && outputCount > 0, "Invalid input or output size");

            IOperation[] operations = ReadOperations(reader, precision, inputCount, 0);
            CompactIO.Require(operations.Length > 0 && operations[^1].OutputSize == outputCount, "The operations do not end with the outputs");
            return new CompactConvolutionalNetwork(operations, softMax, inputCount, outputCount, precision);
        }

        private static void WriteOperations(BinaryWriter writer, IReadOnlyList<IOperation> operations)
        {
            writer.Write(operations.Count);
            foreach (IOperation operation in operations) operation.Write(writer);
        }

        private static IOperation[] ReadOperations(BinaryReader reader, WeightPrecision precision, int inputSize, int depth)
        {
            CompactIO.Require(depth < 16, "Residual blocks nested too deeply");
            int count = reader.ReadInt32();
            CompactIO.Require(count >= 0 && count <= 10_000, "Invalid number of operations");

            var operations = new IOperation[count];
            var slots = new Dictionary<int, int>();
            for (int i = 0; i < count; i++)
            {
                operations[i] = ReadOperation(reader, precision, inputSize, depth);
                CompactIO.Require(operations[i].InputSize == inputSize, $"Operation {i} takes {operations[i].InputSize} values but gets {inputSize}");
                CheckSlots(operations[i], slots);
                inputSize = operations[i].OutputSize;
            }

            return operations;
        }

        /// <summary>
        /// One operation, which <paramref name="inputSize"/> values go into
        /// </summary>
        private static IOperation ReadOperation(BinaryReader reader, WeightPrecision precision, int inputSize, int depth)
        {
            byte kind = reader.ReadByte();
            return kind switch
            {
                1 => Convolution.Read(reader, precision, general: false),
                2 => ScaleShift.Read(reader),
                3 => Pooling.Read(reader, general: false),
                4 => GlobalAverage.Read(reader),
                5 => Residual.Read(reader, precision, inputSize, depth),
                6 => Dense.Read(reader, precision),
                7 => TransposedConvolution.Read(reader, precision),
                8 => Convolution.Read(reader, precision, general: true),
                9 => Pooling.Read(reader, general: true),
                10 => Upsampling.Read(reader),
                11 => Convolution.ReadVolumetric(reader, precision),
                12 => TransposedConvolution.ReadVolumetric(reader, precision),
                13 => Pooling.ReadVolumetric(reader),
                14 => Upsampling.ReadVolumetric(reader),
                15 => GlobalAverage.ReadVolumetric(reader),
                21 => SkipSave.Read(reader, depth),
                22 => SkipMerge.Read(reader, depth),
                _ => ReadBlock(kind, reader, precision, depth)
            };
        }

        private static Shape ReadShape(BinaryReader reader)
        {
            var shape = new Shape(reader.ReadInt32(), reader.ReadInt32(), reader.ReadInt32());
            CompactIO.Require(shape.Channels > 0 && shape.Height > 0 && shape.Width > 0 && (long)shape.Channels * shape.Height * shape.Width <= int.MaxValue,
                              $"Invalid shape {shape}");
            return shape;
        }

        private static void WriteShape(BinaryWriter writer, Shape shape)
        {
            writer.Write(shape.Channels);
            writer.Write(shape.Height);
            writer.Write(shape.Width);
        }

        /// <summary>
        /// A shape with its depth, for the operations of 3-D layers
        /// </summary>
        private static Shape ReadVolume(BinaryReader reader)
        {
            int channels = reader.ReadInt32(), depth = reader.ReadInt32();
            Shape plane = ReadPlane(reader, channels);
            var shape = new Shape(channels, depth, plane.Height, plane.Width);
            CompactIO.Require(depth > 0 && (long)shape.Channels * depth * shape.Height * shape.Width <= int.MaxValue, $"Invalid shape {shape}");
            return shape;
        }

        private static Shape ReadPlane(BinaryReader reader, int channels)
        {
            var shape = new Shape(channels, reader.ReadInt32(), reader.ReadInt32());
            CompactIO.Require(shape.Channels > 0 && shape.Height > 0 && shape.Width > 0, $"Invalid shape {shape}");
            return shape;
        }

        private static void WriteVolume(BinaryWriter writer, Shape shape)
        {
            writer.Write(shape.Channels);
            writer.Write(shape.Depth);
            writer.Write(shape.Height);
            writer.Write(shape.Width);
        }

        private static Triple ReadTriple(BinaryReader reader) => new Triple(reader.ReadInt32(), reader.ReadInt32(), reader.ReadInt32());

        private static void WriteTriple(BinaryWriter writer, Triple value)
        {
            writer.Write(value.Depth);
            writer.Write(value.Height);
            writer.Write(value.Width);
        }

        public int InputCount { get; }

        public int OutputCount { get; }

        public long ParameterCount { get; }

        public WeightPrecision Precision { get; }

        public long SizeInBytes { get; }

        /// <summary>
        /// Operations in order; batch normalizations folded into convolutions are gone
        /// </summary>
        internal int OperationCount => operations.Sum(x => x.Count);

        public Quad[] Propagate(params Quad[] values)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {values.Length}", nameof(values));

            return Array.ConvertAll(Run(Array.ConvertAll(values, x => (float)x), parallel: true), x => (Quad)x);
        }

        public void Propagate(ReadOnlySpan<float> inputs, Span<float> outputs)
        {
            if (inputs.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {inputs.Length}", nameof(inputs));
            if (outputs.Length < OutputCount)
                throw new ArgumentException($"Expected room for {OutputCount} outputs but found {outputs.Length}", nameof(outputs));

            Run(inputs.ToArray(), parallel: true).CopyTo(outputs);
        }

        /// <summary>
        /// Samples run on several threads, each convolution on one
        /// </summary>
        public float[][] PropagateBatch(IReadOnlyList<float[]> inputs)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            for (int i = 0; i < inputs.Count; i++)
            {
                if (inputs[i]?.Length != InputCount)
                    throw new ArgumentException($"Sample {i} has {inputs[i]?.Length ?? 0} values instead of {InputCount}", nameof(inputs));
            }

            var results = new float[inputs.Count][];
            if (inputs.Count == 1) results[0] = Run((float[])inputs[0].Clone(), parallel: true);
            else Parallel.For(0, inputs.Count, i => results[i] = Run((float[])inputs[i].Clone(), parallel: false));
            return results;
        }

        private float[] Run(float[] values, bool parallel)
        {
            float[] current = values;
            float[][] saved = slots == 0 ? null : new float[slots][];
            foreach (IOperation operation in operations)
            {
                switch (operation)
                {
                    case SkipSave save:
                        saved[save.Slot] = current;
                        break;
                    case SkipMerge merge:
                        current = merge.Merge(current, saved[merge.Slot]);
                        break;
                    default:
                        current = operation.Run(current, parallel);
                        break;
                }
            }

            if (!softMax) return current;

            Quad[] outputs = Array.ConvertAll(current, x => (Quad)x);
            TransformerUtils.SoftMax(outputs);
            return Array.ConvertAll(outputs, x => (float)x);
        }

        /// <param name="skips">The values the layers keep for skip merges, which operations 21 keep; null inside blocks</param>
        private static List<IOperation> Compile(IReadOnlyList<IConvolutionalLayer> layers, CompactOptions options, SkipPlan skips = null)
        {
            skips ??= SkipPlan.None;
            var operations = new List<IOperation>();
            if (skips.InputSlot >= 0) operations.Add(new SkipSave(skips.InputSlot, layers[0].InputShape.Size));
            for (int i = 0; i < layers.Count; i++)
            {
                switch (layers[i])
                {
                    // a convolution whose output is kept keeps it before the batch normalization
                    case ConvolutionLayer convolution when convolution.ActivationType == ActivationTypes.Identity && skips.SlotOf(i) < 0
                                                        && i + 1 < layers.Count && layers[i + 1] is BatchNormalizationLayer normalization:
                        operations.Add(Convolution.Folded(convolution, normalization));
                        i++;
                        break;

                    case ConvolutionLayer convolution:
                        operations.Add(new Convolution(convolution));
                        break;

                    case BatchNormalizationLayer normalization:
                        operations.Add(new ScaleShift(normalization));
                        break;

                    case TransposedConvolutionLayer transposed:
                        operations.Add(new TransposedConvolution(transposed));
                        break;

                    case DropoutLayer:
                        // inference passes every value unchanged
                        break;

                    case ReshapeLayer:
                        // the values stay as they are; the next operation reads them with its own shape
                        break;

                    case PoolingLayer pooling:
                        operations.Add(new Pooling(pooling));
                        break;

                    case UpsamplingLayer upsampling:
                        operations.Add(new Upsampling(upsampling));
                        break;

                    case GlobalAveragePoolingLayer pooling:
                        operations.Add(new GlobalAverage(pooling.InputShape));
                        break;

                    case ResidualBlockLayer residual:
                        operations.Add(new Residual(Compile(residual.Main, options), Compile(residual.Shortcut, options), residual.ActivationType));
                        break;

                    case IConvolutionalLayer layer when CompileBlock(layer, options) is IOperation block:
                        operations.Add(block);
                        break;

                    case DenseLayer dense:
                        operations.Add(new Dense(dense));
                        break;

                    case SkipMergeLayer merge:
                        operations.Add(new SkipMerge(merge));
                        break;

                    default:
                        throw new NotSupportedException($"A {layers[i].GetType().Name} cannot be compacted");
                }

                if (skips.SlotOf(i) is int slot and >= 0) operations.Add(new SkipSave(slot, layers[i].OutputShape.Size));
            }

            return operations;
        }

        private static float[] Floats(Parameters parameters) => parameters?.Values.Select(x => (float)x).ToArray();

        private static float[] Pruned(float[] weights, float threshold)
        {
            if (threshold <= 0) return weights;

            for (int i = 0; i < weights.Length; i++)
            {
                if (Math.Abs(weights[i]) < threshold) weights[i] = 0;
            }

            return weights;
        }

        private static void Activate(CompactActivation activation, float[] values) => activation.Apply(values);

        private static CompactActivation Function(ActivationTypes type) => CompactActivation.Of(type);

        private interface IOperation
        {
            int InputSize { get; }

            int OutputSize { get; }

            /// <summary>
            /// Writes the kind of the operation and its values
            /// </summary>
            void Write(BinaryWriter writer);

            /// <summary>
            /// Weights that are not stored yet
            /// </summary>
            IEnumerable<float[]> Weights => Array.Empty<float[]>();

            /// <summary>
            /// Removes the weights below the threshold and stores the others
            /// </summary>
            void Seal(float threshold, WeightPrecision precision)
            {
            }

            long ParameterCount { get; }

            long SizeInBytes { get; }

            /// <summary>
            /// Number of operations, counting those inside a residual block
            /// </summary>
            int Count { get; }

            /// <param name="parallel">Whether a large operation may spread over several threads</param>
            float[] Run(float[] input, bool parallel);
        }

        /// <summary>
        /// Convolution as one matrix product per output position and group: the input patch under the kernel (the
        /// channels of the group x kernel depth x kernel height x kernel width values, 0 outside the input) times the
        /// weights of the group's filters. A 2-D convolution has a kernel one frame deep over an image one frame deep
        /// </summary>
        private sealed class Convolution : IOperation
        {
            [ThreadStatic]
            private static float[] buffer;

            private readonly Shape input, output;
            private readonly Triple kernel, stride, padding, dilation;
            private readonly int groups;
            private readonly float[] bias;
            private readonly CompactActivation activation;
            private float[][] transposed;
            private WeightMatrix[] weights;

            public Convolution(ConvolutionLayer layer)
                : this(layer, Floats(layer.Weights), Floats(layer.Biases), layer.ActivationType)
            {
            }

            private Convolution(Shape input, Shape output, Triple kernel, Triple stride, Triple padding, Triple dilation, int groups,
                                float[] bias, ActivationTypes activationType, WeightMatrix[] weights)
            {
                this.input = input;
                this.output = output;
                this.kernel = kernel;
                this.stride = stride;
                this.padding = padding;
                this.dilation = dilation;
                this.groups = groups;
                this.bias = bias;
                activation = Function(activationType);
                this.weights = weights;
            }

            public int InputSize => input.Size;

            public int OutputSize => output.Size;

            private int FiltersPerGroup => output.Channels / groups;

            private int PatchSize => input.Channels / groups * kernel.Volume;

            /// <summary>
            /// Whether the convolution has a depth, which the 2-D operation 8 cannot store
            /// </summary>
            private bool Volumetric => input.Depth != 1 || output.Depth != 1 || kernel.Depth != 1 || stride.Depth != 1 || padding.Depth != 0 || dilation.Depth != 1;

            public void Write(BinaryWriter writer)
            {
                if (Volumetric)
                {
                    writer.Write((byte)11);
                    WriteVolume(writer, input);
                    WriteVolume(writer, output);
                    foreach (Triple value in new[] { kernel, stride, padding, dilation }) WriteTriple(writer, value);
                }
                else
                {
                    writer.Write((byte)8);
                    WriteShape(writer, input);
                    WriteShape(writer, output);
                    writer.Write(kernel.Height);
                    writer.Write(kernel.Width);
                    foreach (Pair pair in new[] { stride.Plane, padding.Plane, dilation.Plane })
                    {
                        writer.Write(pair.Height);
                        writer.Write(pair.Width);
                    }
                }

                writer.Write(groups);
                writer.WriteArray(bias);
                writer.Write((int)activation.Type);
                foreach (WeightMatrix matrix in weights) matrix.Write(writer);
            }

            /// <param name="general">Operation 8, with a stride, padding and dilation per axis and groups; operation 1
            /// has one stride and padding and neither</param>
            public static Convolution Read(BinaryReader reader, WeightPrecision precision, bool general)
            {
                Shape input = ReadShape(reader), output = ReadShape(reader);
                int kernelHeight = reader.ReadInt32(), kernelWidth = reader.ReadInt32();
                Pair stride, padding, dilation = 1;
                int groups = 1;
                if (general)
                {
                    stride = new Pair(reader.ReadInt32(), reader.ReadInt32());
                    padding = new Pair(reader.ReadInt32(), reader.ReadInt32());
                    dilation = new Pair(reader.ReadInt32(), reader.ReadInt32());
                    groups = reader.ReadInt32();
                }
                else
                {
                    stride = reader.ReadInt32();
                    padding = reader.ReadInt32();
                }

                return Read(reader, precision, input, output, new Triple(1, kernelHeight, kernelWidth), Triple.Planar(1, stride), Triple.Planar(0, padding),
                            Triple.Planar(1, dilation), groups);
            }

            /// <summary>
            /// Operation 11: a convolution with a depth (3-D)
            /// </summary>
            public static Convolution ReadVolumetric(BinaryReader reader, WeightPrecision precision)
            {
                Shape input = ReadVolume(reader), output = ReadVolume(reader);
                Triple kernel = ReadTriple(reader), stride = ReadTriple(reader), padding = ReadTriple(reader), dilation = ReadTriple(reader);
                return Read(reader, precision, input, output, kernel, stride, padding, dilation, reader.ReadInt32());
            }

            private static Convolution Read(BinaryReader reader, WeightPrecision precision, Shape input, Shape output, Triple kernel, Triple stride, Triple padding,
                                            Triple dilation, int groups)
            {
                float[] bias = reader.ReadArray<float>(true);
                ActivationTypes activation = reader.ReadActivation();

                CompactIO.Require(kernel.All(x => x > 0) && stride.All(x => x > 0) && padding.All(x => x >= 0) && dilation.All(x => x > 0), "Invalid convolution");
                CompactIO.Require(groups > 0 && input.Channels % groups == 0 && output.Channels % groups == 0, "Invalid convolution groups");
                var extent = new Triple((dilation.Depth * (kernel.Depth - 1)) + 1, (dilation.Height * (kernel.Height - 1)) + 1, (dilation.Width * (kernel.Width - 1)) + 1);
                CompactIO.Require(input.Depth + (2 * padding.Depth) >= extent.Depth && input.Height + (2 * padding.Height) >= extent.Height
                                  && input.Width + (2 * padding.Width) >= extent.Width
                                  && output.Depth == ((input.Depth + (2 * padding.Depth) - extent.Depth) / stride.Depth) + 1
                                  && output.Height == ((input.Height + (2 * padding.Height) - extent.Height) / stride.Height) + 1
                                  && output.Width == ((input.Width + (2 * padding.Width) - extent.Width) / stride.Width) + 1, "The convolution output does not fit its input");
                CompactIO.Require(bias == null || bias.Length == output.Channels, "The convolution needs one bias per filter");

                var weights = new WeightMatrix[groups];
                for (int g = 0; g < groups; g++)
                {
                    weights[g] = WeightMatrix.Read(reader);
                    CompactIO.Require(weights[g].Rows == input.Channels / groups * kernel.Volume && weights[g].Columns == output.Channels / groups
                                      && weights[g].Precision == precision, "The convolution weights do not fit its kernel");
                }

                return new Convolution(input, output, kernel, stride, padding, dilation, groups, bias, activation, weights);
            }

            /// <param name="filterWeights">Filter by filter, as the layer keeps them: [filter, channel of its group, kd, ky, kx]</param>
            private Convolution(ConvolutionLayer layer, float[] filterWeights, float[] bias, ActivationTypes activationType)
            {
                input = layer.InputShape;
                output = layer.OutputShape;
                kernel = layer.Kernel;
                stride = layer.Stride;
                padding = layer.Padding;
                dilation = layer.Dilation;
                groups = layer.Groups;
                this.bias = bias;
                activation = Function(activationType);

                // one matrix per group: a row per patch value, a column per filter of the group
                int filters = FiltersPerGroup, patch = PatchSize;
                transposed = new float[groups][];
                for (int g = 0; g < groups; g++)
                {
                    transposed[g] = new float[patch * filters];
                    for (int f = 0; f < filters; f++)
                    {
                        int filter = (g * filters) + f;
                        for (int k = 0; k < patch; k++) transposed[g][(k * filters) + f] = filterWeights[(filter * patch) + k];
                    }
                }
            }

            public IEnumerable<float[]> Weights => transposed;

            public void Seal(float threshold, WeightPrecision precision)
            {
                weights = transposed.Select(x => WeightMatrix.Create(Pruned(x, threshold), PatchSize, FiltersPerGroup, precision, owned: true)).ToArray();
                transposed = null;
            }

            /// <summary>
            /// y = gamma * (conv(x) - mean) / sqrt(var + eps) + beta becomes one convolution with weights scaled per filter
            /// </summary>
            public static Convolution Folded(ConvolutionLayer convolution, BatchNormalizationLayer normalization)
            {
                float[] weights = Floats(convolution.Weights);
                float[] bias = new float[convolution.OutputShape.Channels];
                int perFilter = weights.Length / bias.Length;

                for (int f = 0; f < bias.Length; f++)
                {
                    double scale = (float)normalization.Gamma.Values[f] / Math.Sqrt((float)normalization.RunningVariance[f] + normalization.Epsilon);
                    for (int i = f * perFilter; i < (f + 1) * perFilter; i++) weights[i] = (float)(weights[i] * scale);

                    double shifted = (convolution.Biases == null ? 0 : (float)convolution.Biases.Values[f]) - (float)normalization.RunningMean[f];
                    bias[f] = (float)((shifted * scale) + (float)normalization.Beta.Values[f]);
                }

                return new Convolution(convolution, weights, bias, normalization.ActivationType);
            }

            public long ParameterCount => weights.Sum(x => x.StoredValues) + (bias?.Length ?? 0);

            public long SizeInBytes => weights.Sum(x => x.SizeInBytes) + (4L * (bias?.Length ?? 0));

            public int Count => 1;

            /// <summary>
            /// Multiply-adds of one image; above this the output rows are spread over the processors
            /// </summary>
            private const long ParallelWork = 1 << 21;

            public float[] Run(float[] values, bool parallel)
            {
                var result = new float[output.Size];
                int rows = output.Depth * output.Height;
                long work = (long)output.Positions * PatchSize * output.Channels;

                if (parallel && Environment.ProcessorCount > 1 && rows > 1 && work >= ParallelWork)
                {
                    Parallel.For(0, rows, row => Rows(values, result, row, row + 1));
                }
                else
                {
                    Rows(values, result, 0, rows);
                }

                Activate(activation, result);
                return result;
            }

            /// <summary>
            /// Output positions whose patches are multiplied together, so that 16-bit and 8-bit weight rows are converted
            /// once per tile instead of once per position
            /// </summary>
            private const int Tile = 16;

            /// <summary>
            /// Output rows <paramref name="firstRow"/> to <paramref name="endRow"/>, counting the rows of all frames
            /// </summary>
            private void Rows(float[] values, float[] result, int firstRow, int endRow)
            {
                int filters = FiltersPerGroup, positions = output.Positions, plane = output.Height * output.Width;
                int patchSize = PatchSize;

                int needed = Tile * (patchSize + filters);
                if (buffer == null || buffer.Length < needed) buffer = new float[needed];
                Span<float> patches = buffer.AsSpan(0, Tile * patchSize);
                Span<float> sums = buffer.AsSpan(Tile * patchSize, Tile * filters);

                int end = endRow * output.Width;
                for (int first = firstRow * output.Width; first < end; first += Tile)
                {
                    int count = Math.Min(Tile, end - first);
                    for (int g = 0; g < groups; g++)
                    {
                        for (int t = 0; t < count; t++)
                        {
                            int position = first + t, inPlane = position % plane;
                            Patch(values, g, position / plane, inPlane / output.Width, inPlane % output.Width, patches.Slice(t * patchSize, patchSize));

                            Span<float> sum = sums.Slice(t * filters, filters);
                            if (bias == null) sum.Clear();
                            else bias.AsSpan(g * filters, filters).CopyTo(sum);
                        }

                        weights[g].MultiplyAddBatch(patches, patchSize, sums, filters, count);

                        for (int t = 0; t < count; t++)
                        {
                            ReadOnlySpan<float> sum = sums.Slice(t * filters, filters);
                            for (int f = 0; f < filters; f++) result[(((g * filters) + f) * positions) + first + t] = sum[f];
                        }
                    }
                }
            }

            /// <summary>
            /// Input values of group <paramref name="group"/> under the kernel at output position (oz, oy, ox), channel by
            /// channel, 0 outside the input
            /// </summary>
            private void Patch(float[] values, int group, int oz, int oy, int ox, Span<float> patch)
            {
                int channels = input.Channels / groups, depth = input.Depth, height = input.Height, width = input.Width;
                int front = (oz * stride.Depth) - padding.Depth, top = (oy * stride.Height) - padding.Height, left = (ox * stride.Width) - padding.Width;
                int frameSize = kernel.Height * kernel.Width;
                int k = 0;
                for (int c = 0; c < channels; c++)
                {
                    int channelStart = ((group * channels) + c) * depth * height * width;
                    for (int kz = 0; kz < kernel.Depth; kz++)
                    {
                        int iz = front + (kz * dilation.Depth);
                        if (iz < 0 || iz >= depth)
                        {
                            patch.Slice(k, frameSize).Clear();
                            k += frameSize;
                            continue;
                        }

                        int frameStart = channelStart + (iz * height * width);
                        for (int ky = 0; ky < kernel.Height; ky++)
                        {
                            int iy = top + (ky * dilation.Height);
                            if (iy < 0 || iy >= height)
                            {
                                patch.Slice(k, kernel.Width).Clear();
                                k += kernel.Width;
                                continue;
                            }

                            int rowStart = frameStart + (iy * width);
                            if (dilation.Width == 1 && left >= 0 && left + kernel.Width <= width)
                            {
                                values.AsSpan(rowStart + left, kernel.Width).CopyTo(patch.Slice(k, kernel.Width));
                                k += kernel.Width;
                                continue;
                            }

                            for (int kx = 0; kx < kernel.Width; kx++)
                            {
                                int ix = left + (kx * dilation.Width);
                                patch[k++] = ix >= 0 && ix < width ? values[rowStart + ix] : 0;
                            }
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Transposed convolution as one matrix product per input position: the input channels at that position times
        /// the weights [channel, filter · kernel] give the filters' kernels to add to the output around it. A 2-D one has
        /// a kernel one frame deep over an image one frame deep
        /// </summary>
        private sealed class TransposedConvolution : IOperation
        {
            [ThreadStatic]
            private static float[] buffer;

            private readonly Shape input, output;
            private readonly Triple kernel, stride, padding, outputPadding;
            private readonly float[] bias;
            private readonly CompactActivation activation;
            private float[] pending;
            private WeightMatrix weights;

            public TransposedConvolution(TransposedConvolutionLayer layer)
            {
                input = layer.InputShape;
                output = layer.OutputShape;
                kernel = layer.Kernel;
                stride = layer.Stride;
                padding = layer.Padding;
                outputPadding = layer.OutputPadding;
                bias = Floats(layer.Biases);
                activation = Function(layer.ActivationType);
                pending = Floats(layer.Weights);
            }

            private TransposedConvolution(Shape input, Shape output, Triple kernel, Triple stride, Triple padding, Triple outputPadding,
                                          float[] bias, ActivationTypes activationType, WeightMatrix weights)
            {
                this.input = input;
                this.output = output;
                this.kernel = kernel;
                this.stride = stride;
                this.padding = padding;
                this.outputPadding = outputPadding;
                this.bias = bias;
                activation = Function(activationType);
                this.weights = weights;
            }

            public int InputSize => input.Size;

            public int OutputSize => output.Size;

            /// <summary>
            /// Whether operation 7, with no depth and the same stride, padding and output padding for rows and columns,
            /// cannot store it
            /// </summary>
            private bool Volumetric => input.Depth != 1 || output.Depth != 1 || kernel.Depth != 1 || stride.Depth != 1 || padding.Depth != 0 || outputPadding.Depth != 0
                                       || !stride.IsSquare || !padding.IsSquare || !outputPadding.IsSquare;

            public void Write(BinaryWriter writer)
            {
                if (Volumetric)
                {
                    writer.Write((byte)12);
                    WriteVolume(writer, input);
                    WriteVolume(writer, output);
                    foreach (Triple value in new[] { kernel, stride, padding, outputPadding }) WriteTriple(writer, value);
                }
                else
                {
                    writer.Write((byte)7);
                    WriteShape(writer, input);
                    WriteShape(writer, output);
                    writer.Write(kernel.Height);
                    writer.Write(kernel.Width);
                    writer.Write(stride.Height);
                    writer.Write(padding.Height);
                    writer.Write(outputPadding.Height);
                }

                writer.WriteArray(bias);
                writer.Write((int)activation.Type);
                weights.Write(writer);
            }

            public static TransposedConvolution Read(BinaryReader reader, WeightPrecision precision)
            {
                Shape input = ReadShape(reader), output = ReadShape(reader);
                int kernelHeight = reader.ReadInt32(), kernelWidth = reader.ReadInt32(), stride = reader.ReadInt32();
                int padding = reader.ReadInt32(), outputPadding = reader.ReadInt32();
                return Read(reader, precision, input, output, new Triple(1, kernelHeight, kernelWidth), new Triple(1, stride, stride), new Triple(0, padding, padding),
                            new Triple(0, outputPadding, outputPadding));
            }

            /// <summary>
            /// Operation 12: a transposed convolution with a depth or different values per axis
            /// </summary>
            public static TransposedConvolution ReadVolumetric(BinaryReader reader, WeightPrecision precision)
            {
                Shape input = ReadVolume(reader), output = ReadVolume(reader);
                Triple kernel = ReadTriple(reader), stride = ReadTriple(reader), padding = ReadTriple(reader), outputPadding = ReadTriple(reader);
                return Read(reader, precision, input, output, kernel, stride, padding, outputPadding);
            }

            private static TransposedConvolution Read(BinaryReader reader, WeightPrecision precision, Shape input, Shape output, Triple kernel, Triple stride,
                                                      Triple padding, Triple outputPadding)
            {
                float[] bias = reader.ReadArray<float>(true);
                ActivationTypes activation = reader.ReadActivation();
                WeightMatrix weights = WeightMatrix.Read(reader);

                CompactIO.Require(kernel.All(x => x > 0) && stride.All(x => x > 0) && padding.All(x => x >= 0) && outputPadding.All(x => x >= 0)
                                  && outputPadding.Depth < stride.Depth && outputPadding.Height < stride.Height && outputPadding.Width < stride.Width,
                                  "Invalid transposed convolution");
                CompactIO.Require(output.Depth == ((input.Depth - 1) * stride.Depth) - (2 * padding.Depth) + kernel.Depth + outputPadding.Depth
                                  && output.Height == ((input.Height - 1) * stride.Height) - (2 * padding.Height) + kernel.Height + outputPadding.Height
                                  && output.Width == ((input.Width - 1) * stride.Width) - (2 * padding.Width) + kernel.Width + outputPadding.Width,
                                  "The transposed convolution output does not fit its input");
                CompactIO.Require(weights.Rows == input.Channels && weights.Columns == output.Channels * kernel.Volume && weights.Precision == precision,
                                  "The transposed convolution weights do not fit its kernel");
                CompactIO.Require(bias == null || bias.Length == output.Channels, "The transposed convolution needs one bias per filter");
                return new TransposedConvolution(input, output, kernel, stride, padding, outputPadding, bias, activation, weights);
            }

            public IEnumerable<float[]> Weights => new[] { pending };

            public void Seal(float threshold, WeightPrecision precision)
            {
                weights = WeightMatrix.Create(Pruned(pending, threshold), input.Channels, output.Channels * kernel.Volume, precision, owned: true);
                pending = null;
            }

            public long ParameterCount => weights.StoredValues + (bias?.Length ?? 0);

            public long SizeInBytes => weights.SizeInBytes + (4L * (bias?.Length ?? 0));

            public int Count => 1;

            public float[] Run(float[] values, bool parallel)
            {
                int channels = input.Channels, positions = input.Positions;
                int filters = output.Channels, volume = kernel.Volume, outputPositions = output.Positions;
                var result = new float[output.Size];
                if (bias != null)
                {
                    for (int f = 0; f < filters; f++) Array.Fill(result, bias[f], f * outputPositions, outputPositions);
                }

                int needed = channels + (filters * volume);
                if (buffer == null || buffer.Length < needed) buffer = new float[needed];
                Span<float> column = buffer.AsSpan(0, channels);
                Span<float> kernels = buffer.AsSpan(channels, filters * volume);

                for (int iz = 0; iz < input.Depth; iz++)
                {
                    for (int iy = 0; iy < input.Height; iy++)
                    {
                        for (int ix = 0; ix < input.Width; ix++)
                        {
                            int position = (((iz * input.Height) + iy) * input.Width) + ix;
                            for (int c = 0; c < channels; c++) column[c] = values[(c * positions) + position];

                            kernels.Clear();
                            weights.MultiplyAdd(column, kernels);
                            Scatter(kernels, result, iz, iy, ix);
                        }
                    }
                }

                Activate(activation, result);
                return result;
            }

            /// <summary>
            /// Adds the filters' kernels of input position (iz, iy, ix) to the output positions they reach
            /// </summary>
            private void Scatter(ReadOnlySpan<float> kernels, float[] result, int iz, int iy, int ix)
            {
                int filters = output.Channels, volume = kernel.Volume, outputPositions = output.Positions;
                for (int kz = 0; kz < kernel.Depth; kz++)
                {
                    int oz = (iz * stride.Depth) - padding.Depth + kz;
                    if (oz < 0 || oz >= output.Depth) continue;

                    for (int ky = 0; ky < kernel.Height; ky++)
                    {
                        int oy = (iy * stride.Height) - padding.Height + ky;
                        if (oy < 0 || oy >= output.Height) continue;

                        for (int kx = 0; kx < kernel.Width; kx++)
                        {
                            int ox = (ix * stride.Width) - padding.Width + kx;
                            if (ox < 0 || ox >= output.Width) continue;

                            int target = (((oz * output.Height) + oy) * output.Width) + ox, source = (((kz * kernel.Height) + ky) * kernel.Width) + kx;
                            for (int f = 0; f < filters; f++) result[(f * outputPositions) + target] += kernels[(f * volume) + source];
                        }
                    }
                }
            }
        }

        private sealed class ScaleShift : IOperation
        {
            private readonly int positions;
            private readonly float[] scale, shift;
            private readonly CompactActivation activation;

            public ScaleShift(BatchNormalizationLayer layer)
            {
                int channels = layer.InputShape.Channels;
                positions = layer.InputShape.Positions;
                scale = new float[channels];
                shift = new float[channels];
                for (int c = 0; c < channels; c++)
                {
                    double inverse = 1 / Math.Sqrt((float)layer.RunningVariance[c] + layer.Epsilon);
                    scale[c] = (float)((float)layer.Gamma.Values[c] * inverse);
                    shift[c] = (float)((float)layer.Beta.Values[c] - ((float)layer.RunningMean[c] * scale[c]));
                }

                activation = Function(layer.ActivationType);
            }

            private ScaleShift(int positions, float[] scale, float[] shift, ActivationTypes activationType)
            {
                this.positions = positions;
                this.scale = scale;
                this.shift = shift;
                activation = Function(activationType);
            }

            public int InputSize => positions * scale.Length;

            public int OutputSize => InputSize;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)2);
                writer.Write(positions);
                writer.WriteArray(scale);
                writer.WriteArray(shift);
                writer.Write((int)activation.Type);
            }

            public static ScaleShift Read(BinaryReader reader)
            {
                int positions = reader.ReadInt32();
                float[] scale = reader.ReadArray<float>(), shift = reader.ReadArray<float>();
                ActivationTypes activation = reader.ReadActivation();
                CompactIO.Require(positions > 0 && scale.Length > 0 && shift.Length == scale.Length && (long)positions * scale.Length <= int.MaxValue,
                                  "Invalid batch normalization");
                return new ScaleShift(positions, scale, shift, activation);
            }

            public long ParameterCount => scale.Length + shift.Length;

            public long SizeInBytes => 4L * ParameterCount;

            public int Count => 1;

            public float[] Run(float[] values, bool parallel)
            {
                var result = new float[values.Length];
                for (int c = 0; c < scale.Length; c++)
                {
                    for (int i = c * positions; i < (c + 1) * positions; i++) result[i] = (values[i] * scale[c]) + shift[c];
                }

                Activate(activation, result);
                return result;
            }
        }

        private sealed class Pooling : IOperation
        {
            private readonly PoolingLayer layer;

            public Pooling(PoolingLayer layer) => this.layer = layer;

            public int InputSize => layer.InputShape.Size;

            public int OutputSize => layer.OutputShape.Size;

            public void Write(BinaryWriter writer)
            {
                if (layer.IsThreeDimensional)
                {
                    writer.Write((byte)13);
                    WriteVolume(writer, layer.InputShape);
                    writer.Write((int)layer.Type);
                    foreach (Triple value in new[] { layer.Size, layer.Stride, layer.Padding }) WriteTriple(writer, value);
                    return;
                }

                writer.Write((byte)9);
                WriteShape(writer, layer.InputShape);
                writer.Write((int)layer.Type);
                foreach (Pair pair in new[] { layer.Size.Plane, layer.Stride.Plane, layer.Padding.Plane })
                {
                    writer.Write(pair.Height);
                    writer.Write(pair.Width);
                }
            }

            /// <param name="general">Operation 9, with a size, stride and padding per axis; operation 3 has one of each</param>
            public static Pooling Read(BinaryReader reader, bool general)
            {
                Shape input = ReadShape(reader);
                var type = (PoolingType)reader.ReadInt32();
                Pair size, stride, padding;
                if (general)
                {
                    size = new Pair(reader.ReadInt32(), reader.ReadInt32());
                    stride = new Pair(reader.ReadInt32(), reader.ReadInt32());
                    padding = new Pair(reader.ReadInt32(), reader.ReadInt32());
                }
                else
                {
                    size = reader.ReadInt32();
                    stride = reader.ReadInt32();
                    padding = reader.ReadInt32();
                }

                return Create(input, type, Triple.Planar(1, size), Triple.Planar(1, stride), Triple.Planar(0, padding), false);
            }

            /// <summary>
            /// Operation 13: 3-D pooling
            /// </summary>
            public static Pooling ReadVolumetric(BinaryReader reader)
            {
                Shape input = ReadVolume(reader);
                var type = (PoolingType)reader.ReadInt32();
                Triple size = ReadTriple(reader), stride = ReadTriple(reader), padding = ReadTriple(reader);
                return Create(input, type, size, stride, padding, true);
            }

            private static Pooling Create(Shape input, PoolingType type, Triple size, Triple stride, Triple padding, bool threeDimensional)
            {
                CompactIO.Require(Enum.IsDefined(type) && size.All(x => x > 0) && stride.All(x => x > 0) && padding.All(x => x >= 0)
                                  && padding.Depth < size.Depth && padding.Height < size.Height && padding.Width < size.Width
                                  && input.Depth + (2 * padding.Depth) >= size.Depth && input.Height + (2 * padding.Height) >= size.Height
                                  && input.Width + (2 * padding.Width) >= size.Width, "Invalid pooling");
                return new Pooling(new PoolingLayer(input, type, size, stride, padding, threeDimensional));
            }

            public long ParameterCount => 0;

            public long SizeInBytes => 0;

            public int Count => 1;

            public float[] Run(float[] values, bool parallel)
            {
                Shape input = layer.InputShape, output = layer.OutputShape;
                Triple size = layer.Size, stride = layer.Stride, padding = layer.Padding;
                var result = new float[output.Size];

                for (int c = 0; c < output.Channels; c++)
                {
                    for (int oz = 0; oz < output.Depth; oz++)
                    {
                        for (int oy = 0; oy < output.Height; oy++)
                        {
                            for (int ox = 0; ox < output.Width; ox++)
                            {
                                float max = float.NegativeInfinity, sum = 0;
                                int count = 0;
                                for (int kz = 0; kz < size.Depth; kz++)
                                {
                                    int iz = (oz * stride.Depth) - padding.Depth + kz;
                                    if (iz < 0 || iz >= input.Depth) continue;

                                    for (int ky = 0; ky < size.Height; ky++)
                                    {
                                        int iy = (oy * stride.Height) - padding.Height + ky;
                                        if (iy < 0 || iy >= input.Height) continue;

                                        for (int kx = 0; kx < size.Width; kx++)
                                        {
                                            int ix = (ox * stride.Width) - padding.Width + kx;
                                            if (ix < 0 || ix >= input.Width) continue;

                                            float value = values[input.Index(c, iz, iy, ix)];
                                            max = Math.Max(max, value);
                                            sum += value;
                                            count++;
                                        }
                                    }
                                }

                                result[output.Index(c, oz, oy, ox)] = layer.Type == PoolingType.Max ? max : sum / count;
                            }
                        }
                    }
                }

                return result;
            }
        }

        private sealed class Upsampling : IOperation
        {
            private readonly UpsamplingLayer layer;

            public Upsampling(UpsamplingLayer layer) => this.layer = layer;

            public int InputSize => layer.InputShape.Size;

            public int OutputSize => layer.OutputShape.Size;

            public void Write(BinaryWriter writer)
            {
                if (layer.IsThreeDimensional)
                {
                    writer.Write((byte)14);
                    WriteVolume(writer, layer.InputShape);
                    WriteTriple(writer, layer.Scale);
                    writer.Write((int)layer.Mode);
                    return;
                }

                writer.Write((byte)10);
                WriteShape(writer, layer.InputShape);
                writer.Write(layer.Scale.Height);
                writer.Write(layer.Scale.Width);
                writer.Write((int)layer.Mode);
            }

            public static Upsampling Read(BinaryReader reader)
            {
                Shape input = ReadShape(reader);
                int height = reader.ReadInt32(), width = reader.ReadInt32();
                var mode = (UpsamplingMode)reader.ReadInt32();
                CompactIO.Require(height > 0 && width > 0 && height <= 1 << 12 && width <= 1 << 12 && mode is UpsamplingMode.Nearest or UpsamplingMode.Bilinear,
                                  "Invalid upsampling");
                return new Upsampling(new UpsamplingLayer(input, new Pair(height, width), mode));
            }

            /// <summary>
            /// Operation 14: 3-D upsampling
            /// </summary>
            public static Upsampling ReadVolumetric(BinaryReader reader)
            {
                Shape input = ReadVolume(reader);
                Triple scale = ReadTriple(reader);
                var mode = (UpsamplingMode)reader.ReadInt32();
                CompactIO.Require(scale.All(x => x > 0 && x <= 1 << 12) && mode is UpsamplingMode.Nearest or UpsamplingMode.Trilinear
                                  && (long)input.Size * scale.Volume <= int.MaxValue, "Invalid upsampling");
                return new Upsampling(new UpsamplingLayer(input, scale, mode, true));
            }

            public long ParameterCount => 0;

            public long SizeInBytes => 0;

            public int Count => 1;

            public float[] Run(float[] values, bool parallel) => layer.Run(values);
        }

        private sealed class GlobalAverage : IOperation
        {
            private readonly Shape input;

            public GlobalAverage(Shape input) => this.input = input;

            public int InputSize => input.Size;

            public int OutputSize => input.Channels;

            public void Write(BinaryWriter writer)
            {
                if (input.Depth != 1)
                {
                    writer.Write((byte)15);
                    WriteVolume(writer, input);
                    return;
                }

                writer.Write((byte)4);
                WriteShape(writer, input);
            }

            public static GlobalAverage Read(BinaryReader reader) => new GlobalAverage(ReadShape(reader));

            /// <summary>
            /// Operation 15: the average over the positions of a volume
            /// </summary>
            public static GlobalAverage ReadVolumetric(BinaryReader reader) => new GlobalAverage(ReadVolume(reader));

            public long ParameterCount => 0;

            public long SizeInBytes => 0;

            public int Count => 1;

            public float[] Run(float[] values, bool parallel)
            {
                int positions = input.Positions;
                var result = new float[input.Channels];
                for (int c = 0; c < result.Length; c++)
                {
                    double sum = 0;
                    for (int i = c * positions; i < (c + 1) * positions; i++) sum += values[i];
                    result[c] = (float)(sum / positions);
                }

                return result;
            }
        }

        private sealed class Residual : IOperation
        {
            private readonly IReadOnlyList<IOperation> main, shortcut;
            private readonly CompactActivation activation;

            public Residual(IReadOnlyList<IOperation> main, IReadOnlyList<IOperation> shortcut, ActivationTypes activationType)
            {
                this.main = main;
                this.shortcut = shortcut;
                activation = Function(activationType);
            }

            public int InputSize => main.Count > 0 ? main[0].InputSize : shortcut[0].InputSize;

            public int OutputSize => main.Count > 0 ? main[^1].OutputSize : InputSize;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)5);
                WriteOperations(writer, main);
                WriteOperations(writer, shortcut);
                writer.Write((int)activation.Type);
            }

            public static Residual Read(BinaryReader reader, WeightPrecision precision, int inputSize, int depth)
            {
                IOperation[] main = ReadOperations(reader, precision, inputSize, depth + 1);
                IOperation[] shortcut = ReadOperations(reader, precision, inputSize, depth + 1);
                ActivationTypes activation = reader.ReadActivation();

                CompactIO.Require(main.Length > 0, "A residual block without operations");
                int mainOutput = main[^1].OutputSize, shortcutOutput = shortcut.Length > 0 ? shortcut[^1].OutputSize : inputSize;
                CompactIO.Require(mainOutput == shortcutOutput, "The two paths of a residual block end with different sizes");
                return new Residual(main, shortcut, activation);
            }

            public IEnumerable<float[]> Weights => main.Concat(shortcut).SelectMany(x => x.Weights);

            public void Seal(float threshold, WeightPrecision precision)
            {
                foreach (IOperation operation in main.Concat(shortcut)) operation.Seal(threshold, precision);
            }

            public long ParameterCount => main.Concat(shortcut).Sum(x => x.ParameterCount);

            public long SizeInBytes => main.Concat(shortcut).Sum(x => x.SizeInBytes);

            public int Count => 1 + main.Concat(shortcut).Sum(x => x.Count);

            public float[] Run(float[] values, bool parallel)
            {
                float[] result = main.Aggregate(values, (value, operation) => operation.Run(value, parallel));
                float[] added = shortcut.Aggregate(values, (value, operation) => operation.Run(value, parallel));

                var sum = new float[result.Length];
                for (int i = 0; i < sum.Length; i++) sum[i] = result[i] + added[i];
                Activate(activation, sum);
                return sum;
            }
        }

        private sealed class Dense : IOperation
        {
            private readonly int inputs, outputs;
            private readonly float[] bias;
            private readonly CompactActivation activation;
            private float[] pending;
            private WeightMatrix weights;

            public Dense(DenseLayer layer)
            {
                inputs = layer.InputShape.Size;
                outputs = layer.OutputShape.Size;
                pending = Floats(layer.Weights);
                bias = Floats(layer.Biases);
                activation = Function(layer.ActivationType);
            }

            private Dense(float[] bias, ActivationTypes activationType, WeightMatrix weights)
            {
                inputs = weights.Rows;
                outputs = weights.Columns;
                this.bias = bias;
                activation = Function(activationType);
                this.weights = weights;
            }

            public int InputSize => inputs;

            public int OutputSize => outputs;

            public void Write(BinaryWriter writer)
            {
                writer.Write((byte)6);
                writer.WriteArray(bias);
                writer.Write((int)activation.Type);
                weights.Write(writer);
            }

            public static Dense Read(BinaryReader reader, WeightPrecision precision)
            {
                float[] bias = reader.ReadArray<float>();
                ActivationTypes activation = reader.ReadActivation();
                WeightMatrix weights = WeightMatrix.Read(reader);
                CompactIO.Require(weights.Rows > 0 && weights.Columns == bias.Length && weights.Precision == precision, "The dense weights do not fit its biases");
                return new Dense(bias, activation, weights);
            }

            public IEnumerable<float[]> Weights => new[] { pending };

            public void Seal(float threshold, WeightPrecision precision)
            {
                weights = WeightMatrix.Create(Pruned(pending, threshold), inputs, outputs, precision, owned: true);
                pending = null;
            }

            public long ParameterCount => weights.StoredValues + bias.Length;

            public long SizeInBytes => weights.SizeInBytes + (4L * bias.Length);

            public int Count => 1;

            public float[] Run(float[] values, bool parallel)
            {
                var result = (float[])bias.Clone();
                weights.MultiplyAdd(values, result);
                Activate(activation, result);
                return result;
            }
        }
    }
}
