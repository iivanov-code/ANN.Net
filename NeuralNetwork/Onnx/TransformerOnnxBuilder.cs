using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Compact;
using ANN.Net.Experts;
using ANN.Net.Serialization;
using ANN.Net.Transformers;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// ONNX graph of a <see cref="TransformerNetwork"/> or an <see cref="EncoderDecoderNetwork"/> in inference mode.
    /// Sequences are [batch, length, features] with an open batch size and length. Everything that depends on positions
    /// is a constant table for the longest sequence, cut to the length at run time: the sinusoidal encodings and rotary
    /// angles by position, the ALiBi and T5 biases with the causal and window masks by relative distance
    /// (key - query), and the BigBird pattern by block. Linear (Performer) attention computes its features, sums and
    /// prefix sums in double precision, as the network does
    /// </summary>
    internal sealed class TransformerOnnxBuilder
    {
        public const int Opset = 17;

        private const int FloatType = 1;

        // the largest BigBird block table (blocks³ values) the exporter writes
        private const long MaxSparseTable = 1L << 26;

        private readonly OnnxGraph graph = new OnnxGraph();
        private readonly OnnxSequenceExportOptions options;
        private readonly Dictionary<string, string> constants = new Dictionary<string, string>(StringComparer.Ordinal);

        private TransformerOnnxBuilder(OnnxSequenceExportOptions options)
        {
            this.options = options;
        }

        public static byte[] Build(TransformerNetwork network, OnnxSequenceExportOptions options)
        {
            return new TransformerOnnxBuilder(options).BuildTransformer(network);
        }

        public static byte[] Build(EncoderDecoderNetwork network, OnnxSequenceExportOptions options)
        {
            return new TransformerOnnxBuilder(options).BuildEncoderDecoder(network);
        }

        private byte[] BuildTransformer(TransformerNetwork network)
        {
            Abstractions.Settings.TransformerSettings settings = network.Settings;
            string input = options.InputName;
            var sequence = new Sequence(this, input, settings.MaxSequenceLength);
            var inputs = new List<OnnxGraph.ValueInfo> { Info(input, "batch", "sequence", settings.InputDimension) };

            if (options.AttentionMaskName != null)
            {
                if (network.Blocks.Any(x => x.Attention.Layout.Algorithm == AttentionAlgorithm.Linear))
                    throw new NotSupportedException("Linear attention supports only the causal setting, so its transformer cannot be exported with an attention mask input");

                string mask = options.AttentionMaskName;
                inputs.Add(new OnnxGraph.ValueInfo(mask, FloatType, new[] { OnnxGraph.Dimension.Open("batch"), OnnxGraph.Dimension.Open("sequence"), OnnxGraph.Dimension.Open("sequence") }));
                string allowed = Node("Greater", mask, Float(0));
                sequence.Mask = Unsqueeze(Node("Where", allowed, Float(0), Float(float.NegativeInfinity)), 1);
            }

            string hidden = Embed(network.InputProjection, input, sequence, TransformerNetwork.UsesSinusoidalPositions(settings.Attention));
            foreach (TransformerEncoderBlock block in network.Blocks)
            {
                hidden = EncoderBlock(block, hidden, sequence);
            }

            Output(network.OutputNormalization, network.OutputProjection, hidden, settings.OutputApplySoftMax);
            return graph.ToModel(options.GraphName, "Exported from an ANN.Net transformer", Opset, inputs,
                                 new[] { Info(options.OutputName, "batch", "sequence", settings.OutputDimension) });
        }

        private byte[] BuildEncoderDecoder(EncoderDecoderNetwork network)
        {
            if (options.AttentionMaskName != null)
                throw new NotSupportedException("Encoder-decoder transformers take no attention masks, so their models have no mask input");

            Abstractions.Settings.EncoderDecoderSettings settings = network.Settings;
            bool sinusoidal = TransformerNetwork.UsesSinusoidalPositions(settings.Attention);

            string source = options.SourceName;
            var sourceSequence = new Sequence(this, source, settings.MaxSourceLength);
            string memory = Embed(network.SourceProjection, source, sourceSequence, sinusoidal);
            foreach (TransformerEncoderBlock block in network.EncoderBlocks)
            {
                memory = EncoderBlock(block, memory, sourceSequence);
            }

            memory = Normalize(network.MemoryNormalization, memory);

            string decoderInput = options.DecoderInputName;
            var targetSequence = new Sequence(this, decoderInput, settings.MaxTargetLength);
            string hidden = Embed(network.DecoderInputProjection, decoderInput, targetSequence, sinusoidal);
            foreach (TransformerDecoderBlock block in network.DecoderBlocks)
            {
                string attended = Attention(block.SelfAttention, Normalize(block.SelfAttentionNormalization, hidden), targetSequence);
                hidden = Node("Add", hidden, attended);
                string crossed = Attention(block.CrossAttention, Normalize(block.CrossAttentionNormalization, hidden), targetSequence, memory, sourceSequence);
                hidden = Node("Add", hidden, crossed);
                hidden = Node("Add", hidden, FeedForward(block.FeedForward, Normalize(block.FeedForwardNormalization, hidden)));
            }

            Output(network.OutputNormalization, network.OutputProjection, hidden, settings.OutputApplySoftMax);
            var inputs = new[]
            {
                Info(source, "batch", "source_sequence", settings.SourceDimension),
                Info(decoderInput, "batch", "target_sequence", settings.DecoderInputDimension)
            };
            return graph.ToModel(options.GraphName, "Exported from an ANN.Net encoder-decoder transformer", Opset, inputs,
                                 new[] { Info(options.OutputName, "batch", "target_sequence", settings.OutputDimension) });
        }

        private static OnnxGraph.ValueInfo Info(string name, string batch, string length, int features) =>
            new OnnxGraph.ValueInfo(name, FloatType, new[] { OnnxGraph.Dimension.Open(batch), OnnxGraph.Dimension.Open(length), OnnxGraph.Dimension.Fixed(features) });

        /// <summary>
        /// Input projection plus the sinusoidal encodings of the positions
        /// </summary>
        private string Embed(LinearProjection projection, string input, Sequence sequence, bool sinusoidal)
        {
            string hidden = Linear(input, projection);
            if (!sinusoidal) return hidden;

            int dimension = projection.OutputsCount;
            Quad[][] encodings = PositionalEncoding.Build(sequence.MaxLength, dimension);
            string table = graph.FloatTensor("positional_encodings", encodings.SelectMany(x => x.Select(v => (float)v)).ToArray(), sequence.MaxLength, dimension);
            return Node("Add", hidden, sequence.Rows(table));
        }

        private string EncoderBlock(TransformerEncoderBlock block, string hidden, Sequence sequence)
        {
            string attended = Attention(block.Attention, Normalize(block.AttentionNormalization, hidden), sequence);
            hidden = Node("Add", hidden, attended);
            return Node("Add", hidden, FeedForward(block.FeedForward, Normalize(block.FeedForwardNormalization, hidden)));
        }

        private void Output(INormalization normalization, LinearProjection projection, string hidden, bool softMax)
        {
            string output = Linear(Normalize(normalization, hidden), projection);
            if (softMax) output = graph.Node("Softmax", new[] { output }, OnnxGraph.IntAttribute("axis", 2));
            graph.Node("Identity", new[] { output }, output: options.OutputName);
        }

        #region Layers

        /// <summary>
        /// x W + b on the last axis
        /// </summary>
        private string Linear(string value, LinearProjection projection)
        {
            int inputs = projection.InputsCount, outputs = projection.OutputsCount;
            var weights = new float[inputs * outputs];
            for (int i = 0; i < inputs; i++)
            {
                for (int j = 0; j < outputs; j++) weights[(i * outputs) + j] = projection.Weights[i, j];
            }

            string product = Node("MatMul", value, graph.WeightTensor("weights", weights, options.WeightPrecision, 1, inputs, outputs));
            return Node("Add", product, graph.FloatTensor("bias", projection.Biases.Select(x => (float)x).ToArray(), outputs));
        }

        private string Normalize(INormalization normalization, string value)
        {
            switch (normalization)
            {
                case LayerNormalization layer:
                {
                    // (x - mean) / sqrt(variance + ε) · gain + offset
                    string mean = ReduceMean(value);
                    string centered = Node("Sub", value, mean);
                    string variance = ReduceMean(Node("Mul", centered, centered));
                    string inverse = Node("Div", Float(1), Node("Sqrt", Node("Add", variance, Float(LayerNormalization.EPSILON))));
                    string normalized = Node("Mul", centered, inverse);
                    string scaled = Node("Mul", normalized, graph.FloatTensor("gains", layer.Gains.Select(x => (float)x).ToArray(), layer.Dimension));
                    return Node("Add", scaled, graph.FloatTensor("offsets", layer.Offsets.Select(x => (float)x).ToArray(), layer.Dimension));
                }

                case RMSNormalization rms:
                {
                    // x / sqrt(mean(x²) + ε) · gain
                    string meanSquare = ReduceMean(Node("Mul", value, value));
                    string inverse = Node("Div", Float(1), Node("Sqrt", Node("Add", meanSquare, Float(RMSNormalization.EPSILON))));
                    string normalized = Node("Mul", value, inverse);
                    return Node("Mul", normalized, graph.FloatTensor("gains", rms.Gains.Select(x => (float)x).ToArray(), rms.Dimension));
                }

                default:
                    throw new NotSupportedException($"A {normalization.GetType().Name} cannot be exported to ONNX");
            }
        }

        private string FeedForward(IFeedForwardNetwork feedForward, string value)
        {
            switch (feedForward)
            {
                case FeedForwardNetwork matrix:
                    return Linear(OnnxActivations.Apply(graph, Linear(value, matrix.Expansion), matrix.ActivationType), matrix.Contraction);

                case GatedFeedForwardNetwork gated:
                    string gate = OnnxActivations.Apply(graph, Linear(value, gated.Gate), gated.ActivationType);
                    return Linear(Node("Mul", gate, Linear(value, gated.Up)), gated.Down);

                case MixtureOfExpertsFeedForward experts:
                    return Experts(experts, value);

                case NeuronFeedForwardNetwork neurons:
                    // the same graph network for every position: [batch · length, features] through its plan
                    GraphPlan plan = GraphPlan.Create(NetworkSerializer.ToDocument(neurons.Network));
                    string rows = Node("Reshape", value, Int64s(-1, plan.InputCount));
                    string outputs = GraphPlanValues(plan, rows);
                    return Node("Reshape", outputs, Node("Shape", value));

                default:
                    throw new NotSupportedException($"A {feedForward.GetType().Name} cannot be exported to ONNX");
            }
        }

        /// <summary>
        /// Top-k routing as <see cref="ExpertRouting.Choose"/> does it: soft-max of the router, the k largest
        /// probabilities (the lower index on a tie), divided by their sum when k &gt; 1, and the gate-weighted sum of
        /// the experts' outputs. Every expert runs on every position; the unchosen ones get gate 0
        /// </summary>
        private string Experts(MixtureOfExpertsFeedForward experts, string value)
        {
            string probabilities = graph.Node("Softmax", new[] { Linear(value, experts.Router) }, OnnxGraph.IntAttribute("axis", 2));
            string[] top = graph.Node("TopK", new[] { probabilities, Int64s(experts.ExpertsPerToken) }, 2, OnnxGraph.Attributes(
                                      OnnxGraph.IntAttribute("axis", 2), OnnxGraph.IntAttribute("largest", 1), OnnxGraph.IntAttribute("sorted", 1)));
            string gates = experts.ExpertsPerToken == 1 ? top[0] : Node("Div", top[0], ReduceSum(top[0], 2, keepDimensions: true));
            string zeros = Node("Mul", probabilities, Float(0));
            string dense = graph.Node("ScatterElements", new[] { zeros, top[1], gates }, OnnxGraph.IntAttribute("axis", 2));

            string[] outputs = experts.Experts.Select(x => Unsqueeze(FeedForward(x, value), 2)).ToArray();
            string stacked = outputs.Length == 1 ? outputs[0] : graph.Node("Concat", outputs, OnnxGraph.IntAttribute("axis", 2));
            return ReduceSum(Node("Mul", stacked, Unsqueeze(dense, 3)), 2, keepDimensions: false);
        }

        /// <summary>
        /// The values of a <see cref="GraphPlan"/> for the rows of <paramref name="inputs"/> ([rows, inputs])
        /// </summary>
        private string GraphPlanValues(GraphPlan plan, string inputs)
        {
            string x = inputs;
            if (plan.InputMinimum != null)
            {
                x = Node("Sub", x, graph.FloatTensor("input_min", plan.InputMinimum, plan.InputCount));
                x = Node("Div", x, graph.FloatTensor("input_range", plan.InputRange, plan.InputCount));
            }

            string values = plan.InputGroups.Count == 0
                ? x
                : Concat(plan.InputGroups.Select(g => OnnxActivations.Apply(graph, Columns(x, g.Positions), g.Activation)).ToList());

            string zeroColumn = null;
            string ZeroColumn()
            {
                if (zeroColumn != null) return zeroColumn;
                string rows = graph.Node("Gather", new[] { Node("Shape", inputs), Int64s(0) }, OnnxGraph.IntAttribute("axis", 0));
                string shape = graph.Node("Concat", new[] { rows, Int64s(1) }, OnnxGraph.IntAttribute("axis", 0));
                zeroColumn = graph.Node("ConstantOfShape", new[] { shape }, OnnxGraph.FloatTensorAttribute("value", 0f));
                return zeroColumn;
            }

            foreach (IReadOnlyList<GraphPlan.NeuronGroup> level in plan.Levels)
            {
                var parts = new List<string> { values };
                foreach (GraphPlan.NeuronGroup group in level)
                {
                    string sum = group.Sources.Length > 0
                        ? Node("MatMul", Columns(values, group.Sources), graph.WeightTensor("weights", group.Weights, options.WeightPrecision, 1, group.Sources.Length, group.Count))
                        : ZeroColumn();
                    if (group.Sources.Length == 0 || group.Bias.Any(b => b != 0)) sum = Node("Add", sum, graph.FloatTensor("bias", group.Bias, group.Count));
                    parts.Add(OnnxActivations.Apply(graph, sum, group.Activation));
                }

                values = Concat(parts);
            }

            int[] columns = plan.OutputColumns;
            if (columns.Contains(-1))
            {
                values = Concat(new List<string> { values, ZeroColumn() });
                columns = columns.Select(c => c < 0 ? plan.Width : c).ToArray();
            }

            string output = Columns(values, columns);
            if (plan.Exponential) return graph.Node("Softmax", new[] { output }, OnnxGraph.IntAttribute("axis", 1));
            return plan.DivideBySum ? Node("Div", output, ReduceSum(output, 1, keepDimensions: true)) : output;
        }

        private string Columns(string values, int[] columns) =>
            graph.Node("Gather", new[] { values, graph.Int64Tensor("columns", columns.Select(x => (long)x).ToArray(), columns.Length) }, OnnxGraph.IntAttribute("axis", 1));

        private string Concat(List<string> parts) =>
            parts.Count == 1 ? parts[0] : graph.Node("Concat", parts.ToArray(), OnnxGraph.IntAttribute("axis", 1));

        #endregion

        #region Attention

        /// <summary>
        /// Multi-head attention of <paramref name="value"/> ([batch, length, model]) over itself, or over
        /// <paramref name="memory"/> in cross-attention; returns [batch, length, model]
        /// </summary>
        private string Attention(MultiHeadAttention attention, string value, Sequence sequence, string memory = null, Sequence memorySequence = null)
        {
            AttentionLayout layout = attention.Layout;
            bool self = memory == null;
            memory ??= value;
            memorySequence ??= sequence;
            int heads = layout.Heads, keyValueHeads = layout.KeyValueHeads, dimension = layout.HeadDimension;

            string queries = Heads(Linear(value, attention.QueryProjection), heads, dimension);   // [batch, heads, length, d]
            string keys, values;                                                                   // [batch, key-value heads, memory length, d]
            string rotaryQueries = null, rotaryKeys = null;
            if (layout.IsLatent)
            {
                string latents = Linear(memory, attention.LatentProjection);
                keys = Heads(Linear(latents, attention.KeyProjection), keyValueHeads, dimension);
                values = Heads(Linear(latents, attention.ValueProjection), keyValueHeads, dimension);
                if (layout.RotaryDimension > 0)
                {
                    // the decoupled rotary part: one rotated query part per head and one rotated key shared by all heads
                    int rotary = layout.RotaryDimension;
                    rotaryQueries = Rotate(Heads(Linear(value, attention.RotaryQueryProjection), heads, rotary), layout, rotary, sequence);
                    rotaryKeys = Rotate(Unsqueeze(Linear(memory, attention.RotaryKeyProjection), 1), layout, rotary, memorySequence);
                }
            }
            else
            {
                keys = Heads(Linear(memory, attention.KeyProjection), keyValueHeads, dimension);
                values = Heads(Linear(memory, attention.ValueProjection), keyValueHeads, dimension);
                if (layout.Rotary)
                {
                    queries = Rotate(queries, layout, dimension, sequence);
                    keys = Rotate(keys, layout, dimension, memorySequence);
                }
            }

            string context = layout.Algorithm == AttentionAlgorithm.Linear
                ? LinearAttention(attention, queries, keys, values)
                : SoftMaxAttention(attention, queries, keys, values, rotaryQueries, rotaryKeys, self ? sequence : null);

            string merged = Node("Reshape", Transpose(context, 0, 2, 1, 3), Int64s(0, 0, layout.ModelDimension));
            return Linear(merged, attention.OutputProjection);
        }

        /// <summary>
        /// [batch, length, heads · d] as [batch, heads, length, d]
        /// </summary>
        private string Heads(string value, int heads, int dimension) => Transpose(Node("Reshape", value, Int64s(0, 0, heads, dimension)), 0, 2, 1, 3);

        /// <summary>
        /// The key-value head of every query head: query head h uses key-value head h / group size
        /// </summary>
        private string GroupHeads(AttentionLayout layout, string value)
        {
            if (layout.KeyValueHeads == layout.Heads) return value;

            long[] groups = Enumerable.Range(0, layout.Heads).Select(h => (long)(h / layout.GroupSize)).ToArray();
            return graph.Node("Gather", new[] { value, Int64s(groups) }, OnnxGraph.IntAttribute("axis", 1));
        }

        /// <summary>
        /// Rotary positions of [batch, heads, length, <paramref name="dimension"/>]: the pairs (i, i + d/2) of every
        /// position p turn by p · base^(-2i/d), as <see cref="AttentionLayout.Rotate"/> does:
        /// x · cos + (second half, first half) · (-sin, sin)
        /// </summary>
        private string Rotate(string value, AttentionLayout layout, int dimension, Sequence sequence)
        {
            string key = string.Create(CultureInfo.InvariantCulture, $"rotary {dimension} {layout.RotaryBase} {sequence.MaxLength}");
            if (!constants.TryGetValue(key, out string tables))
            {
                int max = sequence.MaxLength, half = dimension / 2;
                var cos = new float[max * dimension];
                var sin = new float[max * dimension];
                for (int position = 0; position < max; position++)
                {
                    for (int i = 0; i < half; i++)
                    {
                        double angle = position * Math.Pow(layout.RotaryBase, -2.0 * i / dimension);
                        int row = position * dimension;
                        cos[row + i] = cos[row + i + half] = (float)Math.Cos(angle);
                        sin[row + i] = -(float)Math.Sin(angle);
                        sin[row + i + half] = (float)Math.Sin(angle);
                    }
                }

                tables = graph.FloatTensor("rotary_cos", cos, max, dimension) + "|" + graph.FloatTensor("rotary_sin", sin, max, dimension);
                constants[key] = tables;
            }

            string[] names = tables.Split('|');
            string cosines = sequence.Rows(names[0]), sines = sequence.Rows(names[1]);
            long[] swap = Enumerable.Range(0, dimension).Select(i => (long)((i + (dimension / 2)) % dimension)).ToArray();
            string swapped = graph.Node("Gather", new[] { value, Int64s(swap) }, OnnxGraph.IntAttribute("axis", 3));
            return Node("Add", Node("Mul", value, cosines), Node("Mul", swapped, sines));
        }

        /// <summary>
        /// Soft-max attention (standard and memory-efficient compute the same): scaled scores, with the decoupled rotary
        /// part of latent attention, plus the position biases and masks of a self-attention; returns [batch, heads, length, d]
        /// </summary>
        private string SoftMaxAttention(MultiHeadAttention attention, string queries, string keys, string values, string rotaryQueries, string rotaryKeys,
                                        Sequence selfSequence)
        {
            AttentionLayout layout = attention.Layout;
            string scores = Node("MatMul", queries, GroupHeads(layout, Transpose(keys, 0, 1, 3, 2)));
            if (rotaryQueries != null) scores = Node("Add", scores, Node("MatMul", rotaryQueries, Transpose(rotaryKeys, 0, 1, 3, 2)));
            scores = Node("Mul", scores, Float(layout.Scale));

            if (selfSequence != null)
            {
                string bias = SelfAttentionBias(attention, selfSequence);
                if (bias != null) scores = Node("Add", scores, bias);
                if (selfSequence.Mask != null) scores = Node("Add", scores, selfSequence.Mask);
            }

            string weights = graph.Node("Softmax", new[] { scores }, OnnxGraph.IntAttribute("axis", 3));
            if (selfSequence?.Mask != null)
            {
                // a query the mask lets see nothing gives 0, as in the network
                string maximum = graph.Node("ReduceMax", new[] { scores }, OnnxGraph.Attributes(OnnxGraph.IntsAttribute("axes", 3), OnnxGraph.IntAttribute("keepdims", 1)));
                string blind = graph.Node("IsInf", new[] { maximum }, OnnxGraph.Attributes(OnnxGraph.IntAttribute("detect_negative", 1), OnnxGraph.IntAttribute("detect_positive", 0)));
                weights = Node("Where", blind, Float(0), weights);
            }

            return Node("MatMul", weights, GroupHeads(layout, values));
        }

        /// <summary>
        /// [heads or 1, length, length] (or broadcastable) added to the scores of a self-attention: ALiBi or T5 biases,
        /// and -∞ where the causal mask, the window or the sparse pattern forbid a key. Null when there is none
        /// </summary>
        private string SelfAttentionBias(MultiHeadAttention attention, Sequence sequence)
        {
            AttentionLayout layout = attention.Layout;
            PositionBias positionBias = attention.PositionBias;
            // an attention mask replaces the causal setting; the window and sparse pattern stay
            bool causal = layout.Causal && sequence.Mask == null;
            string result = null;

            if (positionBias != null || causal || layout.WindowSize > 0)
            {
                // by relative distance r = key - query, at r + max - 1
                int max = sequence.MaxLength, width = (2 * max) - 1, heads = positionBias == null ? 1 : layout.Heads;
                var table = new float[heads * width];
                for (int head = 0; head < heads; head++)
                {
                    for (int r = 1 - max; r < max; r++)
                    {
                        bool allowed = (!causal || r <= 0) && (layout.WindowSize == 0 || Math.Abs(r) < layout.WindowSize);
                        int query = Math.Max(0, -r);
                        table[(head * width) + r + max - 1] = !allowed ? float.NegativeInfinity : positionBias == null ? 0f : positionBias.Bias(head, query, query + r);
                    }
                }

                result = graph.Node("Gather", new[] { graph.FloatTensor("position_bias", table, heads, width), sequence.RelativeIndex() }, OnnxGraph.IntAttribute("axis", 1));
            }

            if (layout.SparseBlockSize > 0)
            {
                string sparse = SparseMask(layout, sequence);
                result = result == null ? sparse : Node("Add", result, sparse);
            }

            return result;
        }

        /// <summary>
        /// BigBird pattern of a self-attention as 0 or -∞ by query block and key block. Without a causal mask the random
        /// blocks are drawn among the blocks of the sequence, so there is a table for every number of blocks
        /// </summary>
        private string SparseMask(AttentionLayout layout, Sequence sequence)
        {
            int size = layout.SparseBlockSize, max = sequence.MaxLength, blocks = (max + size - 1) / size;
            bool byLength = !layout.Causal && layout.SparseRandomBlocks > 0;
            int tables = byLength ? blocks : 1;
            if ((long)tables * blocks * blocks > MaxSparseTable)
                throw new NotSupportedException($"The sparse pattern of {blocks} blocks is too large to export; use larger blocks");

            var values = new float[tables * blocks * blocks];
            for (int n = 0; n < tables; n++)
            {
                int keyLength = byLength ? (n + 1) * size : max;
                for (int queryBlock = 0; queryBlock < blocks; queryBlock++)
                {
                    for (int keyBlock = 0; keyBlock < blocks; keyBlock++)
                    {
                        bool allowed = layout.SparseAllows(queryBlock * size, keyBlock * size, keyLength);
                        values[(((n * blocks) + queryBlock) * blocks) + keyBlock] = allowed ? 0f : float.NegativeInfinity;
                    }
                }
            }

            string blockOf = sequence.Rows(graph.Int64Tensor("block_index", Enumerable.Range(0, max).Select(i => (long)(i / size)).ToArray(), max));
            if (!byLength)
            {
                string table = graph.FloatTensor("sparse_mask", values, blocks, blocks);
                string queryRows = graph.Node("Gather", new[] { table, blockOf }, OnnxGraph.IntAttribute("axis", 0));
                return graph.Node("Gather", new[] { queryRows, blockOf }, OnnxGraph.IntAttribute("axis", 1));
            }

            // table of the sequence's number of blocks: ceil(length / size) - 1, read by length
            long[] tableOfLength = Enumerable.Range(0, max + 1).Select(length => (long)Math.Max(0, ((length + size - 1) / size) - 1)).ToArray();
            string index = graph.Node("Gather", new[] { graph.Int64Tensor("sparse_table_index", tableOfLength, max + 1), sequence.Length }, OnnxGraph.IntAttribute("axis", 0));
            string chosen = graph.Node("Gather", new[] { graph.FloatTensor("sparse_mask", values, tables, blocks, blocks), index }, OnnxGraph.IntAttribute("axis", 0));
            string rows = graph.Node("Gather", new[] { chosen, blockOf }, OnnxGraph.IntAttribute("axis", 1));
            return graph.Node("Gather", new[] { rows, blockOf }, OnnxGraph.IntAttribute("axis", 2));
        }

        /// <summary>
        /// Performer attention in double precision, as <see cref="LinearFeatures"/> and <see cref="LinearState"/> compute
        /// it: φ(x) = exp(ω·x - |x|²/2 - stabilizer) / sqrt(m) with x = q / d^(1/4), where the stabilizer of a query is its
        /// largest ω·x and 0 for a key; outputs φ(q)·S / φ(q)·z with S = Σ φ(k) vᵀ and z = Σ φ(k) over every key, or over
        /// the keys up to the query (prefix sums) with a causal mask; 0 where the denominator is not positive
        /// </summary>
        private string LinearAttention(MultiHeadAttention attention, string queries, string keys, string values)
        {
            AttentionLayout layout = attention.Layout;
            LinearFeatures features = attention.Features;
            int count = features.Count, dimension = layout.HeadDimension;

            var omega = new double[dimension * count];   // [d, m]
            for (int r = 0; r < count; r++)
            {
                for (int c = 0; c < dimension; c++) omega[(c * count) + r] = features.Omega[r][c];
            }

            string projection = graph.DoubleTensor("omega", omega, dimension, count);
            string inputScale = Double(Math.Pow(dimension, -0.25));
            string Features(string vectors, bool query)
            {
                string x = Node("Mul", Cast(vectors, OnnxGraph.DoubleType), inputScale);
                string projected = Node("MatMul", x, projection);
                string shift = Node("Mul", ReduceSum(Node("Mul", x, x), 3, keepDimensions: true), Double(0.5));
                if (query)
                {
                    string maximum = graph.Node("ReduceMax", new[] { projected }, OnnxGraph.Attributes(OnnxGraph.IntsAttribute("axes", 3), OnnxGraph.IntAttribute("keepdims", 1)));
                    shift = Node("Add", shift, maximum);
                }

                return Node("Mul", Node("Exp", Node("Sub", projected, shift)), Double(1 / Math.Sqrt(count)));
            }

            string queryFeatures = Features(queries, query: true);     // [batch, heads, length, m]
            string keyFeatures = Features(keys, query: false);         // [batch, key-value heads, memory length, m]
            string valuesDouble = Cast(values, OnnxGraph.DoubleType);  // [batch, key-value heads, memory length, d]

            string numerator, denominator;
            if (layout.Causal)
            {
                // S_t = Σ_{j ≤ t} φ(k_j) v_jᵀ and z_t = Σ_{j ≤ t} φ(k_j): inclusive prefix sums over the positions
                string outer = Node("Mul", Unsqueeze(keyFeatures, 4), Unsqueeze(valuesDouble, 3));   // [batch, g, length, m, d]
                string sums = GroupHeads(layout, Node("CumSum", outer, Int64Scalar(2)));
                string normalizers = GroupHeads(layout, Node("CumSum", keyFeatures, Int64Scalar(2)));
                numerator = Squeeze(Node("MatMul", Unsqueeze(queryFeatures, 3), sums), 3);
                denominator = ReduceSum(Node("Mul", queryFeatures, normalizers), 3, keepDimensions: true);
            }
            else
            {
                string sums = GroupHeads(layout, Node("MatMul", Transpose(keyFeatures, 0, 1, 3, 2), valuesDouble));   // [batch, heads, m, d]
                string normalizers = GroupHeads(layout, ReduceSum(keyFeatures, 2, keepDimensions: true));              // [batch, heads, 1, m]
                numerator = Node("MatMul", queryFeatures, sums);
                denominator = ReduceSum(Node("Mul", queryFeatures, normalizers), 3, keepDimensions: true);
            }

            string positive = Node("Greater", denominator, Double(0));
            string outputs = Node("Where", positive, Node("Div", numerator, denominator), Double(0));
            return Cast(outputs, FloatType);
        }

        #endregion

        #region Graph helpers

        private string Node(string opType, params string[] inputs) => graph.Node(opType, inputs);

        private string Transpose(string value, params long[] permutation) => graph.Node("Transpose", new[] { value }, OnnxGraph.IntsAttribute("perm", permutation));

        private string Unsqueeze(string value, long axis) => Node("Unsqueeze", value, Int64s(axis));

        private string Squeeze(string value, long axis) => Node("Squeeze", value, Int64s(axis));

        private string Cast(string value, int type) => graph.Node("Cast", new[] { value }, OnnxGraph.IntAttribute("to", type));

        private string ReduceMean(string value) =>
            graph.Node("ReduceMean", new[] { value }, OnnxGraph.Attributes(OnnxGraph.IntsAttribute("axes", -1), OnnxGraph.IntAttribute("keepdims", 1)));

        private string ReduceSum(string value, long axis, bool keepDimensions) =>
            graph.Node("ReduceSum", new[] { value, Int64s(axis) }, OnnxGraph.IntAttribute("keepdims", keepDimensions ? 1 : 0));

        private string Float(float value) =>
            Constant(string.Create(CultureInfo.InvariantCulture, $"f {BitConverter.SingleToInt32Bits(value)}"), () => graph.FloatTensor("constant", new[] { value }));

        private string Double(double value) =>
            Constant(string.Create(CultureInfo.InvariantCulture, $"d {BitConverter.DoubleToInt64Bits(value)}"), () => graph.DoubleTensor("constant", new[] { value }));

        private string Int64Scalar(long value) =>
            Constant(string.Create(CultureInfo.InvariantCulture, $"s {value}"), () => graph.Int64Tensor("constant", new[] { value }));

        private string Int64s(params long[] values) =>
            Constant("i " + string.Join(",", values.Select(x => x.ToString(CultureInfo.InvariantCulture))), () => graph.Int64Tensor("constant", values, values.Length));

        private string Constant(string key, Func<string> create)
        {
            if (!constants.TryGetValue(key, out string name))
            {
                name = create();
                constants[key] = name;
            }

            return name;
        }

        /// <summary>
        /// A sequence input: its length at run time and the values that depend on it, computed once
        /// </summary>
        private sealed class Sequence
        {
            private readonly TransformerOnnxBuilder builder;
            private string relativeIndex;

            public Sequence(TransformerOnnxBuilder builder, string input, int maxLength)
            {
                this.builder = builder;
                MaxLength = maxLength;
                OnnxGraph graph = builder.graph;
                string shape = graph.Node("Shape", new[] { input });
                Length = graph.Node("Gather", new[] { shape, builder.Int64s(1) }, OnnxGraph.IntAttribute("axis", 0));
                string length = graph.Node("Gather", new[] { shape, builder.Int64Scalar(1) }, OnnxGraph.IntAttribute("axis", 0));
                Positions = graph.Node("Range", new[] { builder.Int64Scalar(0), length, builder.Int64Scalar(1) });
            }

            public int MaxLength { get; }

            /// <summary>
            /// [1] int64
            /// </summary>
            public string Length { get; }

            /// <summary>
            /// 0, 1, ..., length - 1
            /// </summary>
            public string Positions { get; }

            /// <summary>
            /// The attention mask input as [batch, 1, length, length] of 0 and -∞, or null
            /// </summary>
            public string Mask { get; set; }

            /// <summary>
            /// The first <see cref="Length"/> rows of a table
            /// </summary>
            public string Rows(string table) => builder.Node("Slice", table, builder.Int64s(0), Length, builder.Int64s(0));

            /// <summary>
            /// [length, length] int64: key - query + max - 1
            /// </summary>
            public string RelativeIndex()
            {
                if (relativeIndex != null) return relativeIndex;

                string keys = builder.Unsqueeze(Positions, 0), queries = builder.Unsqueeze(Positions, 1);
                relativeIndex = builder.Node("Add", builder.Node("Sub", keys, queries), builder.Int64Scalar(MaxLength - 1));
                return relativeIndex;
            }
        }

        #endregion
    }
}
