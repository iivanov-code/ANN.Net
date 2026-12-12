using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using Microsoft.ML.OnnxRuntime;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Transformers and encoder-decoder transformers exported by <see cref="OnnxExporter"/> and run in ONNX Runtime
    /// compute what their Propagate computes in inference mode, for every attention variant
    /// </summary>
    public class OnnxTransformerExportTests
    {
        private const float Tolerance = 1e-5f;
        private const int MaxLength = 11;

        private static readonly Dictionary<string, Action<TransformerSettings>> Variants = new Dictionary<string, Action<TransformerSettings>>(StringComparer.Ordinal)
        {
            ["plain"] = _ => { },
            ["plain causal"] = s => s.UseCausalMask = true,
            ["soft-max output"] = s => s.OutputApplySoftMax = true,
            ["no positions"] = s => s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.None },
            ["grouped-query"] = s => s.Attention = new AttentionSettings { KeyValueHeadsCount = 2 },
            ["multi-query causal"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { KeyValueHeadsCount = 1 }; },
            ["rotary"] = s => s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary },
            ["rotary causal grouped"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2, RotaryBase = 500 }; },
            ["alibi"] = s => s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.ALiBi },
            ["alibi causal six heads"] = s => { s.UseCausalMask = true; s.ModelDimension = 24; s.HeadsCount = 6; s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.ALiBi }; },
            ["relative"] = s => s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 8, RelativeMaxDistance = 6 },
            ["relative causal"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 6, RelativeMaxDistance = 5 }; },
            ["window"] = s => s.Attention = new AttentionSettings { WindowSize = 3 },
            ["window causal rotary"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { WindowSize = 2, PositionEncoding = PositionEncodingType.Rotary }; },
            ["sparse"] = s => s.Attention = new AttentionSettings { SparseBlockSize = 2, SparseWindowBlocks = 1, SparseGlobalBlocks = 1, SparseRandomBlocks = 2 },
            ["sparse no random"] = s => s.Attention = new AttentionSettings { SparseBlockSize = 3, SparseWindowBlocks = 1, SparseGlobalBlocks = 1, SparseRandomBlocks = 0 },
            ["sparse causal window alibi"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { WindowSize = 5, SparseBlockSize = 2, SparseWindowBlocks = 1, SparseGlobalBlocks = 1, SparseRandomBlocks = 1, PositionEncoding = PositionEncodingType.ALiBi }; },
            ["latent"] = s => s.Attention = new AttentionSettings { LatentDimension = 5 },
            ["latent rotary causal grouped"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { LatentDimension = 6, PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }; },
            ["latent rotary odd head"] = s => { s.ModelDimension = 12; s.HeadsCount = 4; s.Attention = new AttentionSettings { LatentDimension = 4, PositionEncoding = PositionEncodingType.Rotary }; },
            ["latent relative"] = s => s.Attention = new AttentionSettings { LatentDimension = 4, PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 8, RelativeMaxDistance = 8 },
            ["memory-efficient alibi causal"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.MemoryEfficient, PositionEncoding = PositionEncodingType.ALiBi }; },
            ["memory-efficient relative grouped"] = s => s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.MemoryEfficient, PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 6, RelativeMaxDistance = 4, KeyValueHeadsCount = 2 },
            ["linear"] = s => s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 16 },
            ["linear causal"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 12 }; },
            ["linear causal rotary grouped"] = s => { s.UseCausalMask = true; s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 6, KeyValueHeadsCount = 2, PositionEncoding = PositionEncodingType.Rotary }; },
            ["linear multi-query features beyond the dimension"] = s => s.Attention = new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 9, KeyValueHeadsCount = 1, PositionEncoding = PositionEncodingType.None },
            ["rms norm"] = s => { s.Normalization = NormalizationType.RMSNorm; s.UseCausalMask = true; },
            ["gated swish"] = s => { s.FeedForwardType = FeedForwardType.Gated; s.FeedForwardActivationType = ActivationTypes.SWISH; },
            ["gated gelu rms rotary"] = s => { s.FeedForwardType = FeedForwardType.Gated; s.FeedForwardActivationType = ActivationTypes.GELU; s.Normalization = NormalizationType.RMSNorm; s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary }; },
            ["experts top 2"] = s => { s.FeedForwardType = FeedForwardType.MixtureOfExperts; s.ExpertsCount = 4; s.ExpertsPerToken = 2; },
            ["experts top 1 causal"] = s => { s.FeedForwardType = FeedForwardType.MixtureOfExperts; s.ExpertsCount = 3; s.ExpertsPerToken = 1; s.UseCausalMask = true; },
            ["dropout settings"] = s => { s.Dropout = 0.3f; s.Attention = new AttentionSettings { Dropout = 0.2f, PositionEncoding = PositionEncodingType.ALiBi }; s.LabelSmoothing = 0.1f; },
            ["everything"] = s =>
            {
                s.UseCausalMask = true;
                s.OutputApplySoftMax = true;
                s.Normalization = NormalizationType.RMSNorm;
                s.FeedForwardType = FeedForwardType.Gated;
                s.FeedForwardActivationType = ActivationTypes.SWISH;
                s.Attention = new AttentionSettings { KeyValueHeadsCount = 2, PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 8, RelativeMaxDistance = 10, WindowSize = 6, SparseBlockSize = 3, LatentDimension = 6 };
            },
        };

        public static IEnumerable<object[]> VariantNames() => Variants.Keys.Select(x => new object[] { x });

        private static TransformerNetwork Transformer(Action<TransformerSettings> configure)
        {
            var settings = new TransformerSettings
            {
                InputDimension = 5,
                ModelDimension = 16,
                HeadsCount = 4,
                FeedForwardDimension = 12,
                LayersCount = 2,
                OutputDimension = 3,
                MaxSequenceLength = MaxLength,
                FeedForwardActivationType = ActivationTypes.GELU,
                Seed = 7
            };
            configure(settings);

            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
            network.Training = false;
            if (settings.FeedForwardType != FeedForwardType.NeuronGraph) Randomize(network.EnumerateTensors(), 11);
            return network;
        }

        /// <summary>
        /// Moves every weight, bias, gain, offset and relative bias away from its initial value, so zero biases, unit
        /// gains and the zero T5 table do not hide mistakes
        /// </summary>
        private static void Randomize(ReplicaContext tensors, int seed)
        {
            var random = new Random(seed);
            foreach (var link in tensors.Links)
            {
                Span<Quad> values = link.Values();
                for (int i = 0; i < values.Length; i++) values[i] += (float)((random.NextDouble() - 0.5) * 0.5);
            }
        }

        private static float[][][] Sequences(int count, int length, int width, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count)
                             .Select(_ => Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, width).Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray()).ToArray())
                             .ToArray();
        }

        private static Quad[][] ToQuads(float[][] sequence) => sequence.Select(x => x.Select(v => (Quad)v).ToArray()).ToArray();

        /// <summary>
        /// A batch of sequences of the same length as one [batch, length, width] tensor
        /// </summary>
        private static (float[] Data, long[] Shape) Batch(float[][][] sequences) =>
            (sequences.SelectMany(s => s.SelectMany(x => x)).ToArray(), new long[] { sequences.Length, sequences[0].Length, sequences[0][0].Length });

        /// <summary>
        /// Runs the model in ONNX Runtime on named inputs of any shape and returns its first output and that output's shape
        /// </summary>
        internal static (float[] Data, long[] Shape) RunSession(byte[] model, IReadOnlyDictionary<string, (float[] Data, long[] Shape)> inputs, bool optimize = true)
        {
            using var sessionOptions = new SessionOptions();
            if (!optimize) sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;
            using var session = new InferenceSession(model, sessionOptions);

            var names = inputs.Keys.ToArray();
            var values = names.Select(x => OrtValue.CreateTensorValueFromMemory(inputs[x].Data, inputs[x].Shape)).ToArray();
            try
            {
                using var runOptions = new RunOptions();
                using var results = session.Run(runOptions, names, values, session.OutputNames);
                return (results[0].GetTensorDataAsSpan<float>().ToArray(), results[0].GetTensorTypeAndShape().Shape);
            }
            finally
            {
                foreach (OrtValue value in values) value.Dispose();
            }
        }

        /// <summary>
        /// Runs the model in ONNX Runtime, with and without graph optimizations, and in ANN.Net's own importer when it
        /// knows every operator (it does not know CumSum of causal linear attention, nor TopK and ScatterElements of
        /// mixtures of experts); returns the optimized result. With <paramref name="importable"/> the
        /// importer must run the model
        /// </summary>
        private static (float[] Data, long[] Shape) Run(byte[] model, IReadOnlyDictionary<string, (float[] Data, long[] Shape)> inputs, bool importable)
        {
            var result = RunSession(model, inputs);
            var plain = RunSession(model, inputs, optimize: false);
            AssertClose(result.Data, plain.Data, "ONNX Runtime without optimizations");

            OnnxModel imported;
            try
            {
                imported = OnnxImporter.Load(model);
            }
            catch (NotSupportedException) when (!importable)
            {
                return result;
            }

            var tensors = inputs.ToDictionary(x => x.Key, x => new OnnxTensor(x.Value.Data, x.Value.Shape.Select(d => (int)d).ToArray()), StringComparer.Ordinal);
            OnnxTensor output;
            try
            {
                output = imported.Run(tensors).Values.First();
            }
            catch (InvalidOperationException) when (!importable)
            {
                return result;
            }

            Assert.Equal(result.Shape.Select(x => (int)x), output.Shape);
            AssertClose(result.Data, output.Data, "the imported model");
            return result;
        }

        private static void AssertClose(float[] expected, float[] actual, string what, float tolerance = Tolerance)
        {
            Assert.Equal(expected.Length, actual.Length);
            float scale = Math.Max(1f, expected.Max(Math.Abs));
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale, $"Value {i}: ONNX Runtime gave {expected[i]}, {what} {actual[i]}");
            }
        }

        /// <summary>
        /// Every sequence of the batch through the network, position by position, against the model's output
        /// [batch, length, outputs]
        /// </summary>
        private static void AssertSameAsNetwork(Func<int, Quad[][]> propagate, int count, (float[] Data, long[] Shape) output, int outputs)
        {
            for (int b = 0; b < count; b++)
            {
                Quad[][] expected = propagate(b);
                Assert.Equal(new long[] { count, expected.Length, outputs }, output.Shape);
                float scale = Math.Max(1f, expected.Max(x => x.Max(v => Math.Abs((float)v))));
                for (int t = 0; t < expected.Length; t++)
                {
                    for (int i = 0; i < outputs; i++)
                    {
                        float actual = output.Data[(((b * expected.Length) + t) * outputs) + i];
                        Assert.True(Math.Abs(expected[t][i] - actual) <= Tolerance * scale,
                                    $"Sequence {b}, position {t}, output {i}: the network gave {(float)expected[t][i]}, ONNX Runtime {actual}");
                    }
                }
            }
        }

        private static bool UsesUnimportableOperators(TransformerSettings settings) =>
            settings.FeedForwardType == FeedForwardType.MixtureOfExperts || (settings.Attention?.Algorithm == AttentionAlgorithm.Linear && settings.UseCausalMask);

        private static void AssertTransformer(TransformerNetwork network, int length, int batch, int seed, OnnxSequenceExportOptions options = null)
        {
            byte[] model = OnnxExporter.Export(network, options);
            float[][][] sequences = Sequences(batch, length, network.InputDimension, seed);
            var output = Run(model, new Dictionary<string, (float[], long[])> { [options?.InputName ?? "input"] = Batch(sequences) }, !UsesUnimportableOperators(network.Settings));
            AssertSameAsNetwork(b => network.Propagate(ToQuads(sequences[b])), batch, output, network.OutputDimension);
        }

        [Theory]
        [MemberData(nameof(VariantNames))]
        public void Transformer_MatchesPropagate(string variant)
        {
            TransformerNetwork network = Transformer(Variants[variant]);

            AssertTransformer(network, length: 1, batch: 2, seed: 1);
            AssertTransformer(network, length: 4, batch: 3, seed: 2);
            AssertTransformer(network, length: 7, batch: 1, seed: 3);
            AssertTransformer(network, length: MaxLength, batch: 2, seed: 4);
        }

        [Fact]
        public void Transformer_WithNeuronGraphFeedForward_MatchesPropagate()
        {
            TransformerNetwork network = Transformer(s =>
            {
                s.FeedForwardType = FeedForwardType.NeuronGraph;
                s.FeedForwardActivationType = ActivationTypes.SWISH;
                s.UseCausalMask = true;
                s.Attention = new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary };
            });

            var random = new Random(5);
            foreach (TransformerEncoderBlock block in network.Blocks)
            {
                foreach (LinearProjection projection in new[] { block.Attention.QueryProjection, block.Attention.KeyProjection, block.Attention.ValueProjection, block.Attention.OutputProjection })
                {
                    for (int j = 0; j < projection.Biases.Length; j++) projection.Biases[j] = (float)(random.NextDouble() - 0.5);
                }

                var normalization = (LayerNormalization)block.FeedForwardNormalization;
                for (int j = 0; j < normalization.Dimension; j++) normalization.Offsets[j] = (float)(random.NextDouble() - 0.5);
            }

            AssertTransformer(network, length: 1, batch: 2, seed: 1);
            AssertTransformer(network, length: 6, batch: 2, seed: 2);
            AssertTransformer(network, length: MaxLength, batch: 1, seed: 3);
        }

        /// <summary>
        /// Queries so large that their features exp(ω·x - |x|²/2 - max ω·x) all underflow: the denominators are 0 and
        /// the attention gives 0, in the network and in the model
        /// </summary>
        [Theory]
        [InlineData("linear causal")]
        [InlineData("linear")]
        public void Transformer_LinearAttentionWithHugeQueries_MatchesPropagate(string variant)
        {
            TransformerNetwork network = Transformer(Variants[variant]);
            foreach (TransformerEncoderBlock block in network.Blocks)
            {
                Quad[,] weights = block.Attention.QueryProjection.Weights;
                for (int i = 0; i < weights.GetLength(0); i++)
                {
                    for (int j = 0; j < weights.GetLength(1); j++) weights[i, j] *= 400;
                }
            }

            Quad[][] outputs = network.Propagate(ToQuads(Sequences(1, 6, network.InputDimension, 2)[0]));
            Assert.All(outputs.SelectMany(x => x), x => Assert.True(float.IsFinite(x)));

            AssertTransformer(network, length: 6, batch: 2, seed: 2);
            AssertTransformer(network, length: MaxLength, batch: 1, seed: 3);
        }

        [Fact]
        public void Transformer_DefaultSettings_MatchesPropagate()
        {
            // no attention settings: sinusoidal positions and the attention of "Attention Is All You Need"
            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 3, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 16, LayersCount = 3, OutputDimension = 4, MaxSequenceLength = 20,
                OutputApplySoftMax = true, Seed = 3
            });
            network.Training = false;
            Randomize(network.EnumerateTensors(), 4);

            AssertTransformer(network, length: 20, batch: 4, seed: 9);
            AssertTransformer(network, length: 2, batch: 1, seed: 10);
        }

        public static IEnumerable<object[]> MaskVariants()
        {
            yield return new object[] { "plain" };
            yield return new object[] { "plain causal" };
            yield return new object[] { "relative causal" };
            yield return new object[] { "window causal rotary" };
            yield return new object[] { "sparse causal window alibi" };
            yield return new object[] { "latent rotary causal grouped" };
            yield return new object[] { "memory-efficient alibi causal" };
        }

        /// <summary>
        /// The mask input does what an <see cref="AttentionMask"/> does: a prefix mask, a padding mask with a position
        /// that sees nothing, and a random mask, on top of the windows and sparse patterns of the settings
        /// </summary>
        [Theory]
        [MemberData(nameof(MaskVariants))]
        public void Transformer_WithMaskInput_MatchesPropagateWithMask(string variant)
        {
            TransformerNetwork network = Transformer(Variants[variant]);
            var options = new OnnxSequenceExportOptions { AttentionMaskName = "attention_mask", InputName = "tokens" };
            byte[] model = OnnxExporter.Export(network, options);

            const int length = 9;
            var random = new Random(3);
            var allowed = new bool[3][,];
            allowed[0] = Matrix(length, (q, k) => k <= q || k < 4);                    // prefix language model
            allowed[1] = Matrix(length, (q, k) => k < 6 && q != 2);                     // padding, and a position that sees nothing
            allowed[2] = Matrix(length, (_, _) => random.NextDouble() < 0.6);
            float[] flags = allowed.SelectMany(m => Enumerable.Range(0, length * length).Select(i => m[i / length, i % length] ? 1f : 0f)).ToArray();

            float[][][] sequences = Sequences(3, length, network.InputDimension, 6);
            var output = Run(model, new Dictionary<string, (float[], long[])>
            {
                ["tokens"] = Batch(sequences),
                ["attention_mask"] = (flags, new long[] { 3, length, length })
            }, importable: true);

            AssertSameAsNetwork(b => network.Propagate(ToQuads(sequences[b]), AttentionMask.FromMatrix(allowed[b])), 3, output, network.OutputDimension);
        }

        private static bool[,] Matrix(int length, Func<int, int, bool> allows)
        {
            var matrix = new bool[length, length];
            for (int q = 0; q < length; q++)
            {
                for (int k = 0; k < length; k++) matrix[q, k] = allows(q, k);
            }

            return matrix;
        }

        public static IEnumerable<object[]> EncoderDecoderVariants()
        {
            yield return new object[] { "plain", new AttentionSettings(), NormalizationType.LayerNorm, FeedForwardType.Matrix, false };
            yield return new object[] { "rotary grouped rms gated", new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, NormalizationType.RMSNorm, FeedForwardType.Gated, true };
            yield return new object[] { "relative window sparse", new AttentionSettings { PositionEncoding = PositionEncodingType.RelativeBias, RelativeBuckets = 8, RelativeMaxDistance = 7, WindowSize = 4, SparseBlockSize = 2, SparseRandomBlocks = 2 }, NormalizationType.LayerNorm, FeedForwardType.Matrix, true };
            yield return new object[] { "alibi multi-query memory-efficient", new AttentionSettings { PositionEncoding = PositionEncodingType.ALiBi, KeyValueHeadsCount = 1, Algorithm = AttentionAlgorithm.MemoryEfficient }, NormalizationType.LayerNorm, FeedForwardType.Matrix, false };
            yield return new object[] { "latent rotary experts", new AttentionSettings { LatentDimension = 5, PositionEncoding = PositionEncodingType.Rotary }, NormalizationType.RMSNorm, FeedForwardType.MixtureOfExperts, false };
            yield return new object[] { "linear rotary grouped", new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 10, PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, NormalizationType.LayerNorm, FeedForwardType.Matrix, true };
            yield return new object[] { "linear sinusoidal", new AttentionSettings { Algorithm = AttentionAlgorithm.Linear, RandomFeatures = 8 }, NormalizationType.RMSNorm, FeedForwardType.Gated, false };
        }

        [Theory]
        [MemberData(nameof(EncoderDecoderVariants))]
        public void EncoderDecoder_MatchesPropagate(string name, AttentionSettings attention, NormalizationType normalization, FeedForwardType feedForward, bool softMax)
        {
            Assert.NotNull(name);
            var settings = new EncoderDecoderSettings
            {
                SourceDimension = 4,
                DecoderInputDimension = 3,
                ModelDimension = 16,
                HeadsCount = 4,
                FeedForwardDimension = 10,
                EncoderLayersCount = 2,
                DecoderLayersCount = 2,
                OutputDimension = 5,
                MaxSourceLength = 9,
                MaxTargetLength = 7,
                OutputApplySoftMax = softMax,
                Attention = attention,
                Normalization = normalization,
                FeedForwardType = feedForward,
                ExpertsCount = 3,
                ExpertsPerToken = 2,
                FeedForwardActivationType = ActivationTypes.SWISH,
                Seed = 12
            };
            var network = (EncoderDecoderNetwork)NetworkFactory.BuildEncoderDecoder(settings);
            network.Training = false;
            Randomize(network.EnumerateTensors(), 13);

            byte[] model = OnnxExporter.Export(network);
            bool importable = feedForward != FeedForwardType.MixtureOfExperts && attention.Algorithm != AttentionAlgorithm.Linear;
            foreach (var (sourceLength, targetLength, batch) in new[] { (1, 1, 2), (5, 3, 3), (9, 7, 2), (2, 7, 1), (9, 1, 1) })
            {
                float[][][] sources = Sequences(batch, sourceLength, settings.SourceDimension, sourceLength);
                float[][][] targets = Sequences(batch, targetLength, settings.DecoderInputDimension, 100 + targetLength);
                var output = Run(model, new Dictionary<string, (float[], long[])>
                {
                    ["source"] = Batch(sources),
                    ["decoder_input"] = Batch(targets)
                }, importable);

                AssertSameAsNetwork(b => network.Propagate(ToQuads(sources[b]), ToQuads(targets[b])), batch, output, settings.OutputDimension);
            }
        }

        [Fact]
        public void Export_HalfPrecisionWeights_StayCloseToTheNetwork()
        {
            TransformerNetwork network = Transformer(Variants["rotary causal grouped"]);
            byte[] single = OnnxExporter.Export(network);
            byte[] half = OnnxExporter.Export(network, new OnnxSequenceExportOptions { WeightPrecision = WeightPrecision.Half });
            Assert.True(half.Length < single.Length);

            var inputs = new Dictionary<string, (float[], long[])> { ["input"] = Batch(Sequences(2, 6, network.InputDimension, 1)) };
            AssertClose(RunSession(single, inputs).Data, RunSession(half, inputs).Data, "the half precision model", 1e-2f);
        }

        [Fact]
        public void Export_ToFileAndStream_WithTheDocumentedInputsAndOutputs()
        {
            TransformerNetwork network = Transformer(Variants["plain causal"]);
            string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.{OnnxExporter.FileExtension}");
            try
            {
                OnnxExporter.Export(network, path, new OnnxSequenceExportOptions { OutputName = "logits", AttentionMaskName = "mask" });
                using var session = new InferenceSession(path);
                Assert.Equal(new[] { "input", "mask" }, session.InputNames);
                Assert.Equal(new[] { "logits" }, session.OutputNames);
                Assert.Equal(new[] { -1, -1, 5 }, session.InputMetadata["input"].Dimensions);
                Assert.Equal(new[] { "batch", "sequence", "" }, session.InputMetadata["input"].SymbolicDimensions);
                Assert.Equal(new[] { -1, -1, 3 }, session.OutputMetadata["logits"].Dimensions);
            }
            finally
            {
                File.Delete(path);
            }

            var encoderDecoder = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
            {
                SourceDimension = 2, DecoderInputDimension = 3, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, EncoderLayersCount = 1,
                DecoderLayersCount = 1, OutputDimension = 4, MaxSourceLength = 5, MaxTargetLength = 6, Seed = 1
            });
            using var stream = new MemoryStream();
            OnnxExporter.Export(encoderDecoder, stream);
            using var encoderDecoderSession = new InferenceSession(stream.ToArray());
            Assert.Equal(new[] { "source", "decoder_input" }, encoderDecoderSession.InputNames);
            Assert.Equal(new[] { "batch", "source_sequence", "" }, encoderDecoderSession.InputMetadata["source"].SymbolicDimensions);
            Assert.Equal(new[] { "batch", "target_sequence", "" }, encoderDecoderSession.OutputMetadata["output"].SymbolicDimensions);
        }

        [Fact]
        public void Export_RefusesWhatItCannotExport()
        {
            TransformerNetwork linear = Transformer(Variants["linear causal"]);
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(linear, new OnnxSequenceExportOptions { AttentionMaskName = "mask" }));

            IEncoderDecoderNetwork encoderDecoder = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
            {
                SourceDimension = 2, DecoderInputDimension = 3, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 8, EncoderLayersCount = 1,
                DecoderLayersCount = 1, OutputDimension = 4, MaxSourceLength = 5, MaxTargetLength = 6, Seed = 1
            });
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(encoderDecoder, new OnnxSequenceExportOptions { AttentionMaskName = "mask" }));

            ISequenceNetwork recurrent = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings { InputDimension = 2, HiddenDimension = 3, OutputDimension = 1 });
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(recurrent, new OnnxSequenceExportOptions { AttentionMaskName = "mask" }));
            Assert.Throws<ArgumentNullException>(() => OnnxExporter.Export((ISequenceNetwork)null));
        }
    }
}
