using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
using ANN.Net.Convolutional;
using ANN.Net.Distillation;
using ANN.Net.FineTuning;
using ANN.Net.Onnx;
using ANN.Net.Optimizers;
using ANN.Net.Serialization;
using ANN.Net.Tests.Transformers;
using ANN.Net.Transformers;
using Xunit;
using static ANN.Net.Tests.FineTuning.FineTuningHelpers;

namespace ANN.Net.Tests.FineTuning
{
    /// <summary>
    /// Low-rank adaptation: W x + (α / r) B A x with the base weights frozen
    /// </summary>
    public class LoraTests
    {
        internal static bool IsLora(string name) => name.EndsWith(".loraA", StringComparison.Ordinal) || name.EndsWith(".loraB", StringComparison.Ordinal);

        /// <summary>
        /// Gives the tensors whose names end in <paramref name="suffix"/> random values, as training would
        /// </summary>
        internal static void Randomize(IFreezableNetwork network, string suffix, int seed, double scale = 0.5)
        {
            var random = new Random(seed);
            foreach (INetworkTensor tensor in network.Tensors.Where(x => x.Name.EndsWith(suffix, StringComparison.Ordinal)))
            {
                Span<Quad> values = NetworkTensor.Unwrap(tensor).Values();
                for (int i = 0; i < values.Length; i++) values[i] = (Quad)(((random.NextDouble() * 2) - 1) * scale);
            }
        }

        /// <summary>
        /// Central differences of Σ upstream · outputs against the step that plain gradient descent at rate 1 takes on
        /// every value of <paramref name="tensors"/>, which is the analytic gradient
        /// </summary>
        internal static void AssertParameterGradients(Func<Quad[][], Quad[][]> propagate, Func<Quad[][], Quad[][]> backpropagate, Quad[][] inputs, Quad[][] upstream,
                                                      IReadOnlyList<(string Name, TensorValues Values)> tensors)
        {
            const double step = 5e-3;
            var numeric = new List<double[]>();
            foreach ((string _, TensorValues values) in tensors)
            {
                var gradient = new double[values().Length];
                for (int k = 0; k < gradient.Length; k++)
                {
                    Quad original = values()[k];
                    values()[k] = (Quad)(original + step);
                    double plus = GradientChecker.Loss(propagate(inputs), upstream);
                    values()[k] = (Quad)(original - step);
                    double minus = GradientChecker.Loss(propagate(inputs), upstream);
                    values()[k] = original;
                    gradient[k] = (plus - minus) / (2 * step);
                }

                numeric.Add(gradient);
            }

            propagate(inputs);
            float[][] before = tensors.Select(x => x.Values().ToArray().Select(v => (float)v).ToArray()).ToArray();
            backpropagate(upstream);
            for (int t = 0; t < tensors.Count; t++)
            {
                Span<Quad> after = tensors[t].Values();
                Assert.Contains(numeric[t], x => Math.Abs(x) > 1e-4);
                for (int k = 0; k < after.Length; k++) GradientChecker.AssertClose(numeric[t][k], before[t][k] - (double)after[k], $"{tensors[t].Name}[{k}]");
            }
        }

        private static (LinearProjection Projection, LoraAdapter Lora, List<LearningRateOptimizer> Optimizers) Projection(float dropout = 0)
        {
            var optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(1);
            var projection = new LinearProjection(6, 5, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers);
            projection.WeightOptimizer.Frozen = true;
            projection.BiasOptimizer.Frozen = true;
            var lora = new LoraAdapter(6, 5, new LoraSettings { Rank = 3, Alpha = 6, Dropout = dropout }, projection.WeightOptimizer, new NetworkMode(), optimizers);
            projection.Lora = lora;
            var random = new Random(2);
            for (int i = 0; i < lora.B.Length; i++) lora.B[i] = (Quad)(random.NextDouble() - 0.5);
            return (projection, lora, optimizers);
        }

        [Fact]
        public void Projection_LoraGradientsMatchFiniteDifferences()
        {
            var (projection, lora, optimizers) = Projection();
            var random = new Random(3);
            Quad[][] inputs = GradientChecker.RandomSequence(random, 3, 6);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 3, 5);

            Rate(optimizers, 0);
            GradientChecker.AssertInputGradients(projection.Propagate, projection.Backpropagate, inputs, upstream);

            Rate(optimizers, 1);
            AssertParameterGradients(projection.Propagate, projection.Backpropagate, inputs, upstream,
                                     new (string, TensorValues)[] { ("A", () => lora.A), ("B", () => lora.B) });
        }

        [Fact]
        public void Projection_LoraComputesTheLowRankUpdate()
        {
            var (projection, lora, _) = Projection();
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(4), 2, 6);
            Quad[][] outputs = projection.Propagate(inputs);
            Quad[,] merged = projection.EffectiveWeights;
            for (int t = 0; t < inputs.Length; t++)
            {
                for (int j = 0; j < 5; j++)
                {
                    double expected = projection.Biases[j];
                    for (int i = 0; i < 6; i++)
                    {
                        double update = 0;
                        for (int k = 0; k < 3; k++) update += lora.A[(i * 3) + k] * lora.B[(k * 5) + j];
                        expected += inputs[t][i] * (projection.Weights[i, j] + (2 * update));
                        Assert.Equal(projection.Weights[i, j] + (2 * update), merged[i, j], 5);
                    }

                    Assert.Equal(expected, outputs[t][j], 5);
                }
            }
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix)]
        [InlineData(FeedForwardType.Gated)]
        public void EncoderBlock_InputGradientsWithLoraAndAdaptersMatchFiniteDifferences(FeedForwardType feedForward)
        {
            var optimizers = new List<LearningRateOptimizer>();
            var mode = new NetworkMode();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(6);
            var block = new TransformerEncoderBlock(6, 3, 8, true, ActivationTypes.ArcusTangens, feedForward, OptimizerTypes.Normal, WeightInitType.Xavier, optimizers);
            var settings = new LoraSettings { Rank = 2, Alpha = 4 };
            foreach (ILoraTarget target in TransformerFineTuning.Encoder(block, LoraTargets.All))
            {
                target.Lora = new LoraAdapter(target.InputsCount, target.OutputsCount, settings, target.WeightOptimizer, mode, optimizers);
                var random = new Random(target.InputsCount + target.OutputsCount);
                for (int i = 0; i < target.Lora.B.Length; i++) target.Lora.B[i] = (Quad)(random.NextDouble() - 0.5);
            }

            TransformerFineTuning.AddAdapters(block, 6, new AdapterSettings { BottleneckDimension = 3, ActivationType = ActivationTypes.HyperbolicTangens },
                                              OptimizerTypes.Normal, 0, optimizers);
            var noise = new Random(9);
            foreach (BottleneckAdapter adapter in new[] { block.AttentionAdapter, block.FeedForwardAdapter })
            {
                Span<Quad> up = adapter.Up.WeightSpan;
                for (int i = 0; i < up.Length; i++) up[i] = (Quad)(noise.NextDouble() - 0.5);
            }

            Rate(optimizers, 0);
            var data = new Random(7);
            GradientChecker.AssertInputGradients(block.Propagate, block.Backpropagate, GradientChecker.RandomSequence(data, 4, 6), GradientChecker.RandomSequence(data, 4, 6));
        }

        [Theory]
        [InlineData(FeedForwardType.Matrix, LoraTargets.Query | LoraTargets.Value)]
        [InlineData(FeedForwardType.Gated, LoraTargets.All)]
        [InlineData(FeedForwardType.MixtureOfExperts, LoraTargets.FeedForward | LoraTargets.AttentionOutput)]
        public void Transformer_StartsUnchanged_AndTrainsOnlyTheAdapters(FeedForwardType feedForward, LoraTargets targets)
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(feedForward: feedForward));
            List<Quad[][]> sequences = Sequences(6, 5, 5, 1);
            List<Quad[][]> targetsData = Sequences(6, 5, 4, 2);
            network.Training = false;
            Quad[][] expected = network.Propagate(sequences[0]).Select(x => (Quad[])x.Clone()).ToArray();
            long total = network.Tensors.Sum(x => (long)x.Length);

            network.ApplyLora(new LoraSettings { Rank = 2, Alpha = 4, Targets = targets, Seed = 3 });
            Assert.Equal(targets, network.Lora.Targets);
            FineTuningHelpers.AssertClose(expected, network.Propagate(sequences[0]), 0);

            List<INetworkTensor> lora = network.Tensors.Where(x => IsLora(x.Name)).ToList();
            Assert.NotEmpty(lora);
            Assert.All(network.Tensors, x => Assert.Equal(IsLora(x.Name), x.Trainable));
            Assert.Equal(lora.Sum(x => (long)x.Length), network.TrainableParameterCount());
            if (feedForward == FeedForwardType.Gated) Assert.Contains("blocks.1.feedForward.gate.loraA", lora.Select(x => x.Name));
            if (feedForward == FeedForwardType.MixtureOfExperts) Assert.Contains("blocks.0.feedForward.experts.2.contraction.loraB", lora.Select(x => x.Name));
            if (targets.HasFlag(LoraTargets.Query)) Assert.Contains("blocks.0.attention.query.loraA", lora.Select(x => x.Name));
            Assert.Equal(total + lora.Sum(x => (long)x.Length), network.Tensors.Sum(x => (long)x.Length));

            network.Training = true;
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(sequences, targetsData, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = 2 });
            network.Propagate(sequences[1]);
            network.Backpropagate(targetsData[1]);
            Assert.Equal(lora.Select(x => x.Name).ToHashSet(), Changed(before, Snapshot(network)));
        }

        [Fact]
        public void Transformer_InputGradientsWithLoraMatchFiniteDifferences()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(feedForward: FeedForwardType.Gated), 0);
            network.ApplyLora(new LoraSettings { Rank = 2, Targets = LoraTargets.All, Seed = 1 });
            Randomize(network, ".loraB", 2, 0.1);
            Rate(network.Optimizers, 0);

            var random = new Random(5);
            GradientChecker.AssertInputGradients(x => network.Propagate(x), network.BackpropagateGradient, GradientChecker.RandomSequence(random, 4, 5),
                                                 GradientChecker.RandomSequence(random, 4, 4));
        }

        [Fact]
        public void Merge_GivesTheSameOutputs_AndThenCompactsAndExports()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            network.ApplyLora(new LoraSettings { Rank = 3, Alpha = 5, Targets = LoraTargets.Attention | LoraTargets.FeedForward | LoraTargets.Head, Seed = 2 });
            Randomize(network, ".loraB", 4);
            network.Training = false;
            Quad[][] sequence = GradientChecker.RandomSequence(new Random(3), 6, 5);
            Quad[][] adapted = network.Propagate(sequence).Select(x => (Quad[])x.Clone()).ToArray();

            Assert.Throws<InvalidOperationException>(() => NetworkCompactor.CompactSequence(network));
            Assert.Throws<InvalidOperationException>(() => OnnxExporter.Export(network));

            long parameters = network.Tensors.Sum(x => (long)x.Length);
            network.MergeLora();
            Assert.Null(network.Lora);
            Assert.DoesNotContain(network.Tensors, x => IsLora(x.Name));
            Assert.True(network.Tensors.Sum(x => (long)x.Length) < parameters);
            FineTuningHelpers.AssertClose(adapted, network.Propagate(sequence), 1e-5);
            Assert.Throws<InvalidOperationException>(() => network.MergeLora());

            ICompactSequenceNetwork compact = NetworkCompactor.CompactSequence(network);
            FineTuningHelpers.AssertClose(adapted, compact.Propagate(sequence), 1e-4);
            Assert.NotEmpty(OnnxExporter.Export(network));
        }

        [Fact]
        public void Remove_RestoresTheBaseNetwork()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            network.Training = false;
            Quad[][] sequence = GradientChecker.RandomSequence(new Random(3), 6, 5);
            Quad[][] expected = network.Propagate(sequence).Select(x => (Quad[])x.Clone()).ToArray();
            int optimizers = network.Optimizers.Count;

            network.ApplyLora(new LoraSettings { Targets = LoraTargets.Attention });
            Assert.Equal(optimizers + (2 * 4 * 2), network.Optimizers.Count);
            Randomize(network, ".loraB", 4);
            network.RemoveLora();
            Assert.Equal(optimizers, network.Optimizers.Count);
            FineTuningHelpers.AssertClose(expected, network.Propagate(sequence), 0);
        }

        [Fact]
        public void Refusals()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            Assert.Throws<ArgumentOutOfRangeException>(() => network.ApplyLora(new LoraSettings { Rank = 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.ApplyLora(new LoraSettings { Targets = LoraTargets.None }));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.ApplyLora(new LoraSettings { Dropout = 1 }));
            Assert.Throws<ArgumentException>(() => network.ApplyLora(new LoraSettings { Targets = LoraTargets.Dense }));
            Assert.Throws<InvalidOperationException>(() => network.RemoveLora());
            network.ApplyLora(new LoraSettings());
            Assert.Throws<InvalidOperationException>(() => network.ApplyLora(new LoraSettings()));

            var neurons = (TransformerNetwork)BuildTransformer(Transformer(feedForward: FeedForwardType.NeuronGraph));
            Assert.Throws<NotSupportedException>(() => neurons.ApplyLora(new LoraSettings { Targets = LoraTargets.FeedForward }));
            Assert.Throws<NotSupportedException>(() => neurons.ApplyLora(new LoraSettings { Targets = LoraTargets.Attention }));
            Assert.Throws<NotSupportedException>(() => neurons.Tensors);

            var quantized = (TransformerNetwork)BuildTransformer(Transformer());
            QuantizationAwareTraining.Enable(quantized.Optimizers, QuantizationFormat.Int8);
            Assert.Throws<InvalidOperationException>(() => quantized.ApplyLora(new LoraSettings()));
        }

        public static IEnumerable<object[]> Decoders()
        {
            yield return new object[] { null, LoraTargets.All, 0f };
            yield return new object[] { new AttentionSettings { PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, LoraTargets.Attention | LoraTargets.FeedForward, 0.3f };
            yield return new object[] { new AttentionSettings { KeyValueHeadsCount = 1 }, LoraTargets.Key | LoraTargets.Value, 0f };
            yield return new object[] { new AttentionSettings { LatentDimension = 3 }, LoraTargets.Query | LoraTargets.Key | LoraTargets.Value, 0f };
            yield return new object[] { new AttentionSettings { LatentDimension = 3, PositionEncoding = PositionEncodingType.Rotary, KeyValueHeadsCount = 2 }, LoraTargets.Attention, 0.2f };
        }

        /// <summary>
        /// The key-value cache holds the adapted keys and values: decoding one position at a time gives what the whole
        /// sequence gives, also with LoRA dropout, which decoding leaves out
        /// </summary>
        [Theory]
        [MemberData(nameof(Decoders))]
        public void Decoding_WithLoraMatchesPropagation(AttentionSettings attention, LoraTargets targets, float dropout)
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(attention, FeedForwardType.Gated, normalization: NormalizationType.RMSNorm));
            network.ApplyLora(new LoraSettings { Rank = 2, Targets = targets, Dropout = dropout, Seed = 5 });
            network.AddAdapters(new AdapterSettings { BottleneckDimension = 3, Seed = 6 });
            Randomize(network, ".loraB", 7);
            Randomize(network, ".up.weights", 8);

            Quad[][] sequence = GradientChecker.RandomSequence(new Random(4), 9, 5);
            network.Training = false;
            Quad[][] expected = network.Propagate(sequence).Select(x => (Quad[])x.Clone()).ToArray();
            network.Training = true;
            IDecodingSession session = network.BeginDecoding();
            for (int t = 0; t < sequence.Length; t++) FineTuningHelpers.AssertClose(new[] { expected[t] }, new[] { session.Next(sequence[t]) }, 1e-5);
            Assert.True(network.Training);

            if (dropout > 0)
            {
                // training propagation drops inputs of the adapters
                Assert.NotEqual((float)expected[3][0], (float)network.Propagate(sequence)[3][0]);
            }
        }

        [Fact]
        public void EncoderDecoder_LoraOnBothSides_DecodesAndMerges()
        {
            var network = (EncoderDecoderNetwork)NetworkFactory.BuildEncoderDecoder(EncoderDecoder());
            Rate(network.Optimizers, 0.01f);
            network.ApplyLora(new LoraSettings { Rank = 2, Targets = LoraTargets.All, Seed = 1 });
            Assert.Contains("decoder.blocks.1.crossAttention.key.loraA", network.Tensors.Select(x => x.Name));
            Assert.Contains("encoder.embedding.loraB", network.Tensors.Select(x => x.Name));
            Randomize(network, ".loraB", 2);

            var random = new Random(3);
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] inputs = GradientChecker.RandomSequence(random, 6, 4);
            network.Training = false;
            Quad[][] expected = network.Propagate(source, inputs).Select(x => (Quad[])x.Clone()).ToArray();
            IDecodingSession session = network.BeginDecoding(source);
            for (int t = 0; t < inputs.Length; t++) FineTuningHelpers.AssertClose(new[] { expected[t] }, new[] { session.Next(inputs[t]) }, 1e-5);

            network.Training = true;
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(new[] { source }, new[] { inputs }, new[] { GradientChecker.RandomSequence(random, 6, 3) });
            Assert.All(Changed(before, Snapshot(network)), x => Assert.True(IsLora(x), x));

            network.Training = false;
            expected = network.Propagate(source, inputs).Select(x => (Quad[])x.Clone()).ToArray();
            network.MergeLora();
            FineTuningHelpers.AssertClose(expected, network.Propagate(source, inputs), 1e-5);
        }

        [Fact]
        public void Saving_TheWholeNetworkOrOnlyItsAdapters()
        {
            TransformerSettings settings = Transformer(feedForward: FeedForwardType.Gated);
            var network = (TransformerNetwork)BuildTransformer(settings);
            network.ApplyLora(new LoraSettings { Rank = 2, Alpha = 3, Targets = LoraTargets.Attention | LoraTargets.FeedForward, LearningRate = 0.02f, Seed = 2 });
            List<Quad[][]> sequences = Sequences(4, 5, 5, 1);
            List<Quad[][]> targets = Sequences(4, 5, 4, 2);
            for (int step = 0; step < 2; step++) network.TrainBatch(sequences, targets);

            // the whole network with its optimizer state trains on exactly as the original
            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(network, stream, new SaveOptions { OptimizerState = true });
                stream.Position = 0;
                var loaded = (TransformerNetwork)ModelSerializer.LoadSequence(stream);
                Assert.Equal(2, loaded.Lora.Rank);
                Assert.Equal(network.FrozenTensorNames(), loaded.FrozenTensorNames());
                network.TrainBatch(sequences, targets);
                loaded.TrainBatch(sequences, targets);
                Dictionary<string, float[]> expected = Snapshot(network);
                Dictionary<string, float[]> actual = Snapshot(loaded);
                Assert.Equal(expected.Keys, actual.Keys);
                foreach (string name in expected.Keys) Assert.True(expected[name].SequenceEqual(actual[name]), name);
            }

            // the adapters alone go onto a fresh copy of the base network
            network.Training = false;
            Quad[][] outputs = network.Propagate(sequences[0]).Select(x => (Quad[])x.Clone()).ToArray();
            using (var stream = new MemoryStream())
            {
                AdapterSerializer.Save(network, stream);
                stream.Position = 0;
                var fresh = (TransformerNetwork)NetworkFactory.BuildTransformer(settings);
                AdapterSerializer.Load(fresh, stream);
                fresh.Training = false;
                FineTuningHelpers.AssertClose(outputs, fresh.Propagate(sequences[0]), 0);
                Assert.Equal(0.02f, (float)fresh.Optimizers.OfType<ArrayOptimizer>().First(x => !x.Frozen).LearningRate);
            }

            Assert.Throws<InvalidOperationException>(() => AdapterSerializer.Save((IFreezableNetwork)NetworkFactory.BuildTransformer(settings), new MemoryStream()));
            using (var stream = new MemoryStream())
            {
                AdapterSerializer.Save(network, stream);
                stream.Position = 0;
                var other = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(feedForward: FeedForwardType.Matrix));
                Assert.Throws<InvalidDataException>(() => AdapterSerializer.Load(other, stream));
            }
        }

        [Fact]
        public void Convolutional_DenseLayersTakeLora()
        {
            IConvolutionalNetwork network = BuildConvolutional();
            Rate(network.Optimizers, 0.02f);
            Quad[][] inputs = Vectors(8, 72, 5);
            Quad[][] targets = OneHot(8, 3, 6);
            network.Training = false;
            Quad[] expected = (Quad[])network.Propagate(inputs[0]).Clone();

            network.ApplyLora(new LoraSettings { Rank = 2, Targets = LoraTargets.Dense | LoraTargets.Head, Seed = 1 });
            Assert.Equal(expected, network.Propagate(inputs[0]));
            Assert.Equal(new[] { "layers.4.loraA", "layers.4.loraB", "layers.5.loraA", "layers.5.loraB" }, network.Tensors.Where(x => x.Trainable).Select(x => x.Name));

            network.Training = true;
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 4, MaxDegreeOfParallelism = 2 });
            Assert.Equal(4, Changed(before, Snapshot(network)).Count);
            Assert.All(Changed(before, Snapshot(network)), x => Assert.True(IsLora(x), x));

            network.Training = false;
            expected = (Quad[])network.Propagate(inputs[1]).Clone();
            using (var stream = new MemoryStream())
            {
                NetworkSerializer.Save(network, stream, new SaveOptions { OptimizerState = true });
                stream.Position = 0;
                var loaded = (IConvolutionalNetwork)NetworkSerializer.Load(stream);
                loaded.Training = false;
                Assert.Equal(expected, loaded.Propagate(inputs[1]));
                Assert.Equal(network.FrozenTensorNames(), loaded.FrozenTensorNames());
                Assert.Equal(2, loaded.Lora.Rank);
            }

            using (var stream = new MemoryStream())
            {
                AdapterSerializer.Save(network, stream);
                stream.Position = 0;
                IConvolutionalNetwork fresh = BuildConvolutional();
                AdapterSerializer.Load(fresh, stream);
                fresh.Training = false;
                Assert.Equal(expected, fresh.Propagate(inputs[1]));
            }

            Assert.Throws<InvalidOperationException>(() => NetworkCompactor.Compact(network));
            network.MergeLora();
            Quad[] merged = network.Propagate(inputs[1]);
            for (int i = 0; i < 3; i++) Assert.Equal((float)expected[i], (float)merged[i], 5);
            ICompactNetwork compact = NetworkCompactor.Compact(network);
            Quad[] compacted = compact.Propagate(inputs[1]);
            for (int i = 0; i < 3; i++) Assert.Equal((float)expected[i], (float)compacted[i], 4);
        }

        [Fact]
        public void Matrix_LayersTakeLora()
        {
            IMatrixNetwork network = BuildMatrix();
            Rate(network.Optimizers, 0.05f);
            Quad[][] inputs = Vectors(12, 4, 1);
            Quad[][] targets = Vectors(12, 2, 2).Select(x => x.Select(v => (v + 1) / 2).ToArray()).ToArray();
            Quad[] expected = (Quad[])network.Propagate(inputs[0]).Clone();
            network.ApplyLora(new LoraSettings { Rank = 2, Targets = LoraTargets.Dense, Seed = 3 });
            Assert.Equal(expected, network.Propagate(inputs[0]));
            Assert.Equal(new[] { "layers.0.loraA", "layers.0.loraB", "layers.1.loraA", "layers.1.loraB" }, network.Tensors.Where(x => x.Trainable).Select(x => x.Name));

            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets);
            for (int i = 0; i < 3; i++)
            {
                network.Propagate(inputs[i]);
                network.Backpropagate(targets[i]);
            }

            Assert.Equal(4, Changed(before, Snapshot(network)).Count);
            Assert.All(Changed(before, Snapshot(network)), x => Assert.True(IsLora(x), x));

            expected = (Quad[])network.Propagate(inputs[1]).Clone();
            using (var stream = new MemoryStream())
            {
                NetworkSerializer.Save(network, stream);
                stream.Position = 0;
                var loaded = (IMatrixNetwork)NetworkSerializer.Load(stream);
                Assert.Equal(expected, loaded.Propagate(inputs[1]));
                Assert.Equal(LoraTargets.Dense, loaded.Lora.Targets);
            }

            network.MergeLora();
            Quad[] merged = network.Propagate(inputs[1]);
            for (int i = 0; i < 2; i++) Assert.Equal((float)expected[i], (float)merged[i], 5);
            Assert.NotEmpty(OnnxExporter.Export(network));
        }

        [Fact]
        public void Matrix_LoraInputGradientsMatchFiniteDifferences()
        {
            IMatrixNetwork network = BuildMatrix(OptimizerTypes.Normal);
            network.ApplyLora(new LoraSettings { Rank = 2, Targets = LoraTargets.Dense | LoraTargets.Head, Seed = 3 });
            Randomize(network, ".loraB", 4);
            Rate(network.Optimizers, 0);
            Quad[] input = Vectors(1, 4, 5)[0];

            // the gradient of Σ upstream · logits with respect to the inputs
            var student = (IDistillationStudent<Quad[], Quad[]>)network;
            Quad[] upstream = { 0.3f, -0.8f };
            student.PropagateLogits(input);
            student.BackpropagateLogits(upstream);
            Quad[] analytic = (Quad[])network.InputGradients.Clone();
            double Loss(Quad[] x) => student.PropagateLogits(x).Zip(upstream, (a, b) => (double)a * b).Sum();
            for (int i = 0; i < input.Length; i++)
            {
                Quad original = input[i];
                input[i] = original + 5e-3f;
                double plus = Loss(input);
                input[i] = original - 5e-3f;
                double minus = Loss(input);
                input[i] = original;
                GradientChecker.AssertClose((plus - minus) / 1e-2, analytic[i], $"input {i}");
            }
        }
    }
}
