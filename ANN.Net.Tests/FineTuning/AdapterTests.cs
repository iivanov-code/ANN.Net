using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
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
    /// Houlsby bottleneck adapters: x + up(f(down(x))) after the attention and the feed-forward network of every block
    /// </summary>
    public class AdapterTests
    {
        private static bool IsAdapter(string name) => name.Contains("Adapter.", StringComparison.Ordinal);

        [Theory]
        [InlineData(ActivationTypes.RELU)]
        [InlineData(ActivationTypes.HyperbolicTangens)]
        [InlineData(ActivationTypes.SWISH)]
        public void Adapter_GradientsMatchFiniteDifferences(ActivationTypes activation)
        {
            var optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(2);
            var adapter = new BottleneckAdapter(6, new AdapterSettings { BottleneckDimension = 3, ActivationType = activation }, OptimizerTypes.Normal, 0, optimizers);
            var random = new Random(3);
            Span<Quad> up = adapter.Up.WeightSpan;
            for (int i = 0; i < up.Length; i++) up[i] = (Quad)(random.NextDouble() - 0.5);
            for (int i = 0; i < adapter.Down.Biases.Length; i++) adapter.Down.Biases[i] = (Quad)(random.NextDouble() - 0.5);

            Quad[][] inputs = GradientChecker.RandomSequence(random, 3, 6);
            Quad[][] upstream = GradientChecker.RandomSequence(random, 3, 6);
            GradientChecker.AssertInputGradients(adapter.Propagate, adapter.Backpropagate, inputs, upstream);

            Rate(optimizers, 1);
            LoraTests.AssertParameterGradients(adapter.Propagate, adapter.Backpropagate, inputs, upstream, new (string, TensorValues)[]
            {
                ("down.weights", () => adapter.Down.WeightSpan), ("down.biases", () => adapter.Down.Biases),
                ("up.weights", () => adapter.Up.WeightSpan), ("up.biases", () => adapter.Up.Biases)
            });
        }

        [Fact]
        public void Transformer_StartsUnchanged_AndTrainsOnlyTheAdapters()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(feedForward: FeedForwardType.Gated));
            List<Quad[][]> sequences = Sequences(6, 5, 5, 1);
            List<Quad[][]> targets = Sequences(6, 5, 4, 2);
            network.Training = false;
            Quad[][] expected = network.Propagate(sequences[0]).Select(x => (Quad[])x.Clone()).ToArray();

            network.AddAdapters(new AdapterSettings { BottleneckDimension = 4, AfterAttention = false, Seed = 1, LearningRate = 0.02f });
            FineTuningHelpers.AssertClose(expected, network.Propagate(sequences[0]), 0);
            Assert.Equal(new[] { "blocks.0.feedForwardAdapter.down.weights", "blocks.0.feedForwardAdapter.down.biases", "blocks.0.feedForwardAdapter.up.weights",
                                 "blocks.0.feedForwardAdapter.up.biases" },
                         network.Tensors.Where(x => x.Trainable && x.Layer == 0).Select(x => x.Name));
            Assert.Equal(2 * ((8 * 4) + 4 + (4 * 8) + 8), network.TrainableParameterCount());
            Assert.Throws<InvalidOperationException>(() => network.AddAdapters(new AdapterSettings()));

            network.Training = true;
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(sequences, targets, new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = 2 });
            Assert.Equal(network.Tensors.Where(x => IsAdapter(x.Name)).Select(x => x.Name).ToHashSet(), Changed(before, Snapshot(network)));

            // the network with its adapters saved whole, or the adapters alone
            network.Training = false;
            Quad[][] trained = network.Propagate(sequences[0]).Select(x => (Quad[])x.Clone()).ToArray();
            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(network, stream);
                stream.Position = 0;
                var loaded = (TransformerNetwork)ModelSerializer.LoadSequence(stream);
                loaded.Training = false;
                FineTuningHelpers.AssertClose(trained, loaded.Propagate(sequences[0]), 0);
                Assert.False(loaded.Adapters.AfterAttention);
                Assert.Equal(network.FrozenTensorNames(), loaded.FrozenTensorNames());
            }

            using (var stream = new MemoryStream())
            {
                AdapterSerializer.Save(network, stream);
                stream.Position = 0;
                var fresh = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer(feedForward: FeedForwardType.Gated));
                AdapterSerializer.Load(fresh, stream);
                fresh.Training = false;
                FineTuningHelpers.AssertClose(trained, fresh.Propagate(sequences[0]), 0);
            }

            // the adapters cannot be compacted or exported; removed, the base network is back
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(network));
            network.RemoveAdapters();
            Assert.Null(network.Adapters);
            FineTuningHelpers.AssertClose(expected, network.Propagate(sequences[0]), 0);
            Assert.Throws<InvalidOperationException>(() => network.RemoveAdapters());
        }

        [Fact]
        public void Transformer_InputGradientsWithAdaptersMatchFiniteDifferences()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(normalization: NormalizationType.RMSNorm), 0);
            network.AddAdapters(new AdapterSettings { BottleneckDimension = 3, ActivationType = ActivationTypes.HyperbolicTangens, Seed = 2 });
            LoraTests.Randomize(network, ".up.weights", 3);
            Rate(network.Optimizers, 0);
            var random = new Random(4);
            GradientChecker.AssertInputGradients(x => network.Propagate(x), network.BackpropagateGradient, GradientChecker.RandomSequence(random, 4, 5),
                                                 GradientChecker.RandomSequence(random, 4, 4));
        }

        [Fact]
        public void EncoderDecoder_AdaptersInEveryBlock()
        {
            var network = (EncoderDecoderNetwork)NetworkFactory.BuildEncoderDecoder(EncoderDecoder());
            Rate(network.Optimizers, 0.01f);
            var random = new Random(3);
            Quad[][] source = GradientChecker.RandomSequence(random, 5, 5);
            Quad[][] inputs = GradientChecker.RandomSequence(random, 6, 4);
            network.Training = false;
            Quad[][] expected = network.Propagate(source, inputs).Select(x => (Quad[])x.Clone()).ToArray();

            network.AddAdapters(new AdapterSettings { BottleneckDimension = 2, Seed = 4 });
            FineTuningHelpers.AssertClose(expected, network.Propagate(source, inputs), 0);
            string[] names = network.Tensors.Where(x => x.Trainable).Select(x => x.Name).ToArray();
            Assert.Contains("encoder.blocks.1.attentionAdapter.up.weights", names);
            Assert.Contains("decoder.blocks.0.crossAttentionAdapter.down.biases", names);
            Assert.Contains("decoder.blocks.1.feedForwardAdapter.up.biases", names);
            Assert.Equal((2 * 2 * 4) + (2 * 3 * 4), names.Length);

            LoraTests.Randomize(network, ".up.weights", 5);
            expected = network.Propagate(source, inputs).Select(x => (Quad[])x.Clone()).ToArray();
            IDecodingSession session = network.BeginDecoding(source);
            for (int t = 0; t < inputs.Length; t++) FineTuningHelpers.AssertClose(new[] { expected[t] }, new[] { session.Next(inputs[t]) }, 1e-5);

            network.Training = true;
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(new[] { source }, new[] { inputs }, new[] { GradientChecker.RandomSequence(random, 6, 3) });
            Assert.All(Changed(before, Snapshot(network)), x => Assert.True(IsAdapter(x), x));

            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream);
            stream.Position = 0;
            var loaded = (EncoderDecoderNetwork)ModelSerializer.LoadEncoderDecoder(stream);
            network.Training = loaded.Training = false;
            FineTuningHelpers.AssertClose(network.Propagate(source, inputs), loaded.Propagate(source, inputs), 0);
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(network));
        }

        [Fact]
        public void AdaptersAndLora_Together()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            network.ApplyLora(new LoraSettings { Targets = LoraTargets.Query | LoraTargets.Value, Rank = 2, Seed = 1 });
            network.AddAdapters(new AdapterSettings { BottleneckDimension = 2, Seed = 2 });
            Assert.All(network.Tensors, x => Assert.Equal(LoraTests.IsLora(x.Name) || IsAdapter(x.Name), x.Trainable));

            List<Quad[][]> sequences = Sequences(3, 5, 5, 1);
            List<Quad[][]> targets = Sequences(3, 5, 4, 2);
            network.TrainBatch(sequences, targets);
            network.TrainBatch(sequences, targets);

            network.Training = false;
            Quad[][] expected = network.Propagate(sequences[0]).Select(x => (Quad[])x.Clone()).ToArray();
            using var stream = new MemoryStream();
            AdapterSerializer.Save(network, stream);
            stream.Position = 0;
            var fresh = (TransformerNetwork)NetworkFactory.BuildTransformer(Transformer());
            AdapterSerializer.Load(fresh, stream);
            fresh.Training = false;
            FineTuningHelpers.AssertClose(expected, fresh.Propagate(sequences[0]), 0);

            // merging LoRA leaves the adapters, which still stop compaction
            network.MergeLora();
            FineTuningHelpers.AssertClose(expected, network.Propagate(sequences[0]), 1e-5);
            Assert.Throws<NotSupportedException>(() => NetworkCompactor.CompactSequence(network));
        }

        [Fact]
        public void Settings_AreValidated()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            Assert.Throws<ArgumentOutOfRangeException>(() => network.AddAdapters(new AdapterSettings { BottleneckDimension = 0 }));
            Assert.Throws<ArgumentException>(() => network.AddAdapters(new AdapterSettings { AfterAttention = false, AfterFeedForward = false }));
            Assert.Throws<ArgumentNullException>(() => network.AddAdapters(null));
        }
    }
}
