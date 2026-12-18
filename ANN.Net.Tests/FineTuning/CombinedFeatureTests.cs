using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;
using ANN.Net.Serialization;
using ANN.Net.Tests.Convolutional;
using ANN.Net.Transformers;
using Xunit;
using static ANN.Net.Tests.FineTuning.FineTuningHelpers;

namespace ANN.Net.Tests.FineTuning
{
    /// <summary>
    /// Features built separately used together: the normalization, squeeze-and-excitation and attention blocks of
    /// convolutional networks with freezing, the newer optimizers with Lookahead, gradient accumulation and LoRA
    /// </summary>
    public class CombinedFeatureTests
    {
        private static IConvolutionalNetwork Blocks(OptimizerTypes optimizer)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(ConvolutionalBlockTests.Blocks(optimizer, seed: 4, dropout: false));
            Rate(network.Optimizers, 0.01f);
            return network;
        }

        [Theory]
        [InlineData(OptimizerTypes.Adam)]
        [InlineData(OptimizerTypes.Lion)]
        [InlineData(OptimizerTypes.Lamb)]
        public void FrozenBlockNetwork_AccumulatesLikeOneLargeBatch(OptimizerTypes optimizer)
        {
            Quad[][] inputs = Vectors(6, 60, 5);
            Quad[][] targets = OneHot(6, 3, 6);
            IConvolutionalNetwork accumulated = Blocks(optimizer), whole = Blocks(optimizer);
            foreach (IConvolutionalNetwork network in new[] { accumulated, whole })
            {
                ((IFreezableNetwork)network).FreezeFirst(4);
                foreach (LearningRateOptimizer o in network.Optimizers) o.LookaheadSteps = 2;
            }

            Dictionary<string, float[]> before = Snapshot((IFreezableNetwork)whole);
            for (int step = 0; step < 2; step++)
            {
                accumulated.TrainBatch(inputs.Take(4).ToArray(), targets.Take(4).ToArray(), new BatchOptions { AccumulateGradients = true });
                accumulated.TrainBatch(inputs.Skip(4).ToArray(), targets.Skip(4).ToArray());
                whole.TrainBatch(inputs, targets);
            }

            Dictionary<string, float[]> expected = Snapshot((IFreezableNetwork)whole), actual = Snapshot((IFreezableNetwork)accumulated);
            foreach (string name in expected.Keys)
            {
                for (int i = 0; i < expected[name].Length; i++) Assert.True(System.Math.Abs(expected[name][i] - actual[name][i]) < 1e-4f, name);
            }

            HashSet<string> changed = Changed(before, expected);
            Assert.NotEmpty(changed);
            Assert.All(changed, name => Assert.DoesNotContain(name, ((IFreezableNetwork)whole).FrozenTensorNames()));
            Assert.Contains(((IFreezableNetwork)whole).FrozenTensorNames(), name => !changed.Contains(name));
        }

        [Fact]
        public void FrozenBlockNetwork_WithLookahead_ResumesBitForBitAfterSaving()
        {
            Quad[][] inputs = Vectors(5, 60, 7);
            Quad[][] targets = OneHot(5, 3, 8);
            IConvolutionalNetwork original = Blocks(OptimizerTypes.Lion);
            ((IFreezableNetwork)original).FreezeAllExceptLast(3);
            foreach (LearningRateOptimizer o in original.Optimizers) o.LookaheadSteps = 3;
            original.TrainBatch(inputs, targets);

            using var stream = new MemoryStream();
            NetworkSerializer.Save(original, stream, new SaveOptions { OptimizerState = true });
            stream.Position = 0;
            var loaded = (IConvolutionalNetwork)NetworkSerializer.Load(stream);
            Assert.Equal(((IFreezableNetwork)original).FrozenTensorNames(), ((IFreezableNetwork)loaded).FrozenTensorNames());

            for (int step = 0; step < 3; step++)
            {
                original.TrainBatch(inputs, targets);
                loaded.TrainBatch(inputs, targets);
            }

            Dictionary<string, float[]> expected = Snapshot((IFreezableNetwork)original), actual = Snapshot((IFreezableNetwork)loaded);
            foreach (string name in expected.Keys) Assert.True(expected[name].SequenceEqual(actual[name]), name);
        }

        [Fact]
        public void LoraTransformer_AccumulatesLikeOneLargeBatch_AndTrainsOnlyItsAdapters()
        {
            List<Quad[][]> sequences = Sequences(4, 5, 5, 1);
            List<Quad[][]> targets = Sequences(4, 5, 4, 2);
            var settings = new LoraSettings { Rank = 2, Alpha = 4, Targets = LoraTargets.Attention | LoraTargets.FeedForward, Seed = 3, LearningRate = 0.02f };
            var accumulated = (TransformerNetwork)BuildTransformer(Transformer());
            var whole = (TransformerNetwork)BuildTransformer(Transformer());
            accumulated.ApplyLora(settings);
            whole.ApplyLora(settings);
            Dictionary<string, float[]> before = Snapshot(whole);

            accumulated.TrainBatch(sequences.Take(2).ToList(), targets.Take(2).ToList(), new BatchOptions { AccumulateGradients = true });
            accumulated.TrainBatch(sequences.Skip(2).ToList(), targets.Skip(2).ToList());
            whole.TrainBatch(sequences, targets);

            Dictionary<string, float[]> expected = Snapshot(whole), actual = Snapshot(accumulated);
            foreach (string name in expected.Keys)
            {
                for (int i = 0; i < expected[name].Length; i++) Assert.True(System.Math.Abs(expected[name][i] - actual[name][i]) < 1e-4f, name);
            }

            HashSet<string> changed = Changed(before, expected);
            Assert.NotEmpty(changed);
            Assert.All(changed, name => Assert.Contains("lora", name, System.StringComparison.OrdinalIgnoreCase));
        }
    }
}
