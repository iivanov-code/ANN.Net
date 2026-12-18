using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.FineTuning;
using ANN.Net.Onnx;
using ANN.Net.Optimizers;
using ANN.Net.Serialization;
using ANN.Net.Transformers;
using Xunit;
using static ANN.Net.Tests.FineTuning.FineTuningHelpers;

namespace ANN.Net.Tests.FineTuning
{
    /// <summary>
    /// Layer freezing: frozen tensors keep their values and optimizer state while gradients still pass through them
    /// </summary>
    public class FreezingTests
    {
        private static readonly BatchOptions CHUNKS = new BatchOptions { ChunkSize = 4, MaxDegreeOfParallelism = 2 };

        private static string State(INetworkTensor tensor)
        {
            OptimizerState state = NetworkTensor.Unwrap(tensor).Optimizer.SaveState();
            return state == null ? "none" : $"{state.Step}:{string.Join(",", state.Values)}";
        }

        [Fact]
        public void Matrix_FrozenLayerKeepsItsValuesAndOptimizerState()
        {
            IMatrixNetwork network = BuildMatrix();
            Rate(network.Optimizers, 0.05f);

            // decoupled weight decay would shrink the weights without any gradient
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.WeightDecay = 0.1f;
            Quad[][] inputs = Vectors(16, 4, 3);
            Quad[][] targets = Vectors(16, 2, 4).Select(x => x.Select(v => (v + 1) / 2).ToArray()).ToArray();

            // a step before freezing builds the training replicas, which follow the flags all the same
            network.TrainBatch(inputs, targets, CHUNKS);
            Assert.Equal(2, network.Freeze(0));
            Assert.Equal(new[] { "layers.0.weights", "layers.0.biases" }, network.FrozenTensorNames());
            Assert.Equal(network.ParameterCount - network.Tensors.Where(x => x.Layer == 0).Sum(x => x.Length), network.TrainableParameterCount());

            Dictionary<string, string> states = network.Tensors.Where(x => !x.Trainable).ToDictionary(x => x.Name, State);
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 4; step++) network.TrainBatch(inputs, targets, CHUNKS);
            for (int i = 0; i < 4; i++)
            {
                network.Propagate(inputs[i]);
                network.Backpropagate(targets[i]);
            }

            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.Equal(new[] { "layers.1.weights", "layers.1.biases", "layers.2.weights", "layers.2.biases" }.ToHashSet(), changed);
            foreach (INetworkTensor tensor in network.Tensors.Where(x => !x.Trainable)) Assert.Equal(states[tensor.Name], State(tensor));

            network.UnfreezeAll();
            Assert.Equal(network.ParameterCount, network.TrainableParameterCount());
            network.TrainBatch(inputs, targets, CHUNKS);
            Assert.Contains("layers.0.weights", Changed(before, Snapshot(network)));
        }

        [Fact]
        public void Matrix_GradientsPassThroughFrozenLayers()
        {
            IMatrixNetwork network = BuildMatrix(OptimizerTypes.Normal);
            Rate(network.Optimizers, 0.5f);
            network.Freeze(1);
            network.Freeze(2);
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(Vectors(8, 4, 1), Vectors(8, 2, 2).Select(x => x.Select(v => (v + 1) / 2).ToArray()).ToArray());
            Assert.Equal(new[] { "layers.0.weights", "layers.0.biases" }.ToHashSet(), Changed(before, Snapshot(network)));
        }

        [Fact]
        public void Names_SelectTensorsByPrefixAndWildcard()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer());
            Assert.Equal(4, network.Freeze("blocks.*.attention.query"));
            Assert.Equal(8, network.Freeze("blocks.*.attention.key", "blocks.*.attention.value"));
            Assert.Equal(12, network.FrozenTensorNames().Count);
            Assert.True(network.Tensors.Single(x => x.Name == "blocks.1.attention.query.biases").Trainable == false);
            Assert.True(FreezingExtensions.Matches("blocks.0.attention.query.weights", "blocks"));
            Assert.False(FreezingExtensions.Matches("blocks.0.attentionNorm.gains", "blocks.0.attention"));
            Assert.True(FreezingExtensions.Matches("blocks.0.attentionNorm.gains", "*.*.attentionNorm"));

            network.UnfreezeAll();
            Assert.Throws<ArgumentException>(() => network.Freeze("decoder"));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.Freeze(7));
            Assert.Empty(network.FrozenTensorNames());

            // the first block with the embedding before it
            network.FreezeFirst(1);
            Assert.All(network.Tensors, x => Assert.Equal(x.Name.StartsWith("embedding", StringComparison.Ordinal) || x.Layer == 0, !x.Trainable));

            // the last block with the final normalization and the head after it
            network.FreezeAllExceptLast(1);
            Assert.All(network.Tensors, x => Assert.Equal(x.Layer == 1 || x.Name.StartsWith("finalNorm", StringComparison.Ordinal) || x.Name.StartsWith("head", StringComparison.Ordinal),
                                                          x.Trainable));
            network.FreezeAllExceptLast(0);
            Assert.Equal(new[] { "finalNorm.gains", "finalNorm.offsets", "head.weights", "head.biases" }, network.Tensors.Where(x => x.Trainable).Select(x => x.Name));

            network.FreezeAllExcept("head");
            Assert.Equal(new[] { "head.weights", "head.biases" }, network.Tensors.Where(x => x.Trainable).Select(x => x.Name));
            Assert.Equal(8 * 4 + 4, network.TrainableParameterCount());
        }

        [Fact]
        public void Transformer_FrozenAttentionKeepsItsValues_TheFeedForwardLearns()
        {
            var network = (TransformerNetwork)BuildTransformer(Transformer(feedForward: FeedForwardType.Gated, normalization: NormalizationType.RMSNorm));
            List<Quad[][]> sequences = Sequences(6, 5, 5, 1);
            List<Quad[][]> targets = Sequences(6, 5, 4, 2);
            network.TrainBatch(sequences, targets, CHUNKS);

            network.FreezeAll();
            network.Unfreeze("blocks.*.feedForward");
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(sequences, targets, CHUNKS);
            network.Propagate(sequences[0]);
            network.Backpropagate(targets[0]);

            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.Equal(network.Tensors.Where(x => x.Trainable).Select(x => x.Name).ToHashSet(), changed);
            Assert.Contains("blocks.0.feedForward.gate.weights", changed);
        }

        [Fact]
        public void EncoderDecoder_FreezesTheEncoder()
        {
            IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(EncoderDecoder());
            Rate(network.Optimizers, 0.01f);
            List<Quad[][]> sources = Sequences(4, 5, 5, 3);
            List<Quad[][]> inputs = Sequences(4, 4, 4, 4);
            List<Quad[][]> targets = Sequences(4, 4, 3, 5);

            network.Freeze("encoder");
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(sources, inputs, targets);
            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.DoesNotContain(changed, x => x.StartsWith("encoder.", StringComparison.Ordinal));
            Assert.Contains("decoder.blocks.0.crossAttention.query.weights", changed);
            Assert.Contains("decoder.embedding.weights", changed);
        }

        [Fact]
        public void Recurrent_ClippingMeasuresOnlyTheTrainableGradients()
        {
            const float clipping = 1e-3f;
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 5, LayersCount = 2, OutputDimension = 2, CellType = NeuronType.LSTM, OptimizerType = OptimizerTypes.Normal,
                Seed = 4, GradientClipping = clipping
            });
            Rate(network.Optimizers, 1);
            Assert.Equal(new[] { "layers.0.weights", "layers.0.biases", "layers.1.weights", "layers.1.biases", "head.weights", "head.biases" },
                         network.Tensors.Select(x => x.Name));
            network.Freeze(0);

            Dictionary<string, float[]> before = Snapshot(network);
            network.Propagate(Vectors(4, 3, 1));
            network.Backpropagate(Vectors(4, 2, 2));
            Dictionary<string, float[]> after = Snapshot(network);

            // plain gradient descent at rate 1 moves the trainable tensors by exactly the clipped gradient
            double squared = before.Keys.Sum(name => before[name].Zip(after[name], (a, b) => (double)(a - b) * (a - b)).Sum());
            Assert.Equal(clipping, Math.Sqrt(squared), 5);
            Assert.True(before["layers.0.weights"].SequenceEqual(after["layers.0.weights"]));
        }

        [Fact]
        public void GraphNeuralNetwork_FrozenLayersStay()
        {
            IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Attention, HeadsCount = 2,
                OptimizerType = OptimizerTypes.Adam, Seed = 3
            });
            Rate(network.Optimizers, 0.05f);
            Assert.Contains("layers.0.sourceAttention", network.Tensors.Select(x => x.Name));
            network.FreezeFirst(1);

            var graph = new GraphData(Vectors(5, 3, 1), new[] { (0, 1), (1, 2), (2, 3), (3, 4) });
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(new[] { graph, graph }, new[] { Vectors(5, 2, 2), Vectors(5, 2, 3) });
            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.DoesNotContain(changed, x => x.StartsWith("layers.0.", StringComparison.Ordinal));
            Assert.Contains("layers.1.weights", changed);
            Assert.Contains("head.weights", changed);
        }

        [Fact]
        public void Convolutional_FrozenBatchNormalizationKeepsItsRunningStatistics()
        {
            IConvolutionalNetwork network = BuildConvolutional();
            Rate(network.Optimizers, 0.02f);
            Assert.Equal(new[] { "layers.0.kernels", "layers.1.gamma", "layers.1.beta", "layers.2.main.0.kernels", "layers.2.main.1.gamma", "layers.2.main.1.beta",
                                 "layers.2.main.2.kernels", "layers.2.main.3.gamma", "layers.2.main.3.beta", "layers.4.weights", "layers.4.biases",
                                 "layers.5.weights", "layers.5.biases" },
                         network.Tensors.Select(x => x.Name));

            Quad[][] inputs = Vectors(8, 72, 5);
            Quad[][] targets = OneHot(8, 3, 6);
            network.Training = true;
            network.TrainBatch(inputs, targets, CHUNKS);

            var convolutional = (ConvolutionalNetwork)network;
            BatchNormalizationLayer[] normalizations = convolutional.Layers.OfType<BatchNormalizationLayer>()
                .Concat(convolutional.Layers.OfType<ResidualBlockLayer>().SelectMany(x => x.Main).OfType<BatchNormalizationLayer>()).ToArray();
            Assert.Equal(3, normalizations.Length);

            network.FreezeAllExceptLast(2);
            Assert.All(normalizations, x => Assert.True(x.Frozen));
            float[][] statistics = normalizations.SelectMany(x => new[] { x.RunningMean, x.RunningVariance }).Select(x => x.Select(v => (float)v).ToArray()).ToArray();
            Dictionary<string, float[]> before = Snapshot(network);
            for (int step = 0; step < 3; step++) network.TrainBatch(inputs, targets, CHUNKS);

            Assert.Equal(new[] { "layers.4.weights", "layers.4.biases", "layers.5.weights", "layers.5.biases" }.ToHashSet(), Changed(before, Snapshot(network)));
            Assert.Equal(statistics, normalizations.SelectMany(x => new[] { x.RunningMean, x.RunningVariance }).Select(x => x.Select(v => (float)v).ToArray()).ToArray());

            // frozen normalizations compute with their running statistics, as in evaluation
            Quad[] training = (Quad[])network.Propagate(inputs[0]).Clone();
            network.Training = false;
            Assert.Equal(training, network.Propagate(inputs[0]));

            // gradients pass through the frozen layers to the trainable ones before them
            network.UnfreezeAll();
            network.Freeze("layers.4", "layers.5");
            network.Training = true;
            before = Snapshot(network);
            network.TrainBatch(inputs, targets, CHUNKS);
            Assert.Contains("layers.0.kernels", Changed(before, Snapshot(network)));
        }

        [Fact]
        public void QuantizationAwareTraining_KeepsFrozenTensorsRounded()
        {
            IMatrixNetwork network = BuildMatrix();
            Rate(network.Optimizers, 0.05f);
            QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);
            network.Freeze(0);
            Dictionary<string, float[]> before = Snapshot(network);
            network.TrainBatch(Vectors(8, 4, 1), Vectors(8, 2, 2).Select(x => x.Select(v => (v + 1) / 2).ToArray()).ToArray());
            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.DoesNotContain("layers.0.weights", changed);
            Assert.Contains("layers.1.weights", changed);
        }

        [Fact]
        public void FrozenFlags_SurviveSavingAndLoading()
        {
            // the vector networks
            foreach (INetwork original in new INetwork[] { BuildMatrix(), BuildConvolutional() })
            {
                var freezable = (IFreezableNetwork)original;
                freezable.FreezeAllExceptLast(1);
                using var stream = new MemoryStream();
                NetworkSerializer.Save(original, stream, new SaveOptions { OptimizerState = true });
                stream.Position = 0;
                var loaded = (IFreezableNetwork)NetworkSerializer.Load(stream);
                Assert.Equal(freezable.FrozenTensorNames(), loaded.FrozenTensorNames());
                Assert.NotEmpty(loaded.FrozenTensorNames());
            }

            // the sequence networks
            var transformer = (TransformerNetwork)BuildTransformer(Transformer());
            transformer.Freeze("blocks.0", "embedding");
            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(transformer, stream, new SaveOptions { OptimizerState = true });
                stream.Position = 0;
                var loaded = (IFreezableNetwork)ModelSerializer.LoadSequence(stream);
                Assert.Equal(transformer.FrozenTensorNames(), loaded.FrozenTensorNames());
            }

            IRecurrentNetwork recurrent = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings { InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 2, Seed = 1 });
            recurrent.Freeze(1);
            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(recurrent, stream);
                stream.Position = 0;
                var loaded = (IFreezableNetwork)ModelSerializer.LoadSequence(stream);
                Assert.Equal(recurrent.FrozenTensorNames(), loaded.FrozenTensorNames());
            }

            IEncoderDecoderNetwork encoderDecoder = NetworkFactory.BuildEncoderDecoder(EncoderDecoder());
            encoderDecoder.Freeze("encoder");
            using (var stream = new MemoryStream())
            {
                ModelSerializer.Save(encoderDecoder, stream);
                stream.Position = 0;
                Assert.Equal(encoderDecoder.FrozenTensorNames(), ModelSerializer.LoadEncoderDecoder(stream).FrozenTensorNames());
            }
        }

        [Fact]
        public void LoadedFrozenNetwork_TrainsOnExactlyLikeTheOriginal()
        {
            var original = (TransformerNetwork)BuildTransformer(Transformer());
            List<Quad[][]> sequences = Sequences(4, 5, 5, 1);
            List<Quad[][]> targets = Sequences(4, 5, 4, 2);
            original.TrainBatch(sequences, targets);
            original.FreezeAllExceptLast(1);
            original.TrainBatch(sequences, targets);

            using var stream = new MemoryStream();
            ModelSerializer.Save(original, stream, new SaveOptions { OptimizerState = true });
            stream.Position = 0;
            var loaded = (TransformerNetwork)ModelSerializer.LoadSequence(stream);
            Rate(loaded.Optimizers, 0.01f);
            original.TrainBatch(sequences, targets);
            loaded.TrainBatch(sequences, targets);

            Dictionary<string, float[]> expected = Snapshot(original);
            Dictionary<string, float[]> actual = Snapshot(loaded);
            foreach (string name in expected.Keys) Assert.True(expected[name].SequenceEqual(actual[name]), name);
        }

        [Fact]
        public void MixtureOfExperts_AndNestedNetworks_FreezeTheirParts()
        {
            var settings = new MixtureOfExpertsSettings { Gate = BuildMatrix(seed: 3, outputs: 3), ExpertsPerInput = 2 };
            for (int i = 0; i < 3; i++) settings.Experts.Add(BuildMatrix(seed: 4 + i));
            IMixtureOfExpertsNetwork mixture = NetworkFactory.BuildMixtureOfExperts(settings);
            Assert.Contains("gate.layers.0.weights", mixture.Tensors.Select(x => x.Name));
            Assert.Contains("experts.2.layers.2.biases", mixture.Tensors.Select(x => x.Name));

            mixture.Freeze("gate");
            Assert.All(((IFreezableNetwork)settings.Gate).Tensors, x => Assert.False(x.Trainable));
            Assert.All(((IFreezableNetwork)settings.Experts[0]).Tensors, x => Assert.True(x.Trainable));
        }

        /// <summary>
        /// Fine-tuning an imported model: everything but the head stays as the file had it
        /// </summary>
        [Fact]
        public void OnnxImportedNetwork_FineTunesItsHead()
        {
            IConvolutionalNetwork pretrained = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputHeight = 6, InputWidth = 6, OutputDimension = 3, OutputApplySoftMax = true, Seed = 4,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, UseBias = false, ActivationType = ActivationTypes.Identity },
                    new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
                    new PoolingLayerSettings(),
                    new DenseLayerSettings { NeuronsCount = 6, ActivationType = ActivationTypes.RELU }
                }
            });
            pretrained.Training = false;

            IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load(OnnxExporter.Export(pretrained)), OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy);
            Rate(network.Optimizers, 0.02f);
            network.Training = true;
            network.FreezeAllExceptLast(1);
            Assert.True(network.TrainableParameterCount() < network.ParameterCount);
            Assert.Equal((6 * 3) + 3, network.TrainableParameterCount());

            Quad[][] inputs = Vectors(24, 72, 7);
            Quad[][] targets = inputs.Select(x => Enumerable.Range(0, 3).Select(c => (Quad)(c == (x[0] > 0 ? 0 : x[1] > 0 ? 1 : 2) ? 1 : 0)).ToArray()).ToArray();
            Dictionary<string, float[]> before = Snapshot(network);
            Quad first = network.TrainBatch(inputs, targets);
            Quad last = first;
            for (int step = 0; step < 80; step++) last = network.TrainBatch(inputs, targets);

            Assert.True(last < first, $"loss {first} -> {last}");
            HashSet<string> changed = Changed(before, Snapshot(network));
            Assert.Equal(network.Tensors.Where(x => x.Trainable).Select(x => x.Name).ToHashSet(), changed);
            Assert.Equal(2, changed.Count);
        }

        [Fact]
        public void Collectors_CannotBeFrozenOnTheirOwn()
        {
            var master = new ArrayOptimizer(OptimizerTypes.Adam, 3);
            ArrayOptimizer collector = ArrayOptimizer.Collector(master);
            master.Frozen = true;
            Assert.True(collector.Frozen);
            Assert.Throws<InvalidOperationException>(() => collector.Frozen = false);
        }
    }
}
