using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Hopfield;
using Xunit;

namespace ANN.Net.Tests.Hopfield
{
    /// <summary>
    /// Classic and modern Hopfield networks and the trainable Hopfield layer
    /// </summary>
    public class HopfieldNetworkTests
    {
        private static Quad[][] Patterns(int count, int size, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, size).Select(_ => (Quad)((random.Next(2) * 2) - 1)).ToArray()).ToArray();
        }

        private static Quad[] Noisy(Quad[] pattern, double flips, Random random) => pattern.Select(x => random.NextDouble() < flips ? -x : x).ToArray();

        private static Quad[] Signs(IEnumerable<Quad> values) => values.Select(x => (Quad)(x > 0 ? 1 : -1)).ToArray();

        private static IHopfieldNetwork Classic(int size, HopfieldLearningRule rule = HopfieldLearningRule.Hebbian, HopfieldUpdate update = HopfieldUpdate.Asynchronous, int sweeps = 100) =>
            NetworkFactory.BuildHopfieldNetwork(new HopfieldNetworkSettings { Size = size, LearningRule = rule, Update = update, MaxSweeps = sweeps, Seed = 1 });

        private static int Recalled(IHopfieldNetwork network, Quad[][] patterns, double flips, int seed)
        {
            var random = new Random(seed);
            return patterns.Count(p => network.Recall(Noisy(p, flips, random)).State.SequenceEqual(p));
        }

        // classic

        [Fact]
        public void Classic_RecallsStoredPatterns_FromNoisyAndHalfMissingCues()
        {
            Quad[][] patterns = Patterns(5, 64, 1);
            IHopfieldNetwork network = Classic(64);
            network.Store(patterns);
            Assert.Equal(5, network.PatternCount);

            var random = new Random(2);
            foreach (Quad[] pattern in patterns)
            {
                HopfieldRecall recall = network.Recall(Noisy(pattern, 0.15, random));
                Assert.True(recall.Converged);
                Assert.Equal(pattern, recall.State);
                Assert.Equal((float)network.Energy(pattern), (float)recall.Energy);

                // only the first half is known; the second half settles to the stored pattern
                Quad?[] half = pattern.Select((x, i) => i < 32 ? (Quad?)x : null).ToArray();
                Assert.Equal(pattern, network.Recall(half).State);
            }

            // patterns of 0 and 1 work too: 0 counts as -1
            Assert.Equal(patterns[0], network.Recall(patterns[0].Select(x => (Quad)(x > 0 ? 1 : 0)).ToArray()).State);
        }

        [Fact]
        public void Classic_HebbianWeights_AreSymmetricWithoutSelfConnections()
        {
            Quad[][] patterns = Patterns(3, 10, 3);
            var network = (HopfieldNetwork)Classic(10);
            network.Store(patterns);
            for (int i = 0; i < 10; i++)
            {
                Assert.Equal(0, network.Weights[(i * 10) + i]);
                for (int j = 0; j < 10; j++)
                {
                    double expected = i == j ? 0 : patterns.Sum(p => (double)p[i] * p[j]) / 10;
                    Assert.Equal(expected, network.Weights[(i * 10) + j], 10);
                    Assert.Equal(network.Weights[(j * 10) + i], network.Weights[(i * 10) + j], 10);
                }
            }
        }

        [Theory]
        [InlineData(HopfieldLearningRule.Hebbian)]
        [InlineData(HopfieldLearningRule.Storkey)]
        public void Classic_AsynchronousRecall_NeverRaisesTheEnergy(HopfieldLearningRule rule)
        {
            IHopfieldNetwork network = Classic(60, rule, sweeps: 1);
            network.Store(Patterns(8, 60, 4));
            var random = new Random(5);
            for (int trial = 0; trial < 10; trial++)
            {
                Quad[] state = Patterns(1, 60, 100 + trial)[0];
                double energy = network.Energy(state);
                for (int sweep = 0; sweep < 15; sweep++)
                {
                    state = network.Recall(state).State;
                    double next = network.Energy(state);
                    Assert.True(next <= energy + 1e-9, $"Energy rose from {energy} to {next}");
                    energy = next;
                }
            }
        }

        [Fact]
        public void Classic_SynchronousRecall_CanSwingBetweenTwoStates()
        {
            // one stored pattern 1 -1 makes the two units oppose each other; from 1 1 both flip together forever
            IHopfieldNetwork synchronous = Classic(2, update: HopfieldUpdate.Synchronous);
            synchronous.Store(1, -1);
            Assert.False(synchronous.Recall(1, 1).Converged);

            IHopfieldNetwork asynchronous = Classic(2);
            asynchronous.Store(1, -1);
            HopfieldRecall settled = asynchronous.Recall(1, 1);
            Assert.True(settled.Converged);
            Assert.Equal(0, settled.State.Sum(x => (float)x));
        }

        /// <summary>
        /// 100 units: Hebb's rule fails beyond about 0.14 N patterns, Storkey's rule holds more, and a modern network
        /// recalls twice as many patterns as it has units
        /// </summary>
        [Fact]
        public void Capacity_HebbianBreaksDownNearPoint14N_StorkeyHoldsMore_ModernFarMore()
        {
            const int units = 100;
            Quad[][] few = Patterns(10, units, 7), many = Patterns(20, units, 7);

            IHopfieldNetwork hebbianFew = Classic(units);
            hebbianFew.Store(few);
            Assert.Equal(10, Recalled(hebbianFew, few, 0.1, 2));

            IHopfieldNetwork hebbianMany = Classic(units), storkeyMany = Classic(units, HopfieldLearningRule.Storkey);
            hebbianMany.Store(many);
            storkeyMany.Store(many);
            int hebbian = Recalled(hebbianMany, many, 0.1, 2), storkey = Recalled(storkeyMany, many, 0.1, 2);
            Assert.True(hebbian <= 8 && storkey >= 19, $"20 patterns: Hebbian recalls {hebbian}, Storkey {storkey}");

            IModernHopfieldNetwork modern = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = units });
            Quad[][] lots = Patterns(200, units, 9);
            modern.Store(lots);
            var random = new Random(3);
            int retrieved = lots.Count(p => Signs(modern.Retrieve(Noisy(p, 0.2, random))).SequenceEqual(p));
            Assert.True(retrieved >= 195, $"Modern: {retrieved} of 200 patterns from 20% noise");
        }

        // modern

        [Fact]
        public void Modern_RetrievalIsTheAttentionUpdate()
        {
            var random = new Random(6);
            Quad[][] patterns = Enumerable.Range(0, 6).Select(_ => Enumerable.Range(0, 5).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
            IModernHopfieldNetwork network = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 5, Beta = 2.5f });
            network.Store(patterns);
            Quad[] query = { 0.3f, -0.7f, 0.2f, 0.9f, -0.1f };

            double[] scores = patterns.Select(p => 2.5 * p.Zip(query, (a, b) => (double)a * b).Sum()).ToArray();
            double max = scores.Max();
            double[] weights = scores.Select(s => Math.Exp(s - max)).ToArray();
            double sum = weights.Sum();
            Quad[] attention = network.Attention(query);
            Quad[] retrieved = network.Retrieve(query);
            for (int m = 0; m < 6; m++) Assert.Equal(weights[m] / sum, attention[m], 5);
            for (int i = 0; i < 5; i++) Assert.Equal(Enumerable.Range(0, 6).Sum(m => weights[m] / sum * patterns[m][i]), retrieved[i], 5);
        }

        [Fact]
        public void Modern_EveryStepLowersTheEnergy_AndPartialQueriesRetrieveWholePatterns()
        {
            var random = new Random(7);
            Quad[][] patterns = Enumerable.Range(0, 10).Select(_ => Enumerable.Range(0, 8).Select(_ => (Quad)((random.NextDouble() * 4) - 2)).ToArray()).ToArray();
            IModernHopfieldNetwork network = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 8, Beta = 0.3f });
            network.Store(patterns);
            Quad[] state = Enumerable.Range(0, 8).Select(_ => (Quad)((random.NextDouble() * 6) - 3)).ToArray();
            double energy = network.Energy(state);
            for (int step = 0; step < 10; step++)
            {
                state = network.Retrieve(state);
                double next = network.Energy(state);
                Assert.True(next <= energy + 1e-6, $"Energy rose from {energy} to {next}");
                energy = next;
            }

            IModernHopfieldNetwork sharp = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 64, Beta = 1 });
            Quad[][] stored = Patterns(40, 64, 8);
            sharp.Store(stored);
            foreach (Quad[] pattern in stored)
            {
                Quad?[] half = pattern.Select((x, i) => i % 2 == 0 ? (Quad?)x : null).ToArray();
                Assert.Equal(pattern, Signs(sharp.Retrieve(half)));
            }
        }

        // layer

        private static HopfieldLayer Layer(int input, int memory, int output = 0, OptimizerTypes optimizer = OptimizerTypes.Normal, float beta = 1.5f, int seed = 1) =>
            (HopfieldLayer)NetworkFactory.BuildHopfieldLayer(new HopfieldLayerSettings
            {
                InputSize = input, MemorySize = memory, OutputSize = output, Beta = beta, OptimizerType = optimizer, Seed = seed
            });

        private static double Loss(IVectorNetwork network, Quad[] x, Quad[] c) => network.Propagate(x).Zip(c, (y, w) => (double)y * w).Sum();

        [Theory]
        [InlineData(0)]
        [InlineData(3)]
        public void Layer_GradientsMatchFiniteDifferences(int outputSize)
        {
            HopfieldLayer layer = Layer(4, 5, outputSize);
            Quad[] x = { 0.4f, -0.9f, 0.2f, 0.7f };
            Quad[] c = Enumerable.Range(0, layer.OutputSize).Select(i => (Quad)(0.5f - (0.3f * i))).ToArray();
            const float step = 1e-3f;

            foreach (LearningRateOptimizer optimizer in layer.Optimizers) optimizer.LearningRate = 0;
            layer.Propagate(x);
            Quad[] analytic = layer.BackpropagateGradient(c);
            for (int i = 0; i < x.Length; i++)
            {
                Quad[] plus = (Quad[])x.Clone(), minus = (Quad[])x.Clone();
                plus[i] += step;
                minus[i] -= step;
                Assert.Equal((Loss(layer, plus, c) - Loss(layer, minus, c)) / (2 * step), analytic[i], 3);
            }

            // parameter gradients: one plain gradient step with learning rate 1 moves every value by its gradient
            foreach (Quad[] parameters in new[] { layer.Keys, layer.ValueArray }.Where(p => p != null))
            {
                var numeric = new double[parameters.Length];
                for (int k = 0; k < parameters.Length; k++)
                {
                    Quad original = parameters[k];
                    parameters[k] = original + step;
                    double plus = Loss(layer, x, c);
                    parameters[k] = original - step;
                    double minus = Loss(layer, x, c);
                    parameters[k] = original;
                    numeric[k] = (plus - minus) / (2 * step);
                }

                Quad[] before = (Quad[])parameters.Clone();
                foreach (LearningRateOptimizer optimizer in layer.Optimizers) optimizer.LearningRate = 1;
                layer.Propagate(x);
                layer.BackpropagateGradient(c);
                for (int k = 0; k < parameters.Length; k++) Assert.Equal(numeric[k], (double)before[k] - parameters[k], 3);

                // put the values back for the next array
                before.CopyTo(parameters, 0);
                foreach (LearningRateOptimizer optimizer in layer.Optimizers) optimizer.LearningRate = 0;
            }
        }

        /// <summary>
        /// Four clusters, one label each: every cluster gets a stored pattern of its own, whose value learns its label
        /// </summary>
        [Fact]
        public void Layer_LearnsPrototypesOfClusters()
        {
            var random = new Random(9);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            (double X, double Y)[] centres = { (1.5, 1.5), (-1.5, 1.5), (-1.5, -1.5), (1.5, -1.5) };
            var data = Enumerable.Range(0, 400).Select(i =>
            {
                int label = i % 4;
                return (Input: new Quad[] { (Quad)(centres[label].X + (0.3 * Normal())), (Quad)(centres[label].Y + (0.3 * Normal())) }, Label: label);
            }).ToList();

            IHopfieldLayer layer = Layer(2, 4, 4, OptimizerTypes.Adam, beta: 2, seed: 3);
            foreach (LearningRateOptimizer optimizer in layer.Optimizers) optimizer.LearningRate = 0.02f;
            for (int epoch = 0; epoch < 60; epoch++)
            {
                foreach ((Quad[] input, int label) in data.OrderBy(_ => random.Next()))
                {
                    layer.Propagate(input);
                    layer.Backpropagate(Enumerable.Range(0, 4).Select(k => (Quad)(k == label ? 1 : 0)).ToArray());
                }
            }

            int correct = data.Count(d =>
            {
                Quad[] output = layer.Propagate(d.Input);
                return Array.IndexOf(output, output.Max()) == d.Label;
            });
            Assert.True(correct >= 396, $"{correct} of 400 classified");

            // every cluster attends almost only to a stored pattern of its own, which points towards the cluster
            // (the scores are dot products, so a pattern learns a direction rather than a place)
            var winners = new HashSet<int>();
            foreach ((double x, double y) in centres)
            {
                layer.Propagate((Quad)x, (Quad)y);
                int winner = Enumerable.Range(0, 4).OrderByDescending(m => layer.LastAttention[m]).First();
                Assert.True(layer.LastAttention[winner] > 0.9f, $"Attention {layer.LastAttention[winner]}");
                Quad[] pattern = layer.Pattern(winner);
                double cosine = ((pattern[0] * x) + (pattern[1] * y)) / Math.Sqrt(((double)pattern[0] * pattern[0]) + ((double)pattern[1] * pattern[1])) / Math.Sqrt((x * x) + (y * y));
                Assert.True(cosine > 0.8, $"Cosine between the pattern and its cluster {cosine}");
                winners.Add(winner);
            }

            Assert.Equal(4, winners.Count);
        }

        [Fact]
        public void AllThree_SaveAndLoad()
        {
            T RoundTrip<T>(INetwork network)
            {
                using var stream = new MemoryStream();
                ((ANNetwork)network).Save(stream);
                stream.Position = 0;
                return Assert.IsAssignableFrom<T>(ANNetwork.Load(stream));
            }

            Quad[][] patterns = Patterns(4, 30, 10);
            IHopfieldNetwork classic = Classic(30, HopfieldLearningRule.Storkey, HopfieldUpdate.Synchronous, 40);
            classic.Store(patterns);
            var loadedClassic = RoundTrip<IHopfieldNetwork>(classic);
            Assert.Equal(4, loadedClassic.PatternCount);
            Assert.Equal(HopfieldLearningRule.Storkey, loadedClassic.LearningRule);
            Assert.Equal(HopfieldUpdate.Synchronous, loadedClassic.Update);
            Assert.Equal(((HopfieldNetwork)classic).Weights, ((HopfieldNetwork)loadedClassic).Weights);

            IModernHopfieldNetwork modern = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 30, Beta = 0.7f });
            modern.Store(patterns);
            var loadedModern = RoundTrip<IModernHopfieldNetwork>(modern);
            Assert.Equal(0.7f, loadedModern.Beta);
            Assert.Equal(modern.Retrieve(patterns[1]).Select(x => (float)x), loadedModern.Retrieve(patterns[1]).Select(x => (float)x));

            HopfieldLayer layer = Layer(3, 4, 2, OptimizerTypes.Adam);
            foreach (LearningRateOptimizer optimizer in layer.Optimizers) optimizer.LearningRate = 0.03f;
            layer.Propagate(0.1f, 0.2f, 0.3f);
            layer.Backpropagate(1, 0);
            var loadedLayer = RoundTrip<IHopfieldLayer>(layer);
            Assert.Equal(layer.Propagate(0.5f, -0.2f, 0.9f).Select(x => (float)x), loadedLayer.Propagate(0.5f, -0.2f, 0.9f).Select(x => (float)x));
            Assert.Equal(0.03f, ((HopfieldLayer)loadedLayer).LearningRate);

            // the layer is a vector network and saves inside nested networks
            INestedNetwork nested = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 3, Nodes = { new NestedNode(1, Layer(3, 4), NestedNetworkSettings.InputNode) }, Outputs = { 1 }
            });
            var reloaded = RoundTrip<INestedNetwork>(nested);
            Assert.Equal(nested.Propagate(0.1f, 0.5f, -0.4f).Select(x => (float)x), reloaded.Propagate(0.1f, 0.5f, -0.4f).Select(x => (float)x));
        }

        [Fact]
        public void InvalidUse_IsRejected()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildHopfieldNetwork(new HopfieldNetworkSettings { Size = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 3, Beta = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildHopfieldLayer(new HopfieldLayerSettings { InputSize = 2, MemorySize = 0 }));

            IHopfieldNetwork classic = Classic(4);
            Assert.Throws<ArgumentException>(() => classic.Store(1, -1));
            Assert.Throws<ArgumentException>(() => classic.Recall(new Quad?[3]));
            Assert.Throws<NotSupportedException>(() => classic.Backpropagate(1, 1, 1, 1));

            IModernHopfieldNetwork modern = NetworkFactory.BuildModernHopfieldNetwork(new ModernHopfieldNetworkSettings { PatternSize = 3 });
            Assert.Throws<InvalidOperationException>(() => modern.Retrieve(new Quad[3]));
            modern.Store(1, 0, 1);
            Assert.Throws<ArgumentOutOfRangeException>(() => modern.Retrieve(new Quad[3], 0));
            Assert.Throws<NotSupportedException>(() => modern.Backpropagate(1, 1, 1));
            Assert.Throws<NotSupportedException>(() => NetworkCompactor.Compact(classic));
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(modern));
        }
    }
}
