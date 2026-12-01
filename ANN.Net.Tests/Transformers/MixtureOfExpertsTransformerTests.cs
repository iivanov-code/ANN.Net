using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Compact;
using ANN.Net.Experts;
using ANN.Net.Transformers;
using Xunit;

namespace ANN.Net.Tests.Transformers
{
    /// <summary>
    /// Transformers whose feed-forward sub-layers are mixtures of experts (<see cref="FeedForwardType.MixtureOfExperts"/>)
    /// </summary>
    public class MixtureOfExpertsTransformerTests
    {
        private const int Dimension = 6;

        private static MixtureOfExpertsFeedForward Layer(int experts, int k, float balancing, List<LearningRateOptimizer> optimizers = null)
        {
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(5);
            return new MixtureOfExpertsFeedForward(Dimension, 5, experts, k, balancing, ActivationTypes.HyperbolicTangens, OptimizerTypes.Normal,
                                                   WeightInitType.Xavier, optimizers ?? new List<LearningRateOptimizer>());
        }

        private static TransformerSettings Settings(FeedForwardType feedForward = FeedForwardType.MixtureOfExperts, int experts = 4, int k = 2,
                                                    int feedForwardDimension = 12, OptimizerTypes optimizer = OptimizerTypes.Adam) => new TransformerSettings
        {
            InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = (ushort)feedForwardDimension, LayersCount = 2, OutputDimension = 4,
            MaxSequenceLength = 8, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = optimizer, Seed = 3,
            FeedForwardType = feedForward, ExpertsCount = (ushort)experts, ExpertsPerToken = (ushort)k, LoadBalancingWeight = 0.01f
        };

        private static void Rate(IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
        }

        private static Quad[][] Sequence(int length, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, 4).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static Quad[][] Targets(int length, int seed) => Enumerable.Range(0, length).Select(t =>
        {
            var target = new Quad[4];
            target[(seed + t) % 4] = 1;
            return target;
        }).ToArray();

        private static int[] Bits(IEnumerable<Quad> values) => values.Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void Output_IsTheGateWeightedSumOfEveryTokensExperts(int k)
        {
            MixtureOfExpertsFeedForward layer = Layer(4, k, 0.01f);
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(1), 5, Dimension);

            Quad[][] outputs = layer.Propagate(inputs);
            IReadOnlyList<Route> routes = layer.LastRoutes;
            for (int t = 0; t < inputs.Length; t++)
            {
                Assert.Equal(k, routes[t].Experts.Length);
                var expected = new double[Dimension];
                for (int n = 0; n < k; n++)
                {
                    Quad[] expert = layer.Experts[routes[t].Experts[n]].Propagate(new[] { inputs[t] })[0];
                    for (int i = 0; i < Dimension; i++) expected[i] += (double)routes[t].Gates[n] * expert[i];
                }

                for (int i = 0; i < Dimension; i++) Assert.Equal(expected[i], outputs[t][i], 5);
            }
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void InputGradients_MatchFiniteDifferences(int k)
        {
            // the load balancing gradient is not part of Σ outputs · upstream, so it is off here
            MixtureOfExpertsFeedForward layer = Layer(4, k, 0);
            var random = new Random(k);
            GradientChecker.AssertInputGradients(layer.Propagate, layer.Backpropagate,
                                                 GradientChecker.RandomSequence(random, 4, Dimension), GradientChecker.RandomSequence(random, 4, Dimension));
        }

        [Fact]
        public void BalancingLoss_IsComputedOverTheTokensOfTheSequence()
        {
            MixtureOfExpertsFeedForward layer = Layer(4, 2, 0.5f);
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(3), 6, Dimension);
            layer.Propagate(inputs);
            layer.Backpropagate(GradientChecker.RandomSequence(new Random(4), 6, Dimension));

            double expected = ExpertRouting.AddBalancingGradients(layer.LastRoutes, 4, 0.5f, inputs.Select(_ => new Quad[4]).ToList());
            Assert.Equal(expected, layer.LastLoadBalancingLoss, 5);
            Assert.True(layer.LastLoadBalancingLoss >= 0.5f * 0.999f, "The loss is at least α");
        }

        [Fact]
        public void ExpertsThatNoTokenChose_NeitherRunNorLearn()
        {
            var optimizers = new List<LearningRateOptimizer>();
            MixtureOfExpertsFeedForward layer = Layer(8, 1, 0.01f, optimizers);
            Rate(optimizers, 0.1f);
            Quad[][] inputs = GradientChecker.RandomSequence(new Random(2), 2, Dimension);
            Quad[][] before = layer.Experts.Select(e => e.Expansion.Weights.Cast<Quad>().ToArray()).ToArray();

            layer.Propagate(inputs);
            var used = new HashSet<int>(layer.LastRoutes.SelectMany(r => r.Experts));
            layer.Backpropagate(GradientChecker.RandomSequence(new Random(3), 2, Dimension));

            Assert.True(used.Count < 8);
            for (int e = 0; e < 8; e++)
            {
                bool changed = !before[e].SequenceEqual(layer.Experts[e].Expansion.Weights.Cast<Quad>());
                Assert.Equal(used.Contains(e), changed);
                Assert.Equal(used.Contains(e) ? 1 : 0, Math.Sign(layer.Usage[e]));
            }
        }

        [Fact]
        public void Transformer_HasExpertsOfTheFeedForwardSize_InEveryBlock()
        {
            var network = (TransformerNetwork)NetworkFactory.BuildTransformer(Settings(experts: 5, k: 2, feedForwardDimension: 12));
            var dense = (TransformerNetwork)NetworkFactory.BuildTransformer(Settings(FeedForwardType.Matrix, feedForwardDimension: 12));

            foreach (TransformerEncoderBlock block in network.Blocks)
            {
                var mixture = Assert.IsType<MixtureOfExpertsFeedForward>(block.FeedForward);
                Assert.Equal(5, mixture.Experts.Count);
                Assert.Equal(2, mixture.ExpertsPerToken);
                Assert.All(mixture.Experts, e => Assert.Equal(12, e.Expansion.OutputsCount));
            }

            // per block: 4 more feed-forward networks of 8·12 + 12 + 12·8 + 8 values, and a router of 8·5 + 5
            long Parameters(ISequenceNetwork n) => n.Optimizers.OfType<ANN.Net.Optimizers.ArrayOptimizer>().Sum(x => (long)x.Length);
            Assert.Equal(Parameters(dense) + (2 * ((4 * ((8 * 12) + 12 + (12 * 8) + 8)) + (8 * 5) + 5)), Parameters(network));
        }

        [Fact]
        public void BatchesOfOne_TrainExactlyLikeOneSequenceAtATime_AndThreadsDoNotMatter()
        {
            ISequenceNetwork online = NetworkFactory.BuildTransformer(Settings(experts: 6, k: 1)), batched = NetworkFactory.BuildTransformer(Settings(experts: 6, k: 1));
            Rate(online.Optimizers.Concat(batched.Optimizers), 0.02f);
            for (int step = 0; step < 6; step++)
            {
                online.Propagate(Sequence(3, step));
                Quad loss = online.Backpropagate(Targets(3, step));
                Assert.Equal((float)loss, (float)batched.TrainBatch(new[] { Sequence(3, step) }, new[] { Targets(3, step) }));
            }

            Assert.Equal(Bits(online.Propagate(Sequence(4, 99)).SelectMany(x => x)), Bits(batched.Propagate(Sequence(4, 99)).SelectMany(x => x)));

            ISequenceNetwork one = NetworkFactory.BuildTransformer(Settings()), many = NetworkFactory.BuildTransformer(Settings());
            Rate(one.Optimizers.Concat(many.Optimizers), 0.02f);
            var sequences = Enumerable.Range(0, 8).Select(i => Sequence(3 + (i % 3), i)).ToList();
            var targets = Enumerable.Range(0, 8).Select(i => Targets(3 + (i % 3), i)).ToList();
            for (int step = 0; step < 3; step++)
            {
                one.TrainBatch(sequences, targets, new BatchOptions { MaxDegreeOfParallelism = 1, ChunkSize = 2 });
                many.TrainBatch(sequences, targets, new BatchOptions { MaxDegreeOfParallelism = 4, ChunkSize = 2 });
            }

            Assert.Equal(Bits(one.Propagate(Sequence(5, 7)).SelectMany(x => x)), Bits(many.Propagate(Sequence(5, 7)).SelectMany(x => x)));
        }

        [Fact]
        public void CompactTransformer_RoutesAndComputesLikeTheNetwork_AndSavesAndLoads()
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(Settings(experts: 4, k: 2));
            Rate(network.Optimizers, 0.02f);
            for (int step = 0; step < 10; step++)
            {
                network.Propagate(Sequence(5, step));
                network.Backpropagate(Targets(5, step));
            }

            ICompactSequenceNetwork compact = NetworkCompactor.CompactSequence(network);
            using var stream = new MemoryStream();
            CompactNetworkSerializer.Save(compact, stream);
            stream.Position = 0;
            ICompactSequenceNetwork loaded = CompactNetworkSerializer.LoadSequence(stream);

            for (int seed = 0; seed < 5; seed++)
            {
                Quad[][] sequence = Sequence(6, 50 + seed);
                float[] expected = network.Propagate(sequence).SelectMany(x => x).Select(x => (float)x).ToArray();
                foreach (ICompactSequenceNetwork candidate in new[] { compact, loaded })
                {
                    float[] actual = candidate.Propagate(sequence).SelectMany(x => x).Select(x => (float)x).ToArray();
                    Assert.True(expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max() < 1e-4, "Compact outputs differ");
                }
            }
        }

        /// <summary>
        /// Every token carries a tag (one of four) and a value, and its target class depends on the value in a different way
        /// for every tag; a mixture of 4 experts of 6 hidden values, one per token, does the same work per token as a dense
        /// feed-forward network of 6 hidden values but has four times its feed-forward weights
        /// </summary>
        [Fact]
        public void MixtureOfExperts_LearnsAtLeastAsWellAsADenseNetworkOfTheSameWorkPerToken()
        {
            var random = new Random(4);
            Quad[] Token(int tag, float value)
            {
                var token = new Quad[4];
                token[tag] = 1;
                token[(tag + 1) % 4] = value;
                return token;
            }

            int Class(int tag, float value) => tag switch
            {
                0 => value > 0 ? 0 : 1,
                1 => Math.Abs(value) > 0.5f ? 2 : 3,
                2 => value > 0.3f ? 1 : 2,
                _ => value < -0.3f ? 3 : 0,
            };

            var data = Enumerable.Range(0, 60).Select(_ =>
            {
                var tags = Enumerable.Range(0, 6).Select(_ => random.Next(4)).ToArray();
                var values = tags.Select(_ => (float)((random.NextDouble() * 2) - 1)).ToArray();
                Quad[][] sequence = tags.Select((tag, i) => Token(tag, values[i])).ToArray();
                Quad[][] target = tags.Select((tag, i) =>
                {
                    var oneHot = new Quad[4];
                    oneHot[Class(tag, values[i])] = 1;
                    return oneHot;
                }).ToArray();
                return (sequence, target);
            }).ToList();

            double Loss(FeedForwardType type)
            {
                TransformerSettings settings = Settings(type, experts: 4, k: 1, feedForwardDimension: 6);
                settings.UseCausalMask = false;
                ISequenceNetwork network = NetworkFactory.BuildTransformer(settings);
                Rate(network.Optimizers, 0.01f);
                for (int epoch = 0; epoch < 40; epoch++)
                {
                    foreach ((Quad[][] sequence, Quad[][] target) in data)
                    {
                        network.Propagate(sequence);
                        network.Backpropagate(target);
                    }
                }

                return data.Sum(x =>
                {
                    network.Propagate(x.sequence);
                    return (double)network.Backpropagate(x.target);
                }) / data.Count;
            }

            double dense = Loss(FeedForwardType.Matrix), mixture = Loss(FeedForwardType.MixtureOfExperts);
            Assert.True(mixture <= dense * 1.05, $"Cross entropy per sequence: mixture {mixture}, dense {dense}");
        }

        [Fact]
        public void LanguageModel_WithExperts_LearnsThePeriodicLanguage()
        {
            var tokenizer = new LanguageModels.WordTokenizer();
            TransformerSettings settings = Settings(experts: 4, k: 2, feedForwardDimension: 16, optimizer: OptimizerTypes.Normal);
            settings.InputDimension = 6;
            settings.OutputDimension = 6;
            ISequenceNetwork network = NetworkFactory.BuildTransformer(settings);
            Rate(network.Optimizers, 0.05f);
            ILanguageModel model = NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 6, ShuffleWindows = false, Seed = 1 }, tokenizer, network);
            var corpus = new List<int[]>
            {
                tokenizer.Encode("a b c d a b c d"), tokenizer.Encode("b c d a b c d a"),
                tokenizer.Encode("c d a b c d a b"), tokenizer.Encode("d a b c d a b c")
            };

            for (int epoch = 0; epoch < 150; epoch++) model.Train(corpus);

            Assert.True(model.Perplexity(corpus) < 3, $"Perplexity {model.Perplexity(corpus)}");
            Assert.Equal(new[] { LanguageModels.WordTokenizer.D }, model.Generate(tokenizer.Encode("a b c"), new GenerationSettings { Temperature = 0, MaxNewTokens = 1 }));
        }

        [Fact]
        public void InvalidSettings_AreRejected()
        {
            TransformerSettings Bad(Action<TransformerSettings> change)
            {
                TransformerSettings settings = Settings();
                change(settings);
                return settings;
            }

            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildTransformer(Bad(s => s.ExpertsCount = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildTransformer(Bad(s => s.ExpertsPerToken = 0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildTransformer(Bad(s => s.ExpertsPerToken = 5)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildTransformer(Bad(s => s.LoadBalancingWeight = -1)));
            // the expert settings do not matter for a dense feed-forward network
            NetworkFactory.BuildTransformer(Bad(s => { s.FeedForwardType = FeedForwardType.Matrix; s.ExpertsCount = 0; }));
        }
    }
}
