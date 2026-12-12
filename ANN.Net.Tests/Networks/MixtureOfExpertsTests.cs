using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Experts;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Top-k routing and mixtures of experts built by <see cref="NetworkFactory.BuildMixtureOfExperts"/>
    /// </summary>
    public class MixtureOfExpertsTests
    {
        private static IMatrixNetwork Dense(int inputs, int outputs, int seed, int hidden = 6, ActivationTypes output = ActivationTypes.Identity,
                                            OptimizerTypes optimizer = OptimizerTypes.Adam)
        {
            var settings = new NetworkSettings
            {
                Seed = seed,
                LossType = LossFunctionTypes.Squared,
                IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = output, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier }
            };
            return hidden == 0
                ? NetworkFactory.BuildMatrixFFN(settings)
                : NetworkFactory.BuildMatrixFFN(settings, new RecurrentLayerSettings
                {
                    NeuronsCount = (ushort)hidden, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                    ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
                });
        }

        private static IMixtureOfExpertsNetwork Mixture(int experts, int k, float balancing, int seed = 1, int inputs = 2, int outputs = 1, int hidden = 6,
                                                        OptimizerTypes optimizer = OptimizerTypes.Adam)
        {
            var settings = new MixtureOfExpertsSettings
            {
                Gate = Dense(inputs, experts, seed, hidden: 0, optimizer: optimizer),
                ExpertsPerInput = k,
                LoadBalancingWeight = balancing
            };
            for (int i = 0; i < experts; i++) settings.Experts.Add(Dense(inputs, outputs, seed + 10 + i, hidden, optimizer: optimizer));
            return NetworkFactory.BuildMixtureOfExperts(settings);
        }

        private static void SetLearningRate(IVectorNetwork network, float rate)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
        }

        [Fact]
        public void Choose_TakesTheMostLikelyExperts_InIndexOrder_AndTheLowerIndexOnATie()
        {
            Route top2 = ExpertRouting.Choose(new Quad[] { 0.5f, 2, -1, 1.5f }, 2);
            Assert.Equal(new[] { 1, 3 }, top2.Experts);
            double e1 = Math.Exp(2), e3 = Math.Exp(1.5);
            Assert.Equal(e1 / (e1 + e3), top2.Gates[0], 5);
            Assert.Equal(e3 / (e1 + e3), top2.Gates[1], 5);
            Assert.Equal(1f, top2.Probabilities.Sum(x => (float)x), 5);

            Route top1 = ExpertRouting.Choose(new Quad[] { 0.5f, 2, -1, 1.5f }, 1);
            Assert.Equal(new[] { 1 }, top1.Experts);
            Assert.Equal((float)top1.Probabilities[1], (float)top1.Gates[0]);

            Assert.Equal(new[] { 0, 2 }, ExpertRouting.Choose(new Quad[] { 1, 0, 1, 1 }, 2).Experts);
        }

        /// <summary>
        /// L = Σ aₙ gₙ for fixed a, as a function of the logits, against central differences; the steps are too small to
        /// change which experts are chosen
        /// </summary>
        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void GateGradients_MatchFiniteDifferences(int k)
        {
            Quad[] logits = { 0.3f, -0.8f, 1.1f, 0.6f, -0.2f };
            double[] a = { 0.7, -1.3, 0.4 };
            double Loss(Quad[] z)
            {
                Route r = ExpertRouting.Choose(z, k);
                return Enumerable.Range(0, k).Sum(n => a[n] * (double)r.Gates[n]);
            }

            var analytic = new Quad[logits.Length];
            ExpertRouting.AddGateGradients(ExpertRouting.Choose(logits, k), a.AsSpan(0, k), analytic);
            for (int j = 0; j < logits.Length; j++)
            {
                const float step = 1e-3f;
                Quad[] plus = (Quad[])logits.Clone(), minus = (Quad[])logits.Clone();
                plus[j] += step;
                minus[j] -= step;
                Assert.Equal((Loss(plus) - Loss(minus)) / (2 * step), analytic[j], 3);
            }
        }

        [Fact]
        public void BalancingLoss_IsTheWeightWhenBalanced_AndItsGradientMatchesFiniteDifferences()
        {
            // four inputs spread over four experts with uniform probabilities: f = P = 1/4, loss = α
            var uniform = Enumerable.Range(0, 4).Select(i => ExpertRouting.Choose(new Quad[] { 0, 0, 0, 0 }, 1)).ToList();
            var balancedRoutes = Enumerable.Range(0, 4).Select(i => new Route(new[] { i }, new Quad[] { 0.25f }, uniform[i].Probabilities)).ToList();
            Assert.Equal(0.3, ExpertRouting.AddBalancingGradients(balancedRoutes, 4, 0.3f, Enumerable.Range(0, 4).Select(_ => new Quad[4]).ToList()), 5);

            Quad[][] logits = { new Quad[] { 0.3f, 1.2f, -0.5f }, new Quad[] { 0.9f, 0.1f, 0.4f }, new Quad[] { -0.7f, 0.2f, 1.5f } };
            const float alpha = 0.5f;
            double Loss(Quad[][] z) => ExpertRouting.AddBalancingGradients(z.Select(x => ExpertRouting.Choose(x, 2)).ToList(), 3, alpha, z.Select(x => new Quad[3]).ToList());

            var analytic = logits.Select(_ => new Quad[3]).ToList();
            ExpertRouting.AddBalancingGradients(logits.Select(x => ExpertRouting.Choose(x, 2)).ToList(), 3, alpha, analytic);
            for (int t = 0; t < 3; t++)
            {
                for (int j = 0; j < 3; j++)
                {
                    const float step = 1e-3f;
                    Quad[][] plus = logits.Select(x => (Quad[])x.Clone()).ToArray(), minus = logits.Select(x => (Quad[])x.Clone()).ToArray();
                    plus[t][j] += step;
                    minus[t][j] -= step;
                    Assert.Equal((Loss(plus) - Loss(minus)) / (2 * step), analytic[t][j], 3);
                }
            }
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void Output_IsTheGateWeightedSumOfTheChosenExperts(int k)
        {
            IMixtureOfExpertsNetwork network = Mixture(4, k, 0.01f, outputs: 3);
            Quad[] x = { 0.4f, -0.9f };

            Quad[] output = network.Propagate(x);
            Assert.Equal(k, network.LastExperts.Count);
            var expected = new double[3];
            for (int n = 0; n < k; n++)
            {
                Quad[] expert = network.Experts[network.LastExperts[n]].Propagate(x);
                for (int i = 0; i < 3; i++) expected[i] += (double)network.LastGates[n] * expert[i];
            }

            for (int i = 0; i < 3; i++) Assert.Equal(expected[i], output[i], 5);
            if (k > 1) Assert.Equal(1f, network.LastGates.Sum(g => (float)g), 5);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void InputGradient_MatchesFiniteDifferences(int k)
        {
            IMixtureOfExpertsNetwork network = Mixture(4, k, 0, outputs: 2, optimizer: OptimizerTypes.Normal);
            SetLearningRate(network, 0);
            Quad[] x = { 0.35f, -0.6f };
            Quad[] c = { 0.8f, -1.1f };
            double Loss(Quad[] input) => network.Propagate(input).Zip(c, (y, w) => (double)y * w).Sum();

            network.Propagate(x);
            Quad[] analytic = network.BackpropagateGradient(c);
            for (int i = 0; i < x.Length; i++)
            {
                const float step = 1e-3f;
                Quad[] plus = (Quad[])x.Clone(), minus = (Quad[])x.Clone();
                plus[i] += step;
                minus[i] -= step;
                Assert.Equal((Loss(plus) - Loss(minus)) / (2 * step), analytic[i], 3);
            }
        }

        [Fact]
        public void OnlyTheChosenExpertsLearn()
        {
            IMixtureOfExpertsNetwork network = Mixture(4, 1, 0.01f);
            SetLearningRate(network, 0.05f);
            Quad[] x = { 0.2f, 0.7f };
            Quad[][] before = network.Experts.Select(e => (Quad[])e.Propagate(x).Clone()).ToArray();

            network.Propagate(x);
            int chosen = network.LastExperts[0];
            network.Backpropagate(3);

            for (int e = 0; e < 4; e++)
            {
                bool changed = network.Experts[e].Propagate(x)[0] != before[e][0];
                Assert.Equal(e == chosen, changed);
            }

            Assert.Equal(1, network.ExpertUsage.Sum());
        }

        /// <summary>
        /// The target depends on the sign of the first input in two different ways; each expert is too small to learn
        /// both, so the gate has to send the two halves to different experts
        /// </summary>
        [Fact]
        public void Gate_LearnsToSendDifferentRegionsToDifferentExperts()
        {
            float Target(float a, float b) => a > 0 ? MathF.Sin(3 * b) : (b * b) - 0.5f;
            var random = new Random(1);
            var samples = Enumerable.Range(0, 400).Select(_ => ((float)((random.NextDouble() * 2) - 1), (float)((random.NextDouble() * 2) - 1))).ToArray();

            IMixtureOfExpertsNetwork network = Mixture(4, 1, 0.01f, hidden: 4);
            SetLearningRate(network, 0.01f);
            double Error() => samples.Take(200).Average(s => Math.Pow(network.Propagate(s.Item1, s.Item2)[0] - Target(s.Item1, s.Item2), 2));
            double before = Error();
            for (int epoch = 0; epoch < 60; epoch++)
            {
                foreach ((float a, float b) in samples.OrderBy(_ => random.Next()))
                {
                    network.Propagate(a, b);
                    network.Backpropagate(Target(a, b));
                }
            }

            double after = Error();
            Assert.True(after < 0.02 && after < before / 10, $"Mean squared error {after}, before training {before}");

            // the experts specialise: almost every input goes to an expert that serves mainly its own half
            var left = new int[4];
            var right = new int[4];
            foreach ((float a, float b) in samples.Where(s => Math.Abs(s.Item1) > 0.2f))
            {
                network.Propagate(a, b);
                (a > 0 ? right : left)[network.LastExperts[0]]++;
            }

            double purity = Enumerable.Range(0, 4).Sum(e => Math.Max(left[e], right[e])) / (double)(left.Sum() + right.Sum());
            Assert.True(purity > 0.9, $"Left half: {string.Join(", ", left)}; right half: {string.Join(", ", right)}");
        }

        [Fact]
        public void LoadBalancing_SpreadsTheInputsOverTheExperts()
        {
            // the gate starts out sending nearly every input to expert 0; every expert could learn the whole task
            double ShareOfExpertZero(float alpha)
            {
                IMixtureOfExpertsNetwork network = Mixture(4, 1, alpha, seed: 3, hidden: 6);
                ((Matrix.MatrixNetwork)network.Gate).Layers[^1].Bias[0] += 4;
                SetLearningRate(network, 0.02f);
                var random = new Random(2);
                for (int i = 0; i < 4000; i++)
                {
                    float a = (float)((random.NextDouble() * 2) - 1), b = (float)((random.NextDouble() * 2) - 1);
                    network.Propagate(a, b);
                    network.Backpropagate(a * b);
                }

                network.ResetUsage();
                for (int i = 0; i < 1000; i++) network.Propagate((float)((random.NextDouble() * 2) - 1), (float)((random.NextDouble() * 2) - 1));
                return network.ExpertUsage[0] / 1000.0;
            }

            double free = ShareOfExpertZero(0), balanced = ShareOfExpertZero(1);
            Assert.True(free > 0.8 && balanced < 0.5, $"Share of expert 0: {free} without balancing, {balanced} with");
        }

        [Fact]
        public void SavedNetwork_LoadsWithItsExpertsAndRouting()
        {
            IMixtureOfExpertsNetwork network = Mixture(3, 2, 0.05f, outputs: 2);
            SetLearningRate(network, 0.02f);
            for (int i = 0; i < 20; i++)
            {
                network.Propagate((Quad)(i / 20f), 0.3f);
                network.Backpropagate(0.5f, -0.5f);
            }

            using var stream = new MemoryStream();
            ((ANNetwork)network).Save(stream);
            stream.Position = 0;
            var loaded = Assert.IsAssignableFrom<IMixtureOfExpertsNetwork>(ANNetwork.Load(stream));

            Assert.Equal(2, loaded.ExpertsPerInput);
            Assert.Equal(0.05f, loaded.LoadBalancingWeight);
            Assert.Equal(3, loaded.Experts.Count);
            Assert.Equal(network.ParameterCount, loaded.ParameterCount);
            Quad[] x = { 0.45f, -0.2f };
            Assert.Equal(network.Propagate(x).Select(v => (float)v), loaded.Propagate(x).Select(v => (float)v));
            Assert.Equal(network.LastExperts, loaded.LastExperts);
            Assert.Equal(((MixtureOfExpertsNetwork)network).RunningShares, ((MixtureOfExpertsNetwork)loaded).RunningShares);
        }

        [Fact]
        public void Mixture_InsideANestedNetwork_TrainsSavesAndLoads()
        {
            INestedNetwork nested = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 2,
                Nodes =
                {
                    new NestedNode(1, Mixture(3, 1, 0.01f, outputs: 4), NestedNetworkSettings.InputNode),
                    new NestedNode(2, Dense(4, 1, 7), 1),
                },
                Outputs = { 2 },
            });
            SetLearningRate(nested, 0.01f);
            nested.Propagate(0.1f, 0.2f);
            nested.Backpropagate(1);

            using var stream = new MemoryStream();
            ((ANNetwork)nested).Save(stream);
            stream.Position = 0;
            var loaded = (INestedNetwork)ANNetwork.Load(stream);
            Assert.IsAssignableFrom<IMixtureOfExpertsNetwork>(loaded.Nodes[1]);
            Assert.Equal((float)nested.Propagate(0.3f, -0.4f)[0], (float)loaded.Propagate(0.3f, -0.4f)[0]);
        }

        [Fact]
        public void InvalidSettings_AreRejected()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildMixtureOfExperts(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings { Experts = { Dense(2, 1, 1) } }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings { Gate = Dense(2, 2, 1, 0) }));
            // the gate must give one score per expert
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings
            {
                Gate = Dense(2, 3, 1, 0), Experts = { Dense(2, 1, 2), Dense(2, 1, 3) }
            }));
            // the experts must agree on their sizes
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings
            {
                Gate = Dense(2, 2, 1, 0), Experts = { Dense(2, 1, 2), Dense(2, 2, 3) }
            }));
            IMatrixNetwork shared = Dense(2, 1, 2);
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings
            {
                Gate = Dense(2, 2, 1, 0), Experts = { shared, shared }
            }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings
            {
                Gate = Dense(2, 2, 1, 0), Experts = { Dense(2, 1, 2), Dense(2, 1, 3) }, ExpertsPerInput = 3
            }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Mixture(2, 1, -1));
            Assert.Throws<NotSupportedException>(() => NetworkCompactor.Compact(Mixture(2, 1, 0)));
            // ONNX export works; OnnxNestedExportTests compares the exported models with the network
            Assert.NotEmpty(OnnxExporter.Export(Mixture(2, 1, 0)));
            Assert.Throws<InvalidOperationException>(() => Mixture(2, 1, 0).BackpropagateGradient(new Quad[] { 1 }));
        }
    }
}
