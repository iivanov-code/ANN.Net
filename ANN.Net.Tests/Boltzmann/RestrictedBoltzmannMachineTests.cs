using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Boltzmann;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Boltzmann
{
    /// <summary>
    /// Restricted Boltzmann machines built by <see cref="NetworkFactory.BuildRestrictedBoltzmannMachine"/>. Small machines
    /// are checked against sums over every state
    /// </summary>
    public class RestrictedBoltzmannMachineTests
    {
        private static RestrictedBoltzmannMachine Machine(int visible, int hidden, VisibleUnitType type = VisibleUnitType.Binary, int k = 1, int chains = 0,
                                                          float scale = 0.1f, int seed = 1, OptimizerTypes optimizer = OptimizerTypes.Momentum)
        {
            return (RestrictedBoltzmannMachine)NetworkFactory.BuildRestrictedBoltzmannMachine(new RestrictedBoltzmannMachineSettings
            {
                VisibleCount = visible, HiddenCount = hidden, VisibleType = type, GibbsSteps = k, PersistentChains = chains,
                InitialWeightScale = scale, Seed = seed, OptimizerType = optimizer
            });
        }

        /// <summary>
        /// Random weights and biases of a visible size, so that the sums over states are not trivial
        /// </summary>
        private static RestrictedBoltzmannMachine Randomized(int visible, int hidden, VisibleUnitType type = VisibleUnitType.Binary, int k = 1, int chains = 0)
        {
            RestrictedBoltzmannMachine machine = Machine(visible, hidden, type, k, chains, scale: 0.6f);
            var random = new Random(3);
            for (int i = 0; i < visible; i++) machine.VisibleBias[i] = (Quad)((random.NextDouble() * 1.2) - 0.6);
            for (int j = 0; j < hidden; j++) machine.HiddenBias[j] = (Quad)((random.NextDouble() * 1.2) - 0.6);
            return machine;
        }

        private static void Rate(IVectorNetwork network, float rate)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
        }

        private static Quad[] State(int bits, int count) => Enumerable.Range(0, count).Select(i => (Quad)((bits >> i) & 1)).ToArray();

        private static double LogSum(IEnumerable<double> values)
        {
            List<double> list = values.ToList();
            double max = list.Max();
            return max + Math.Log(list.Sum(x => Math.Exp(x - max)));
        }

        private static double Energy(RestrictedBoltzmannMachine m, Quad[] v, Quad[] h)
        {
            double energy = 0;
            for (int i = 0; i < m.VisibleCount; i++)
            {
                energy += m.VisibleType == VisibleUnitType.Binary ? -(double)m.VisibleBias[i] * v[i] : Math.Pow((double)v[i] - m.VisibleBias[i], 2) / 2;
                for (int j = 0; j < m.HiddenCount; j++) energy -= (double)v[i] * m.Weights[(i * m.HiddenCount) + j] * h[j];
            }

            for (int j = 0; j < m.HiddenCount; j++) energy -= (double)m.HiddenBias[j] * h[j];
            return energy;
        }

        /// <summary>
        /// The 14 3 x 3 patterns of horizontal bars and vertical stripes
        /// </summary>
        internal static List<Quad[]> BarsAndStripes()
        {
            var seen = new HashSet<string>();
            var patterns = new List<Quad[]>();
            for (int mask = 0; mask < 8; mask++)
            {
                foreach (bool bars in new[] { true, false })
                {
                    var pattern = new Quad[9];
                    for (int r = 0; r < 3; r++)
                    {
                        for (int c = 0; c < 3; c++) pattern[(r * 3) + c] = ((mask >> (bars ? r : c)) & 1) == 1 ? 1 : 0;
                    }

                    if (seen.Add(Key(pattern))) patterns.Add(pattern);
                }
            }

            return patterns;
        }

        private static string Key(IEnumerable<Quad> values) => string.Concat(values.Select(x => x > 0.5f ? '1' : '0'));

        [Theory]
        [InlineData(VisibleUnitType.Binary)]
        [InlineData(VisibleUnitType.Gaussian)]
        public void FreeEnergy_AndHiddenProbabilities_MatchSumsOverEveryHiddenState(VisibleUnitType type)
        {
            RestrictedBoltzmannMachine machine = Randomized(4, 3, type);
            Quad[][] visibles = { new Quad[] { 1, 0, 1, 1 }, new Quad[] { 0, 0, 0, 0 }, new Quad[] { 0.3f, -1.2f, 0.8f, 2 } };
            foreach (Quad[] v in visibles)
            {
                double[] logWeights = Enumerable.Range(0, 8).Select(h => -Energy(machine, v, State(h, 3))).ToArray();
                Assert.Equal(-LogSum(logWeights), machine.FreeEnergy(v), 4);

                double logTotal = LogSum(logWeights);
                Quad[] probabilities = machine.HiddenProbabilities(v);
                for (int j = 0; j < 3; j++)
                {
                    double on = Math.Exp(LogSum(Enumerable.Range(0, 8).Where(h => ((h >> j) & 1) == 1).Select(h => logWeights[h])) - logTotal);
                    Assert.Equal(on, probabilities[j], 5);
                }
            }
        }

        /// <summary>
        /// The true gradient of the mean log-likelihood needs the model's expectation over all 16 visible states; long
        /// persistent chains estimate it closely, and CD-1 points in nearly the same direction for small weights
        /// </summary>
        [Fact]
        public void ContrastiveDivergence_EstimatesTheTrueLogLikelihoodGradient()
        {
            var data = new List<Quad[]> { State(0b1011, 4), State(0b0001, 4), State(0b1100, 4), State(0b1111, 4), State(0b0110, 4) };

            double[] Exact(RestrictedBoltzmannMachine m)
            {
                var gradient = new double[m.Weights.Length];
                foreach (Quad[] v in data) Accumulate(gradient, m, v, 1.0 / data.Count);
                double logZ = LogSum(Enumerable.Range(0, 16).Select(s => -(double)m.FreeEnergy(State(s, 4))));
                for (int s = 0; s < 16; s++)
                {
                    Quad[] v = State(s, 4);
                    Accumulate(gradient, m, v, -Math.Exp(-(double)m.FreeEnergy(v) - logZ));
                }

                return gradient;
            }

            static void Accumulate(double[] gradient, RestrictedBoltzmannMachine m, Quad[] v, double weight)
            {
                Quad[] h = m.HiddenProbabilities(v);
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 3; j++) gradient[(i * 3) + j] += weight * v[i] * h[j];
                }
            }

            static double Cosine(double[] a, double[] b) => a.Zip(b, (x, y) => x * y).Sum() / Math.Sqrt(a.Sum(x => x * x) * b.Sum(x => x * x));

            RestrictedBoltzmannMachine persistent = Randomized(4, 3, chains: 4000, k: 100);
            double[] exact = Exact(persistent);
            double[] estimate = persistent.Gradient(data).Weights;
            Assert.True(Cosine(exact, estimate) > 0.99, $"Cosine {Cosine(exact, estimate)}");
            Assert.True(exact.Zip(estimate, (a, b) => Math.Abs(a - b)).Max() < 0.03, "Persistent chains are close to the true gradient");

            RestrictedBoltzmannMachine contrastive = Randomized(4, 3, k: 1);
            var mean = new double[exact.Length];
            for (int n = 0; n < 400; n++)
            {
                double[] sample = contrastive.Gradient(data).Weights;
                for (int i = 0; i < mean.Length; i++) mean[i] += sample[i] / 400;
            }

            Assert.True(Cosine(exact, mean) > 0.9, $"CD-1 cosine {Cosine(exact, mean)}");
        }

        [Fact]
        public void Machine_LearnsBarsAndStripes_AndGeneratesThem()
        {
            List<Quad[]> data = BarsAndStripes();
            Assert.Equal(14, data.Count);
            RestrictedBoltzmannMachine machine = Machine(9, 16);
            Rate(machine, 0.1f);

            double Mass()
            {
                double logZ = LogSum(Enumerable.Range(0, 512).Select(s => -(double)machine.FreeEnergy(State(s, 9))));
                return data.Sum(v => Math.Exp(-(double)machine.FreeEnergy(v) - logZ));
            }

            double before = Mass();
            Quad firstError = machine.TrainBatch(data), lastError = 0;
            for (int epoch = 0; epoch < 3000; epoch++) lastError = machine.TrainBatch(data);

            // nearly all probability on the 14 patterns, against 14 / 512 for a uniform guess
            double after = Mass();
            Assert.True(after > 0.9 && before < 0.1, $"Probability of the data: {after}, before training {before}");
            Assert.True(lastError < firstError / 5, $"Reconstruction error {lastError}, at first {firstError}");

            var patterns = new HashSet<string>(data.Select(Key));
            int valid = Enumerable.Range(0, 200).Count(_ => patterns.Contains(Key(machine.Generate(50))));
            Assert.True(valid > 180, $"{valid} of 200 generated samples are bars or stripes");

            // a pattern the machine never saw gets a higher free energy than every pattern it learned
            double unseen = machine.FreeEnergy(1, 0, 0, 0, 1, 0, 0, 0, 1);
            Assert.All(data, v => Assert.True(machine.FreeEnergy(v) < unseen));
        }

        [Fact]
        public void FillIn_CompletesAPatternFromItsFirstRow()
        {
            RestrictedBoltzmannMachine machine = Machine(9, 16);
            Rate(machine, 0.1f);
            List<Quad[]> data = BarsAndStripes();
            for (int epoch = 0; epoch < 3000; epoch++) machine.TrainBatch(data);

            // 1 0 1 in the first row is no horizontal bar, so the pattern is vertical stripes: every row is 1 0 1
            Quad?[] known = { 1, 0, 1, null, null, null, null, null, null };
            Quad[] filled = machine.FillIn(known, 400);
            Assert.Equal("101101101", Key(filled));
            Assert.Equal(new[] { 1f, 0, 1 }, filled.Take(3).Select(x => (float)x));
        }

        [Fact]
        public void PersistentContrastiveDivergence_LearnsToo()
        {
            List<Quad[]> data = BarsAndStripes();
            RestrictedBoltzmannMachine machine = Machine(9, 16, chains: 20);
            Rate(machine, 0.05f);
            for (int epoch = 0; epoch < 3000; epoch++) machine.TrainBatch(data);

            double logZ = LogSum(Enumerable.Range(0, 512).Select(s => -(double)machine.FreeEnergy(State(s, 9))));
            double mass = data.Sum(v => Math.Exp(-(double)machine.FreeEnergy(v) - logZ));
            Assert.True(mass > 0.4, $"Probability of the data: {mass}");
        }

        [Fact]
        public void GaussianMachine_ModelsRealValuedClusters()
        {
            var random = new Random(4);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            Quad[] Point(double x, double y) => new Quad[] { (Quad)(x + (0.15 * Normal())), (Quad)(y + (0.15 * Normal())) };
            List<Quad[]> data = Enumerable.Range(0, 200).Select(i => i % 2 == 0 ? Point(-1, 1) : Point(1, -1)).ToList();

            RestrictedBoltzmannMachine machine = Machine(2, 8, VisibleUnitType.Gaussian);
            Rate(machine, 0.01f);
            Quad first = machine.TrainBatch(data), last = 0;
            for (int epoch = 0; epoch < 2000; epoch++) last = machine.TrainBatch(data);

            Assert.True(last < first / 2, $"Reconstruction error {last}, at first {first}");
            // the clusters are more likely than the empty corners
            foreach (Quad[] corner in new[] { new Quad[] { 1, 1 }, new Quad[] { -1, -1 } })
            {
                Assert.True(machine.FreeEnergy(-1, 1) < machine.FreeEnergy(corner) && machine.FreeEnergy(1, -1) < machine.FreeEnergy(corner),
                            $"Free energy at a cluster {machine.FreeEnergy(-1, 1)}, {machine.FreeEnergy(1, -1)}; at a corner {machine.FreeEnergy(corner)}");
            }
        }

        [Fact]
        public void AsAVectorNetwork_ItIsASigmoidLayer_WhoseGradientsMatchFiniteDifferences()
        {
            RestrictedBoltzmannMachine machine = Randomized(5, 4);
            machine.Optimizers.ToList().ForEach(o => o.LearningRate = 0);
            Quad[] v = { 0.2f, 0.9f, -0.4f, 1, 0.5f };
            Assert.Equal(machine.HiddenProbabilities(v).Select(x => (float)x), machine.Propagate(v).Select(x => (float)x));

            Quad[] c = { 0.4f, -1.1f, 0.7f, 0.3f };
            double Loss(Quad[] x) => machine.Propagate(x).Zip(c, (h, w) => (double)h * w).Sum();
            machine.Propagate(v);
            Quad[] analytic = machine.BackpropagateGradient(c);
            for (int i = 0; i < v.Length; i++)
            {
                const float step = 1e-3f;
                Quad[] plus = (Quad[])v.Clone(), minus = (Quad[])v.Clone();
                plus[i] += step;
                minus[i] -= step;
                Assert.Equal((Loss(plus) - Loss(minus)) / (2 * step), analytic[i], 3);
            }
        }

        /// <summary>
        /// A deep belief network: two machines trained one after the other without labels, stacked in a nested network
        /// with a classifier, and fine-tuned with backpropagation to tell bars from stripes
        /// </summary>
        [Fact]
        public void StackedMachines_FormADeepBeliefNetworkThatFineTunes()
        {
            List<Quad[]> data = BarsAndStripes().Where(p => p.Any(x => x != p[0])).ToList();
            bool IsBars(Quad[] p) => p[0] == p[1] && p[1] == p[2];

            RestrictedBoltzmannMachine first = Machine(9, 12, seed: 2), second = Machine(12, 6, seed: 3);
            Rate(first, 0.1f);
            Rate(second, 0.1f);
            for (int epoch = 0; epoch < 2000; epoch++) first.TrainBatch(data);
            List<Quad[]> features = data.Select(p => first.HiddenProbabilities(p)).ToList();
            for (int epoch = 0; epoch < 2000; epoch++) second.TrainBatch(features);

            IMatrixNetwork classifier = NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = 4, LossType = LossFunctionTypes.Squared, IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = 6, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = 1, ActivationType = ActivationTypes.Sigmoid }
            });
            INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 9,
                Nodes = { new NestedNode(1, first, NestedNetworkSettings.InputNode), new NestedNode(2, second, 1), new NestedNode(3, classifier, 2) },
                Outputs = { 3 },
            });
            Rate(network, 0.3f);
            for (int epoch = 0; epoch < 1000; epoch++)
            {
                foreach (Quad[] p in data)
                {
                    network.Propagate(p);
                    network.Backpropagate(IsBars(p) ? 1 : 0);
                }
            }

            Assert.All(data, p => Assert.Equal(IsBars(p), network.Propagate(p)[0] > 0.5f));
        }

        [Fact]
        public void SavedMachine_LoadsWithItsWeightsAndSettings_AlsoInsideANestedNetwork()
        {
            RestrictedBoltzmannMachine machine = Machine(9, 6, k: 3, chains: 5, optimizer: OptimizerTypes.Adam);
            Rate(machine, 0.02f);
            for (int epoch = 0; epoch < 20; epoch++) machine.TrainBatch(BarsAndStripes());

            using var stream = new MemoryStream();
            machine.Save(stream);
            stream.Position = 0;
            var loaded = Assert.IsAssignableFrom<IRestrictedBoltzmannMachine>(ANNetwork.Load(stream));
            var restored = (RestrictedBoltzmannMachine)loaded;

            Quad[] v = { 1, 0, 1, 1, 0, 1, 1, 0, 1 };
            Assert.Equal(machine.HiddenProbabilities(v).Select(x => (float)x), loaded.HiddenProbabilities(v).Select(x => (float)x));
            Assert.Equal((float)machine.FreeEnergy(v), (float)loaded.FreeEnergy(v));
            Assert.Equal(machine.Reconstruct(v).Select(x => (float)x), loaded.Reconstruct(v).Select(x => (float)x));
            Assert.Equal(3, restored.GibbsSteps);
            Assert.Equal(5, restored.PersistentChains);
            Assert.Equal(OptimizerTypes.Adam, restored.OptimizerType);
            Assert.Equal(0.02f, restored.LearningRate);

            INestedNetwork nested = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 9, Nodes = { new NestedNode(1, Machine(9, 4), NestedNetworkSettings.InputNode) }, Outputs = { 1 }
            });
            using var nestedStream = new MemoryStream();
            ((ANNetwork)nested).Save(nestedStream);
            nestedStream.Position = 0;
            var reloaded = (INestedNetwork)ANNetwork.Load(nestedStream);
            Assert.IsAssignableFrom<IRestrictedBoltzmannMachine>(reloaded.Nodes[1]);
            Assert.Equal(nested.Propagate(v).Select(x => (float)x), reloaded.Propagate(v).Select(x => (float)x));
        }

        [Fact]
        public void InvalidSettings_AndUnsupportedUses_AreRejected()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildRestrictedBoltzmannMachine(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRestrictedBoltzmannMachine(new RestrictedBoltzmannMachineSettings { VisibleCount = 0, HiddenCount = 2 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRestrictedBoltzmannMachine(new RestrictedBoltzmannMachineSettings { VisibleCount = 2, HiddenCount = 2, GibbsSteps = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRestrictedBoltzmannMachine(new RestrictedBoltzmannMachineSettings { VisibleCount = 2, HiddenCount = 2, PersistentChains = -1 }));

            RestrictedBoltzmannMachine machine = Machine(3, 2);
            Assert.Throws<ArgumentException>(() => machine.Train(1, 0));
            Assert.Throws<ArgumentException>(() => machine.TrainBatch(new List<Quad[]>()));
            Assert.Throws<ArgumentException>(() => machine.FillIn(new Quad?[2]));
            Assert.Throws<ArgumentOutOfRangeException>(() => machine.Generate(0));
            Assert.Throws<InvalidOperationException>(() => Machine(3, 2).BackpropagateGradient(new Quad[2]));
            Assert.Throws<NotSupportedException>(() => NetworkCompactor.Compact(machine));
            Assert.Throws<NotSupportedException>(() => OnnxExporter.Export(machine));
        }
    }
}
