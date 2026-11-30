using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Latent samplers and variational autoencoders built by <see cref="NetworkFactory.BuildVariationalAutoencoder"/>
    /// </summary>
    public class VariationalAutoencoderTests
    {
        private const int DataSize = 8;

        private static IMatrixNetwork Dense(int inputs, int outputs, ActivationTypes output, int seed, int hidden = 16)
        {
            return NetworkFactory.BuildMatrixFFN(new NetworkSettings
            {
                Seed = seed,
                LossType = LossFunctionTypes.Squared,
                IdentityGenerator = new IncrementalGenerator(),
                InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = output, OptimizerType = OptimizerTypes.Adam, InitializationType = WeightInitType.Xavier }
            },
            new RecurrentLayerSettings
            {
                NeuronsCount = (ushort)hidden, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam, InitializationType = WeightInitType.Xavier
            });
        }

        private static IVariationalAutoencoder Autoencoder(int latent = 2, float beta = 1, int seed = 1)
        {
            return NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = Dense(DataSize, 2 * latent, ActivationTypes.Identity, seed),
                Decoder = Dense(latent, DataSize, ActivationTypes.Sigmoid, seed + 1),
                Beta = beta,
                Seed = seed,
            });
        }

        /// <summary>
        /// Points of a curve with one degree of freedom t: smooth bumps between 0.1 and 0.9 that move with t
        /// </summary>
        private static Quad[] Curve(double t)
        {
            return Enumerable.Range(0, DataSize).Select(i => (Quad)(0.5 + (0.4 * Math.Sin(t + (i * Math.PI / 4))))).ToArray();
        }

        private static Quad[][] Data(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Curve(random.NextDouble() * Math.PI)).ToArray();
        }

        private static void SetLearningRate(IVectorNetwork network, float rate)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
        }

        private static void Train(IVariationalAutoencoder autoencoder, Quad[][] data, int epochs)
        {
            SetLearningRate(autoencoder, 0.003f);
            var random = new Random(2);
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                foreach (Quad[] sample in data.OrderBy(_ => random.Next())) autoencoder.Train(sample);
            }
        }

        private static double MeanSquared(Quad[] a, Quad[] b) => a.Zip(b, (x, y) => ((double)x - y) * ((double)x - y)).Average();

        /// <summary>
        /// How far a vector is from the data: the smallest mean squared distance to a point of the curve
        /// </summary>
        private static double DistanceToCurve(Quad[] x) => Enumerable.Range(0, 361).Min(k => MeanSquared(x, Curve(k * Math.PI / 360)));

        [Fact]
        public void Sampler_WithoutSampling_PassesTheMeansOn()
        {
            ILatentSampler sampler = NetworkFactory.BuildLatentSampler(2, seed: 1);
            sampler.Sampling = false;

            Quad[] z = sampler.Propagate(0.5f, -1.5f, 2f, -3f);

            Assert.Equal(new[] { 0.5f, -1.5f }, z.Select(x => (float)x));
            Assert.Equal(4, sampler.InputSize);
            Assert.Equal(2, sampler.OutputSize);
            Assert.Equal(0, sampler.ParameterCount);
        }

        [Fact]
        public void Sampler_DrawsFromTheNormalDistributionOfTheMeansAndVariances()
        {
            ILatentSampler sampler = NetworkFactory.BuildLatentSampler(1, seed: 3);
            const int draws = 20000;
            double[] z = Enumerable.Range(0, draws).Select(_ => (double)sampler.Propagate(0.5f, (Quad)Math.Log(0.25))[0]).ToArray();

            double mean = z.Average();
            double variance = z.Sum(x => (x - mean) * (x - mean)) / draws;
            Assert.InRange(mean, 0.49, 0.51);
            Assert.InRange(variance, 0.24, 0.26);
        }

        [Fact]
        public void Sampler_KullbackLeibler_IsTheDivergenceFromTheStandardNormal()
        {
            ILatentSampler sampler = NetworkFactory.BuildLatentSampler(2, seed: 1);

            // ½ ((1 + 1 - 0 - 1) + (0 + 4 - ln 4 - 1))
            sampler.Propagate(1f, 0f, 0f, (Quad)Math.Log(4));
            Assert.Equal(0.5 * (1 + 3 - Math.Log(4)), sampler.LastKullbackLeibler, 5);

            sampler.Propagate(0f, 0f, 0f, 0f);
            Assert.Equal(0f, (float)sampler.LastKullbackLeibler);
        }

        /// <summary>
        /// L = Σ c z + w KL with the same noise in every evaluation: samplers with the same seed draw the same ε
        /// </summary>
        [Fact]
        public void Sampler_Gradient_MatchesTheFiniteDifference()
        {
            const float w = 0.7f;
            Quad[] c = { 0.3f, -1.2f, 0.8f };
            Quad[] x = { 0.4f, -0.9f, 1.3f, -0.5f, 0.2f, -1.1f };

            double Loss(Quad[] input)
            {
                ILatentSampler fresh = NetworkFactory.BuildLatentSampler(3, w, seed: 9);
                Quad[] z = fresh.Propagate(input);
                return z.Zip(c, (a, b) => (double)a * b).Sum() + (w * (double)fresh.LastKullbackLeibler);
            }

            ILatentSampler sampler = NetworkFactory.BuildLatentSampler(3, w, seed: 9);
            sampler.Propagate(x);
            Quad[] analytic = sampler.BackpropagateGradient(c);

            for (int k = 0; k < x.Length; k++)
            {
                const float step = 1e-3f;
                Quad[] plus = (Quad[])x.Clone(), minus = (Quad[])x.Clone();
                plus[k] += step;
                minus[k] -= step;
                double numeric = (Loss(plus) - Loss(minus)) / (2 * step);
                Assert.Equal(numeric, analytic[k], 2);
            }
        }

        [Fact]
        public void Sampler_ClipsLogVariances()
        {
            ILatentSampler sampler = NetworkFactory.BuildLatentSampler(1, seed: 1);
            Quad[] z = sampler.Propagate(0f, 1000f);
            Assert.True(float.IsFinite(z[0]));
            Assert.Equal(0f, (float)sampler.BackpropagateGradient(new Quad[] { 1 })[1]);
        }

        [Fact]
        public void Autoencoder_LearnsToReconstructAndToGenerateTheData()
        {
            // values between 0.1 and 0.9 are a weak Bernoulli likelihood: with β = 1 the divergence wins and the
            // reconstructions stay blurry (mean squared error ≈ 0.017), as the evidence lower bound asks
            Quad[][] data = Data(200, 1);
            IVariationalAutoencoder autoencoder = Autoencoder(beta: 0.25f);
            double before = data.Average(x => MeanSquared(autoencoder.Reconstruct(x), x));

            Train(autoencoder, data, epochs: 150);

            Quad[][] test = Data(100, 2);
            double reconstruction = test.Average(x => MeanSquared(autoencoder.Reconstruct(x), x));
            Assert.True(reconstruction < 0.003, $"Reconstruction error {reconstruction} (before training {before})");

            // the means of the data spread over N(0, 1) as the divergence asks
            Quad[][] means = test.Select(x => autoencoder.Encode(x).Mean).ToArray();
            for (int i = 0; i < autoencoder.LatentSize; i++)
            {
                double average = means.Average(m => (double)m[i]);
                Assert.InRange(average, -0.5, 0.5);
            }

            // decoded random latent vectors lie on the curve of the data, unlike random vectors
            double generated = Enumerable.Range(0, 100).Average(_ => DistanceToCurve(autoencoder.Generate()));
            var random = new Random(4);
            double noise = Enumerable.Range(0, 100).Average(_ => DistanceToCurve(Enumerable.Range(0, DataSize).Select(_ => (Quad)((random.NextDouble() * 0.8) + 0.1)).ToArray()));
            Assert.True(generated < 0.01 && generated < noise / 5, $"Generated samples are {generated} from the data, random vectors {noise}");
        }

        [Fact]
        public void Beta_WeighsTheDivergence()
        {
            Quad[][] data = Data(100, 1);
            double Divergence(float beta)
            {
                IVariationalAutoencoder autoencoder = Autoencoder(beta: beta);
                Train(autoencoder, data, epochs: 60);
                return data.Average(x =>
                {
                    autoencoder.Propagate(x);
                    return (double)autoencoder.Sampler.LastKullbackLeibler;
                });
            }

            double weak = Divergence(0.1f), strong = Divergence(10f);
            Assert.True(strong < weak / 2, $"KL {strong} with β = 10, {weak} with β = 0.1");
        }

        [Fact]
        public void Train_ReturnsTheReconstructionLossAndTheWeightedDivergence()
        {
            IVariationalAutoencoder autoencoder = Autoencoder(beta: 2);
            SetLearningRate(autoencoder, 0);
            Quad[] x = Curve(1);

            Quad loss = autoencoder.Train(x);
            Quad[] output = autoencoder.Values;
            double reconstruction = x.Zip(output, (t, p) => -(((double)t * Math.Log(p)) + ((1 - (double)t) * Math.Log(1 - (double)p)))).Average();

            Assert.Equal(reconstruction + (2 * (double)autoencoder.Sampler.LastKullbackLeibler / DataSize), loss, 4);
            Assert.Equal(2f / DataSize, autoencoder.Sampler.KullbackLeiblerWeight, 6);
        }

        [Fact]
        public void SavedAutoencoder_LoadsAsAVariationalAutoencoder()
        {
            IVariationalAutoencoder autoencoder = Autoencoder(beta: 0.5f);
            Train(autoencoder, Data(20, 1), epochs: 2);

            using var stream = new MemoryStream();
            ((ANNetwork)autoencoder).Save(stream);
            stream.Position = 0;
            var loaded = Assert.IsAssignableFrom<IVariationalAutoencoder>(ANNetwork.Load(stream));

            Assert.Equal(0.5f, loaded.Beta);
            Assert.Equal(autoencoder.LatentSize, loaded.LatentSize);
            Assert.Equal(autoencoder.Sampler.KullbackLeiblerWeight, loaded.Sampler.KullbackLeiblerWeight);
            Quad[] x = Curve(2);
            Assert.Equal(autoencoder.Reconstruct(x).Select(v => (float)v), loaded.Reconstruct(x).Select(v => (float)v));
            Assert.Equal(autoencoder.Encode(x).LogVariance.Select(v => (float)v), loaded.Encode(x).LogVariance.Select(v => (float)v));
        }

        [Fact]
        public void Sampler_InANestedNetworkOfAnyShape_IsSavedAndLoaded()
        {
            // a decoder that reads the latent values and the input too
            INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
            {
                InputSize = 3,
                Nodes =
                {
                    new NestedNode(1, Dense(3, 4, ActivationTypes.Identity, 1), NestedNetworkSettings.InputNode),
                    new NestedNode(2, NetworkFactory.BuildLatentSampler(2, 0.25f, seed: 1), 1),
                    new NestedNode(3, Dense(5, 3, ActivationTypes.Sigmoid, 2), 2, NestedNetworkSettings.InputNode),
                },
                Outputs = { 3 },
            });

            using var stream = new MemoryStream();
            ((ANNetwork)network).Save(stream);
            stream.Position = 0;
            var loaded = (INestedNetwork)ANNetwork.Load(stream);

            Assert.IsNotAssignableFrom<IVariationalAutoencoder>(loaded);
            var sampler = Assert.IsAssignableFrom<ILatentSampler>(loaded.Nodes[2]);
            Assert.Equal(0.25f, sampler.KullbackLeiblerWeight);
            sampler.Sampling = false;
            ((ILatentSampler)network.Nodes[2]).Sampling = false;
            Assert.Equal(network.Propagate(0.1f, 0.2f, 0.3f).Select(v => (float)v), loaded.Propagate(0.1f, 0.2f, 0.3f).Select(v => (float)v));
        }

        [Fact]
        public void InvalidSettings_AreRejected()
        {
            Assert.Throws<ArgumentNullException>(() => NetworkFactory.BuildVariationalAutoencoder(null));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings { Encoder = Dense(4, 4, ActivationTypes.Identity, 1) }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = Dense(4, 3, ActivationTypes.Identity, 1),
                Decoder = Dense(2, 4, ActivationTypes.Sigmoid, 2),
            }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = Dense(4, 4, ActivationTypes.Identity, 1),
                Decoder = Dense(2, 4, ActivationTypes.Sigmoid, 2),
                Beta = -1,
            }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildLatentSampler(0));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkFactory.BuildLatentSampler(1, -1));

            IVariationalAutoencoder different = NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
            {
                Encoder = Dense(4, 4, ActivationTypes.Identity, 1),
                Decoder = Dense(2, 3, ActivationTypes.Sigmoid, 2),
            });
            Assert.Throws<InvalidOperationException>(() => different.Train(0.1f, 0.2f, 0.3f, 0.4f));
            Assert.Throws<InvalidOperationException>(() => NetworkFactory.BuildLatentSampler(1).BackpropagateGradient(new Quad[] { 1 }));
        }
    }
}
