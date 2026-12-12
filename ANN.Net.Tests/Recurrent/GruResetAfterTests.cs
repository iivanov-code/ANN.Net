using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Recurrent;
using ANN.Net.Serialization;
using ANN.Net.Tests.Transformers;
using Xunit;

namespace ANN.Net.Tests.Recurrent
{
    /// <summary>
    /// GRU networks that apply the reset gate after the recurrent weights (<see cref="RecurrentNetworkSettings.GruResetAfter"/>),
    /// n = tanh(W_n x + b_in + r ⊙ (U_n h(t-1) + b_hn)), as PyTorch and Keras compute it
    /// </summary>
    public class GruResetAfterTests
    {
        private const int Steps = 6;

        private static RecurrentNetworkSettings Settings(RecurrentDirection direction = RecurrentDirection.Forward, int layers = 2, bool softMax = false,
                                                         OptimizerTypes optimizer = OptimizerTypes.Normal, int inputs = 3, int outputs = 3) => new RecurrentNetworkSettings
        {
            InputDimension = (ushort)inputs, HiddenDimension = 4, LayersCount = (ushort)layers, OutputDimension = (ushort)outputs, CellType = NeuronType.GRU,
            GruResetAfter = true, OutputApplySoftMax = softMax, OptimizerType = optimizer, Seed = 5, Direction = direction
        };

        /// <summary>
        /// Every value of the network drawn in [-0.8, 0.8], so that the biases, which start at 0, are away from it
        /// </summary>
        private static RecurrentNetwork Randomized(RecurrentNetworkSettings settings, int seed)
        {
            var network = new RecurrentNetwork(settings);
            var random = new Random(seed);
            foreach (RecurrentTensor tensor in network.Tensors)
            {
                for (int i = 0; i < tensor.Length; i++) tensor.Values[i] = (Quad)((random.NextDouble() * 1.6) - 0.8);
            }

            return network;
        }

        private static Quad[][] Sequence(int length, int seed, int features = 3)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, features).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static int[] Bits(IEnumerable<Quad[]> values) => values.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static MemoryStream Saved(ISequenceNetwork network, SaveOptions options = null)
        {
            var stream = new MemoryStream();
            ModelSerializer.Save(network, stream, options);
            stream.Position = 0;
            return stream;
        }

        public static TheoryData<RecurrentDirection, bool, bool> Cases => new TheoryData<RecurrentDirection, bool, bool>
        {
            { RecurrentDirection.Forward, false, false },
            { RecurrentDirection.Forward, true, true },
            { RecurrentDirection.Backward, false, true },
            { RecurrentDirection.Backward, true, false },
            { RecurrentDirection.Both, false, false },
            { RecurrentDirection.Both, true, true },
        };

        [Theory]
        [MemberData(nameof(Cases))]
        public void EveryWeightGradientMatchesFiniteDifferences(RecurrentDirection direction, bool softMax, bool lastStepOnly)
        {
            RecurrentNetwork network = Randomized(Settings(direction, softMax: softMax), 17);
            var random = new Random(11);
            Quad[][] inputs = GradientChecker.RandomSequence(random, Steps, 3, 2);
            Quad[][] targets = Enumerable.Range(0, Steps).Select(_ => Target(random, softMax)).ToArray();
            if (lastStepOnly)
            {
                for (int t = 0; t < Steps - 1; t++) targets[t] = null;
            }

            var numeric = new List<double[]>();
            foreach (RecurrentTensor tensor in network.Tensors)
            {
                var gradient = new double[tensor.Length];
                for (int i = 0; i < tensor.Length; i++)
                {
                    Quad original = tensor.Values[i];
                    tensor.Values[i] = original + (Quad)GradientChecker.EPSILON;
                    double plus = Loss(network.Propagate(inputs), targets, softMax);
                    tensor.Values[i] = original - (Quad)GradientChecker.EPSILON;
                    double minus = Loss(network.Propagate(inputs), targets, softMax);
                    tensor.Values[i] = original;
                    gradient[i] = (plus - minus) / (2 * GradientChecker.EPSILON);
                }

                numeric.Add(gradient);
            }

            // with learning rate 1 the plain optimizer subtracts exactly the gradient
            List<Quad[]> before = network.Tensors.Select(x => (Quad[])x.Values.Clone()).ToList();
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 1;

            network.Propagate(inputs);
            network.Backpropagate(targets);

            for (int k = 0; k < numeric.Count; k++)
            {
                Quad[] after = network.Tensors[k].Values;
                double scale = numeric[k].Max(Math.Abs);
                for (int i = 0; i < after.Length; i++)
                {
                    double analytic = before[k][i] - after[i];
                    GradientChecker.AssertClose(numeric[k][i], analytic, $"tensor {k} value {i}");

                    // small gradients, such as those of b_hn, are checked against the scale of their own tensor too
                    Assert.True(Math.Abs(numeric[k][i] - analytic) <= (0.03 * scale) + 1e-4, $"tensor {k} value {i}: numeric {numeric[k][i]} vs analytic {analytic}");
                }
            }

            // every layer has b_hn, and the loss depends on it
            int directions = direction == RecurrentDirection.Both ? 2 : 1;
            List<RecurrentTensor> recurrentBiases = network.Layers.Select(x => ((GruLayer)x).RecurrentBias).ToList();
            Assert.Equal(2 * directions, recurrentBiases.Count);
            foreach (RecurrentTensor bias in recurrentBiases)
            {
                int k = network.Tensors.ToList().IndexOf(bias);
                Assert.True(k >= 0, "b_hn is trained");
                Assert.True(numeric[k].Max(Math.Abs) > 1e-3, $"the gradient of b_hn in tensor {k} is too small to check");
            }
        }

        private static Quad[] Target(Random random, bool softMax)
        {
            if (!softMax) return Enumerable.Range(0, 3).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();

            int k = random.Next(3);
            return Enumerable.Range(0, 3).Select(i => (Quad)(i == k ? 1 : 0)).ToArray();
        }

        private static double Loss(Quad[][] outputs, Quad[][] targets, bool softMax)
        {
            double loss = 0;
            for (int t = 0; t < outputs.Length; t++)
            {
                if (targets[t] == null) continue;
                for (int i = 0; i < outputs[t].Length; i++)
                {
                    double y = outputs[t][i], target = targets[t][i];
                    loss += softMax ? -target * Math.Log(Math.Max(y, 1e-7)) : (y - target) * (y - target) / 2;
                }
            }

            return loss;
        }

        [Fact]
        public void Propagate_ComputesTheResetAfterCandidate()
        {
            RecurrentNetwork network = Randomized(Settings(layers: 1), 23);
            var layer = (GruLayer)network.Layers[0];
            Quad[][] sequence = Sequence(5, 3);
            int n = 4, inputs = 3, columns = 3 * n;
            float[] w = layer.Weights.Weights.ToArray(), b = layer.Biases.Weights.ToArray(), bhn = layer.RecurrentBias.Weights.ToArray();
            float[] wo = network.OutputWeights.Weights.ToArray(), bo = network.OutputBiases.Weights.ToArray();

            static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
            var h = new double[n];
            Quad[][] outputs = network.Propagate(sequence);
            for (int t = 0; t < sequence.Length; t++)
            {
                // W x + b and U h(t-1) for every column, kept apart
                var input = new double[columns];
                var recurrent = new double[columns];
                for (int c = 0; c < columns; c++)
                {
                    input[c] = b[c];
                    for (int k = 0; k < inputs; k++) input[c] += w[(k * columns) + c] * (double)sequence[t][k];
                    for (int k = 0; k < n; k++) recurrent[c] += w[((inputs + k) * columns) + c] * h[k];
                }

                var next = new double[n];
                for (int j = 0; j < n; j++)
                {
                    double r = Sigmoid(input[j] + recurrent[j]), u = Sigmoid(input[n + j] + recurrent[n + j]);
                    double candidate = Math.Tanh(input[(2 * n) + j] + (r * (recurrent[(2 * n) + j] + bhn[j])));
                    next[j] = ((1 - u) * candidate) + (u * h[j]);
                }

                h = next;
                for (int o = 0; o < 3; o++)
                {
                    double expected = bo[o];
                    for (int j = 0; j < n; j++) expected += wo[(j * 3) + o] * h[j];
                    Assert.True(Math.Abs(expected - outputs[t][o]) < 1e-5, $"step {t} output {o}: {expected} vs {(double)outputs[t][o]}");
                }
            }
        }

        [Fact]
        public void ResetAfter_ComputesOtherOutputsThanResetBefore()
        {
            RecurrentNetworkSettings after = Settings(), before = Settings();
            before.GruResetAfter = false;
            Quad[][] sequence = Sequence(5, 4);

            // b_hn starts at 0 and the other weights are the same, yet U_n meets the reset gate at another place
            Assert.NotEqual(Bits(NetworkFactory.BuildRecurrent(before).Propagate(sequence)), Bits(NetworkFactory.BuildRecurrent(after).Propagate(sequence)));
        }

        [Theory]
        [InlineData(RecurrentDirection.Forward, 1)]
        [InlineData(RecurrentDirection.Both, 2)]
        public void ParameterCount_AddsTheRecurrentCandidateBiasOfEveryLayer(RecurrentDirection direction, int directions)
        {
            RecurrentNetworkSettings before = Settings(direction);
            before.GruResetAfter = false;

            Assert.Equal(NetworkFactory.BuildRecurrent(before).ParameterCount + (2 * directions * 4), NetworkFactory.BuildRecurrent(Settings(direction)).ParameterCount);
        }

        [Fact]
        public void Step_GivesWhatPropagateGivesAtTheSamePosition()
        {
            RecurrentNetwork network = Randomized(Settings(), 29);
            Quad[][] sequence = Sequence(7, 5);
            Quad[][] whole = network.Propagate(sequence);

            network.ResetState();
            for (int t = 0; t < sequence.Length; t++) Assert.Equal(Bits(new[] { whole[t] }), Bits(new[] { network.Step(sequence[t]) }));
        }

        [Theory]
        [InlineData(NeuronType.LSTM)]
        [InlineData(NeuronType.LSTMPeepHole)]
        [InlineData(NeuronType.RNN)]
        public void OtherCells_RejectTheSetting(NeuronType cell)
        {
            RecurrentNetworkSettings settings = Settings();
            settings.CellType = cell;

            var exception = Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRecurrent(settings));
            Assert.Equal(nameof(RecurrentNetworkSettings.GruResetAfter), exception.ParamName);
            Assert.False(new RecurrentNetworkSettings().GruResetAfter);
        }

        [Theory]
        [InlineData(RecurrentDirection.Forward)]
        [InlineData(RecurrentDirection.Both)]
        public void TrainBatch_TrainsAsOneByOne(RecurrentDirection direction)
        {
            RecurrentNetwork batched = Randomized(Settings(direction, optimizer: OptimizerTypes.Adam), 31);
            RecurrentNetwork single = Randomized(Settings(direction, optimizer: OptimizerTypes.Adam), 31);
            foreach (LearningRateOptimizer optimizer in batched.Optimizers.Concat(single.Optimizers)) optimizer.LearningRate = 0.01f;
            Quad[][] sequence = Sequence(5, 3);
            Quad[][] targets = Sequence(5, 4);
            Quad[] bias = (Quad[])((GruLayer)single.Layers[0]).RecurrentBias.Values.Clone();

            // a batch of one sequence is one step of the single network
            for (int i = 0; i < 3; i++)
            {
                batched.TrainBatch(new[] { sequence }, new[] { targets });
                single.Propagate(sequence);
                single.Backpropagate(targets);
            }

            Assert.Equal(Bits(single.Propagate(sequence)), Bits(batched.Propagate(sequence)));
            Assert.NotEqual(bias, ((GruLayer)batched.Layers[0]).RecurrentBias.Values);
        }

        [Theory]
        [InlineData(RecurrentDirection.Forward, false)]
        [InlineData(RecurrentDirection.Both, true)]
        public void ModelSerializer_ResumesExactly(RecurrentDirection direction, bool batch)
        {
            RecurrentNetwork network = Randomized(Settings(direction, optimizer: OptimizerTypes.Adam), 37);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            Quad[][][] sequences = Enumerable.Range(0, 4).Select(i => Sequence(5 + i, 40 + i)).ToArray();
            Quad[][][] targets = Enumerable.Range(0, 4).Select(i => Sequence(5 + i, 50 + i)).ToArray();

            void Train(ISequenceNetwork model)
            {
                for (int step = 0; step < 4; step++)
                {
                    if (batch)
                    {
                        model.TrainBatch(sequences, targets, new BatchOptions { ChunkSize = 1 });
                        continue;
                    }

                    model.Propagate(sequences[step]);
                    model.Backpropagate(targets[step]);
                }
            }

            int[] Outputs(ISequenceNetwork model) => sequences.SelectMany(x => Bits(model.Propagate(x))).ToArray();

            Train(network);
            ISequenceNetwork resumed = ModelSerializer.LoadSequence(Saved(network, new SaveOptions { OptimizerState = true }));
            ISequenceNetwork fresh = ModelSerializer.LoadSequence(Saved(network));
            Assert.True(((RecurrentNetwork)resumed).Settings.GruResetAfter);
            Assert.Equal(Outputs(network), Outputs(resumed));
            Assert.Equal(Outputs(network), Outputs(fresh));

            Train(network);
            Train(resumed);
            Train(fresh);
            Assert.Equal(Outputs(network), Outputs(resumed));
            Assert.NotEqual(Outputs(network), Outputs(fresh));
        }

        [Fact]
        public void FileWithoutTheSetting_LoadsAsResetBefore()
        {
            RecurrentNetworkSettings settings = Settings();
            settings.GruResetAfter = false;
            RecurrentNetwork network = Randomized(settings, 41);
            byte[] file = Saved(network).ToArray();

            // a file written before the setting existed: the same header without it
            int headerLength = BitConverter.ToInt32(file, 9);
            string header = Encoding.UTF8.GetString(file, 13, headerLength);
            Assert.Contains("\"gruResetAfter\": false", header, StringComparison.Ordinal);
            byte[] old = Encoding.UTF8.GetBytes(header.Replace("\"gruResetAfter\": false,", string.Empty, StringComparison.Ordinal));
            Assert.DoesNotContain("gruResetAfter", Encoding.UTF8.GetString(old), StringComparison.Ordinal);
            byte[] oldFile = file[..9].Concat(BitConverter.GetBytes(old.Length)).Concat(old).Concat(file[(13 + headerLength)..]).ToArray();

            var loaded = (RecurrentNetwork)ModelSerializer.LoadSequence(new MemoryStream(oldFile));

            Assert.False(loaded.Settings.GruResetAfter);
            Assert.Equal(network.ParameterCount, loaded.ParameterCount);
            Quad[][] sequence = Sequence(6, 8);
            Assert.Equal(Bits(network.Propagate(sequence)), Bits(loaded.Propagate(sequence)));

            // and a reset-after network writes the setting
            string resetAfter = Encoding.UTF8.GetString(Saved(Randomized(Settings(), 41)).ToArray());
            Assert.Contains("\"gruResetAfter\": true", resetAfter, StringComparison.Ordinal);
        }

        [Fact]
        public void LearnsToRepeatThePreviousInput()
        {
            // the output at every step is the token of the step before, which the network must remember for one step
            var random = new Random(6);
            List<int[]> sequences = Enumerable.Range(0, 32).Select(_ => Enumerable.Range(0, 8).Select(_ => random.Next(3)).ToArray()).ToList();
            List<int[]> unseen = Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, 8).Select(_ => random.Next(3)).ToArray()).ToList();
            static Quad[] OneHot(int token) => Enumerable.Range(0, 3).Select(i => (Quad)(i == token ? 1 : 0)).ToArray();

            RecurrentNetworkSettings settings = Settings(layers: 1, softMax: true, optimizer: OptimizerTypes.Adam);
            settings.HiddenDimension = 8;
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(settings);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            Quad[] bias = (Quad[])((GruLayer)((RecurrentNetwork)network).Layers[0]).RecurrentBias.Values.Clone();

            for (int epoch = 0; epoch < 40; epoch++)
            {
                foreach (int[] sequence in sequences)
                {
                    network.Propagate(sequence.Select(OneHot).ToArray());
                    network.Backpropagate(sequence.Select((_, t) => t == 0 ? null : OneHot(sequence[t - 1])).ToArray());
                }
            }

            int right = 0, total = 0;
            foreach (int[] sequence in unseen)
            {
                Quad[][] outputs = network.Propagate(sequence.Select(OneHot).ToArray());
                for (int t = 1; t < sequence.Length; t++, total++)
                {
                    if (Array.IndexOf(outputs[t], outputs[t].Max()) == sequence[t - 1]) right++;
                }
            }

            Assert.True(right > 0.97 * total, $"{right} of {total} right");
            Assert.NotEqual(bias, ((GruLayer)((RecurrentNetwork)network).Layers[0]).RecurrentBias.Values);
        }
    }
}
