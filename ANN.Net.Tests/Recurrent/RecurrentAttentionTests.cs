using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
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
    /// Bahdanau (additive) and Luong (dot, general) attention over the hidden states of the top recurrent layer
    /// </summary>
    public class RecurrentAttentionTests
    {
        private const int Steps = 5;

        private static RecurrentNetworkSettings Settings(RecurrentAttentionType attention, NeuronType cell = NeuronType.GRU,
                                                         RecurrentDirection direction = RecurrentDirection.Forward, bool softMax = false,
                                                         OptimizerTypes optimizer = OptimizerTypes.Normal) => new RecurrentNetworkSettings
        {
            InputDimension = 3, HiddenDimension = 4, LayersCount = 2, OutputDimension = 3, CellType = cell, OutputApplySoftMax = softMax,
            OptimizerType = optimizer, Seed = 7, Direction = direction, Attention = attention, AttentionDimension = 5
        };

        private static Quad[][] Sequence(int length, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, 3).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static int[] Bits(IEnumerable<Quad[]> values) => values.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        public static TheoryData<RecurrentAttentionType, NeuronType, RecurrentDirection, bool> Cases => new TheoryData<RecurrentAttentionType, NeuronType, RecurrentDirection, bool>
        {
            { RecurrentAttentionType.Additive, NeuronType.GRU, RecurrentDirection.Forward, false },
            { RecurrentAttentionType.Additive, NeuronType.LSTM, RecurrentDirection.Both, true },
            { RecurrentAttentionType.Dot, NeuronType.RNN, RecurrentDirection.Forward, true },
            { RecurrentAttentionType.Dot, NeuronType.LSTM, RecurrentDirection.Backward, false },
            { RecurrentAttentionType.General, NeuronType.GRU, RecurrentDirection.Forward, false },
            { RecurrentAttentionType.General, NeuronType.RNN, RecurrentDirection.Both, true },
        };

        [Theory]
        [MemberData(nameof(Cases))]
        public void EveryWeightGradientMatchesFiniteDifferences(RecurrentAttentionType type, NeuronType cell, RecurrentDirection direction, bool softMax)
        {
            var network = new RecurrentNetwork(Settings(type, cell, direction, softMax));
            var random = new Random(13);
            Quad[][] inputs = GradientChecker.RandomSequence(random, Steps, 3, 2);
            Quad[][] targets = Enumerable.Range(0, Steps).Select(_ => Target(random, softMax)).ToArray();

            // biases start at 0; give the attention's values so their paths are exercised too
            foreach (RecurrentTensor tensor in network.Attention.Tensors)
            {
                for (int i = 0; i < tensor.Length; i++) tensor.Values[i] = (Quad)((random.NextDouble() - 0.5) * 1.2);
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

                    // tensors with small gradients, such as the key biases, are checked against their own scale too
                    Assert.True(Math.Abs(numeric[k][i] - analytic) <= (0.05 * scale) + 1e-4, $"tensor {k} value {i}: numeric {numeric[k][i]} vs analytic {analytic}");
                }
            }
        }

        [Theory]
        [InlineData(RecurrentAttentionType.Additive, 4 * 5 + 4 * 5 + 5 + 5 + (8 * 4) + 4)]
        [InlineData(RecurrentAttentionType.Dot, (8 * 4) + 4)]
        [InlineData(RecurrentAttentionType.General, (4 * 4) + (8 * 4) + 4)]
        public void AddsTheAttentionWeightsToTheParameterCount(RecurrentAttentionType type, long attentionParameters)
        {
            IRecurrentNetwork plain = NetworkFactory.BuildRecurrent(Settings(RecurrentAttentionType.None));
            IRecurrentNetwork attended = NetworkFactory.BuildRecurrent(Settings(type));

            Assert.Equal(plain.ParameterCount + attentionParameters, attended.ParameterCount);
        }

        [Theory]
        [InlineData(RecurrentAttentionType.Additive)]
        [InlineData(RecurrentAttentionType.Dot)]
        [InlineData(RecurrentAttentionType.General)]
        public void Step_GivesWhatPropagateGivesAtTheSamePosition(RecurrentAttentionType type)
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(type, NeuronType.LSTM, softMax: true));
            Quad[][] sequence = Sequence(6, 2);
            Quad[][] whole = network.Propagate(sequence);

            for (int pass = 0; pass < 2; pass++)
            {
                network.ResetState();
                for (int t = 0; t < sequence.Length; t++)
                {
                    Quad[] step = network.Step(sequence[t]);
                    for (int i = 0; i < step.Length; i++) Assert.Equal(whole[t][i], step[i], 5);
                }
            }
        }

        [Fact]
        public void ForwardAttentionIsCausal()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(RecurrentAttentionType.Additive));
            Quad[][] sequence = Sequence(6, 3);
            Quad[][] whole = network.Propagate(sequence);

            Quad[][] changed = sequence.Select(x => (Quad[])x.Clone()).ToArray();
            changed[5][0] += 1;
            Quad[][] other = network.Propagate(changed);

            Assert.Equal(Bits(whole.Take(5)), Bits(other.Take(5)));
            Assert.NotEqual(Bits(whole.Skip(5)), Bits(other.Skip(5)));
        }

        [Fact]
        public void BackwardAttentionSeesTheWholeSequence()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(RecurrentAttentionType.Dot, direction: RecurrentDirection.Both));
            Quad[][] sequence = Sequence(6, 3);
            Quad[][] whole = network.Propagate(sequence);

            Quad[][] changed = sequence.Select(x => (Quad[])x.Clone()).ToArray();
            changed[5][0] += 1;

            Assert.NotEqual(Bits(whole.Take(1)), Bits(network.Propagate(changed).Take(1)));
        }

        [Theory]
        [InlineData(RecurrentAttentionType.Additive)]
        [InlineData(RecurrentAttentionType.General)]
        public void SavesAndLoads(RecurrentAttentionType type)
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(type, optimizer: OptimizerTypes.Adam));
            Quad[][] sequence = Sequence(6, 5);
            network.Propagate(sequence);
            network.Backpropagate(Sequence(6, 9).Select(x => x.Select(v => v / 2).ToArray()).ToArray());

            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream);
            stream.Position = 0;
            var loaded = (IRecurrentNetwork)ModelSerializer.LoadSequence(stream);

            Assert.Equal(network.ParameterCount, loaded.ParameterCount);
            Assert.Equal(Bits(network.Propagate(sequence)), Bits(loaded.Propagate(sequence)));
        }

        [Fact]
        public void LearnsToRecallTheFirstInput()
        {
            // the output at the last step has to repeat the first input: attention reaches back to it directly
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 2, HiddenDimension = 8, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU,
                OptimizerType = OptimizerTypes.Adam, Seed = 3, Attention = RecurrentAttentionType.Additive, OutputApplySoftMax = true
            });
            var random = new Random(1);
            Quad[][] Make(int first) => Enumerable.Range(0, 6).Select(t => t == 0 ? new Quad[] { first, 1 - first } : new Quad[] { (Quad)random.NextDouble(), (Quad)random.NextDouble() }).ToArray();

            double Error()
            {
                double error = 0;
                for (int first = 0; first < 2; first++)
                {
                    Quad[] last = network.Propagate(Make(first))[5];
                    error += -Math.Log(last[first]);
                }

                return error;
            }

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            double start = Error();
            for (int epoch = 0; epoch < 400; epoch++)
            {
                int first = epoch % 2;
                Quad[][] targets = new Quad[6][];
                targets[5] = new Quad[] { first == 0 ? 1 : 0, first == 1 ? 1 : 0 };
                network.Propagate(Make(first));
                network.Backpropagate(targets);
            }

            Assert.True(Error() < start / 4, $"{Error()} from {start}");
        }

        [Fact]
        public void RejectsAnUnknownType()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRecurrent(Settings((RecurrentAttentionType)9)));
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
                for (int i = 0; i < outputs[t].Length; i++)
                {
                    double y = outputs[t][i], target = targets[t][i];
                    loss += softMax ? -target * Math.Log(Math.Max(y, 1e-7)) : (y - target) * (y - target) / 2;
                }
            }

            return loss;
        }
    }
}
