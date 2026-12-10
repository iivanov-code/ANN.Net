using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using Xunit;

namespace ANN.Net.Tests.Recurrent
{
    /// <summary>
    /// Recurrent networks that read backwards or both ways (<see cref="RecurrentNetworkSettings.Direction"/>); their
    /// gradients are checked in <see cref="RecurrentGradientTests"/>
    /// </summary>
    public class BidirectionalTests
    {
        private static RecurrentNetworkSettings Settings(RecurrentDirection direction, NeuronType cell = NeuronType.LSTM, int inputs = 3, int outputs = 2, int layers = 2) =>
            new RecurrentNetworkSettings
            {
                InputDimension = (ushort)inputs, HiddenDimension = 6, LayersCount = (ushort)layers, OutputDimension = (ushort)outputs, CellType = cell,
                OptimizerType = OptimizerTypes.Adam, Seed = 9, Direction = direction
            };

        private static Quad[][] Sequence(int length, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, 3).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        private static int[] Bits(IEnumerable<Quad[]> values) => values.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        [Theory]
        [InlineData(NeuronType.LSTM)]
        [InlineData(NeuronType.GRU)]
        [InlineData(NeuronType.RNN)]
        public void Backward_IsTheForwardNetworkOnTheReversedSequence(NeuronType cell)
        {
            IRecurrentNetwork backward = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Backward, cell));
            IRecurrentNetwork forward = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Forward, cell));
            Quad[][] sequence = Sequence(7, 1);

            // the same seed draws the same weights, which read the steps in the other order
            Assert.Equal(Bits(forward.Propagate(sequence.Reverse().ToArray()).Reverse()), Bits(backward.Propagate(sequence)));
            Assert.Equal(forward.ParameterCount, backward.ParameterCount);
        }

        [Fact]
        public void Both_HasTwoLayersPerLevel()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Both, NeuronType.RNN));

            // level 1: two layers on 3 inputs; level 2: two layers on 12; output from 12
            Assert.Equal((2 * (((3 + 6) * 6) + 6)) + (2 * (((12 + 6) * 6) + 6)) + (12 * 2) + 2, network.ParameterCount);
            Assert.Equal(6, network.HiddenDimension);
            Assert.Equal(2, network.LayersCount);
            Assert.Equal(7, network.Propagate(Sequence(7, 2)).Length);
        }

        [Fact]
        public void Both_SeesTheFuture()
        {
            // the output at every step is the input of the next step, which only a network that reads backwards can know
            var random = new Random(4);
            List<int[]> sequences = Enumerable.Range(0, 24).Select(_ => Enumerable.Range(0, 6).Select(_ => random.Next(3)).ToArray()).ToList();
            List<int[]> unseen = Enumerable.Range(0, 24).Select(_ => Enumerable.Range(0, 6).Select(_ => random.Next(3)).ToArray()).ToList();
            Quad[][] OneHot(IEnumerable<int> tokens) => tokens.Select(t => Enumerable.Range(0, 3).Select(i => (Quad)(i == t ? 1 : 0)).ToArray()).ToArray();

            double Error(RecurrentDirection direction)
            {
                RecurrentNetworkSettings settings = Settings(direction, NeuronType.GRU, inputs: 3, outputs: 3, layers: 1);
                settings.OutputApplySoftMax = true;
                IRecurrentNetwork network = NetworkFactory.BuildRecurrent(settings);
                foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;

                for (int epoch = 0; epoch < 60; epoch++)
                {
                    foreach (int[] sequence in sequences)
                    {
                        network.Propagate(OneHot(sequence));
                        network.Backpropagate(OneHot(sequence.Skip(1)).Append(null).ToArray());
                    }
                }

                // share of the next tokens of unseen sequences predicted right
                int right = 0, total = 0;
                foreach (int[] sequence in unseen)
                {
                    Quad[][] outputs = network.Propagate(OneHot(sequence));
                    for (int t = 0; t < sequence.Length - 1; t++, total++)
                    {
                        if (Array.IndexOf(outputs[t], outputs[t].Max()) == sequence[t + 1]) right++;
                    }
                }

                return 1 - ((double)right / total);
            }

            double both = Error(RecurrentDirection.Both), forward = Error(RecurrentDirection.Forward);
            Assert.True(both < 0.05 && forward > 0.4, $"both {both}, forward {forward}");
        }

        [Theory]
        [InlineData(RecurrentDirection.Backward)]
        [InlineData(RecurrentDirection.Both)]
        public void ReadingBackwards_CannotRunStepByStep(RecurrentDirection direction)
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(direction));

            Assert.Throws<NotSupportedException>(() => network.Step(new Quad[] { 1, 2, 3 }));
        }

        [Fact]
        public void InvalidDirection_Throws()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRecurrent(Settings(0)));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildRecurrent(Settings((RecurrentDirection)4)));
        }

        [Fact]
        public void Both_TrainsInBatchesAsOneByOne()
        {
            IRecurrentNetwork batched = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Both, NeuronType.LSTMPeepHole));
            IRecurrentNetwork single = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Both, NeuronType.LSTMPeepHole));
            foreach (LearningRateOptimizer optimizer in batched.Optimizers.Concat(single.Optimizers)) optimizer.LearningRate = 0.01f;
            Quad[][] sequence = Sequence(5, 3);
            Quad[][] targets = Sequence(5, 4).Select(x => x.Take(2).ToArray()).ToArray();

            // a batch of one sequence is one step of the single network
            for (int i = 0; i < 3; i++)
            {
                batched.TrainBatch(new[] { sequence }, new[] { targets });
                single.Propagate(sequence);
                single.Backpropagate(targets);
            }

            Assert.Equal(Bits(single.Propagate(sequence)), Bits(batched.Propagate(sequence)));
        }

        [Fact]
        public void Both_SavesAndLoads()
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Settings(RecurrentDirection.Both, NeuronType.GRU));
            using var stream = new MemoryStream();
            ModelSerializer.Save(network, stream);
            stream.Position = 0;

            var loaded = (IRecurrentNetwork)ModelSerializer.LoadSequence(stream);

            Quad[][] sequence = Sequence(6, 5);
            Assert.Equal(Bits(network.Propagate(sequence)), Bits(loaded.Propagate(sequence)));
            Assert.Throws<NotSupportedException>(() => loaded.Step(new Quad[] { 1, 2, 3 }));
        }
    }
}
