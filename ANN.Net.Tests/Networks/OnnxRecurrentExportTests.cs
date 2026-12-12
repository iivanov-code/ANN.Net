using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Recurrent;
using Microsoft.ML.OnnxRuntime;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Recurrent networks exported by <see cref="OnnxExporter.ExportRecurrent(IRecurrentNetwork, OnnxExportOptions)"/> compute in
    /// ONNX Runtime what <see cref="ISequenceNetwork.Propagate"/> computes for every sequence of a batch
    /// </summary>
    public class OnnxRecurrentExportTests
    {
        private const int Inputs = 3;
        private const int Outputs = 4;

        /// <summary>
        /// Every cell; a GRU both with the reset gate before and after the recurrent weights
        /// </summary>
        private static readonly (NeuronType Cell, bool ResetAfter)[] Cells =
        {
            (NeuronType.LSTM, false), (NeuronType.LSTMPeepHole, false), (NeuronType.GRU, false), (NeuronType.GRU, true), (NeuronType.RNN, false)
        };
        private static readonly RecurrentDirection[] Directions = { RecurrentDirection.Forward, RecurrentDirection.Backward, RecurrentDirection.Both };

        public static TheoryData<NeuronType, bool, RecurrentDirection, int, bool> Stacks()
        {
            var data = new TheoryData<NeuronType, bool, RecurrentDirection, int, bool>();
            foreach ((NeuronType cell, bool resetAfter) in Cells)
            {
                foreach (RecurrentDirection direction in Directions)
                {
                    foreach (int layers in new[] { 1, 2 })
                    {
                        foreach (bool softMax in new[] { false, true }) data.Add(cell, resetAfter, direction, layers, softMax);
                    }
                }
            }

            return data;
        }

        public static TheoryData<RecurrentAttentionType, NeuronType, bool, RecurrentDirection, bool> Attentions()
        {
            var data = new TheoryData<RecurrentAttentionType, NeuronType, bool, RecurrentDirection, bool>();
            int index = 0;
            foreach (RecurrentAttentionType attention in new[] { RecurrentAttentionType.Additive, RecurrentAttentionType.Dot, RecurrentAttentionType.General })
            {
                foreach ((NeuronType cell, bool resetAfter) in Cells)
                {
                    foreach (RecurrentDirection direction in Directions) data.Add(attention, cell, resetAfter, direction, index++ % 2 == 0);
                }
            }

            return data;
        }

        /// <summary>
        /// A network with random weights and biases, all of them away from 0
        /// </summary>
        private static RecurrentNetwork Network(NeuronType cell, RecurrentDirection direction, int layers, bool softMax,
                                                RecurrentAttentionType attention = RecurrentAttentionType.None, int seed = 3, bool resetAfter = false)
        {
            var network = (RecurrentNetwork)NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = Inputs, HiddenDimension = 5, LayersCount = (ushort)layers, OutputDimension = Outputs, CellType = cell, GruResetAfter = resetAfter,
                Direction = direction, OutputApplySoftMax = softMax, Attention = attention, AttentionDimension = 6, Seed = seed
            });

            var random = new Random(seed);
            foreach (var link in network.EnumerateTensors().Links)
            {
                Span<Quad> values = link.Values();
                for (int i = 0; i < values.Length; i++) values[i] = (Quad)((random.NextDouble() * 1.6) - 0.8);
            }

            return network;
        }

        private static Quad[][][] Batch(int sequences, int steps, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, sequences)
                             .Select(_ => Enumerable.Range(0, steps).Select(_ => Enumerable.Range(0, Inputs).Select(_ => (Quad)((random.NextDouble() * 4) - 2)).ToArray()).ToArray())
                             .ToArray();
        }

        /// <summary>
        /// Runs the exported model on the batch and compares every output of every step with the network's
        /// </summary>
        private static void AssertSameAsNetwork(IRecurrentNetwork network, byte[] model, Quad[][][] batch, string inputName = "input")
        {
            int steps = batch[0].Length;
            float[] data = batch.SelectMany(s => s.SelectMany(v => v.Select(x => (float)x))).ToArray();
            OnnxTensor output = OnnxExportTests.RunModel(model, new Dictionary<string, OnnxTensor> { [inputName] = new OnnxTensor(data, batch.Length, steps, Inputs) });

            Assert.Equal(new[] { batch.Length, steps, Outputs }, output.Shape);
            float[] expected = batch.SelectMany(s => network.Propagate(s).SelectMany(v => v.Select(x => (float)x))).ToArray();
            OnnxExportTests.AssertClose(expected, output.Data, "ONNX Runtime");
        }

        [Theory]
        [MemberData(nameof(Stacks))]
        public void EveryCellDirectionAndStack_MatchesPropagate(NeuronType cell, bool resetAfter, RecurrentDirection direction, int layers, bool softMax)
        {
            RecurrentNetwork network = Network(cell, direction, layers, softMax, resetAfter: resetAfter);

            AssertSameAsNetwork(network, OnnxExporter.ExportRecurrent(network), Batch(3, 6, 11));
        }

        [Theory]
        [MemberData(nameof(Stacks))]
        public void Export_ConvertsBackToAnEqualNetwork(NeuronType cell, bool resetAfter, RecurrentDirection direction, int layers, bool softMax)
        {
            RecurrentNetwork network = Network(cell, direction, layers, softMax, resetAfter: resetAfter);

            IRecurrentNetwork converted = OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(OnnxExporter.ExportRecurrent(network)));

            Assert.Equal(direction, ((RecurrentNetwork)converted).Direction);
            Assert.Equal(cell, ((RecurrentNetwork)converted).CellType);
            Assert.Equal(resetAfter, ((RecurrentNetwork)converted).GruResetAfter);
            Assert.Equal(network.ParameterCount, converted.ParameterCount);
            foreach (Quad[][] sequence in Batch(3, 6, 21))
            {
                float[] expected = network.Propagate(sequence).SelectMany(v => v.Select(x => (float)x)).ToArray();
                float[] actual = converted.Propagate(sequence).SelectMany(v => v.Select(x => (float)x)).ToArray();
                OnnxExportTests.AssertClose(expected, actual, "the converted network");
            }
        }

        [Fact]
        public void ExportWithAttention_IsNotConvertedBack()
        {
            RecurrentNetwork network = Network(NeuronType.GRU, RecurrentDirection.Forward, 1, false, RecurrentAttentionType.Dot);

            Assert.Throws<NotSupportedException>(() => OnnxImporter.ToRecurrentNetwork(OnnxImporter.Load(OnnxExporter.ExportRecurrent(network))));
        }

        [Fact]
        public void SequenceExport_RoutesRecurrentNetworks()
        {
            RecurrentNetwork network = Network(NeuronType.LSTM, RecurrentDirection.Both, 2, true, RecurrentAttentionType.General);

            byte[] model = OnnxExporter.Export((ISequenceNetwork)network, new OnnxSequenceExportOptions { InputName = "tokens", OutputName = "scores" });

            AssertSameAsNetwork(network, model, Batch(2, 5, 13), "tokens");
        }

        [Theory]
        [MemberData(nameof(Attentions))]
        public void EveryAttention_MatchesPropagate(RecurrentAttentionType attention, NeuronType cell, bool resetAfter, RecurrentDirection direction, bool softMax)
        {
            RecurrentNetwork network = Network(cell, direction, 2, softMax, attention, resetAfter: resetAfter);

            AssertSameAsNetwork(network, OnnxExporter.ExportRecurrent(network), Batch(3, 6, 12));
        }

        [Theory]
        [InlineData(RecurrentAttentionType.None)]
        [InlineData(RecurrentAttentionType.Additive)]
        public void OneModel_TakesAnyBatchAndSequenceLength(RecurrentAttentionType attention)
        {
            RecurrentNetwork network = Network(NeuronType.LSTMPeepHole, RecurrentDirection.Both, 2, true, attention);
            byte[] model = OnnxExporter.ExportRecurrent(network);

            AssertSameAsNetwork(network, model, Batch(1, 1, 13));
            AssertSameAsNetwork(network, model, Batch(2, 9, 14));
            AssertSameAsNetwork(network, model, Batch(5, 3, 15));
        }

        [Fact]
        public void Export_DeclaresTheInputAndOutputLayout()
        {
            RecurrentNetwork network = Network(NeuronType.GRU, RecurrentDirection.Forward, 1, false);
            var options = new OnnxExportOptions { InputName = "tokens", OutputName = "scores" };
            byte[] model = OnnxExporter.ExportRecurrent(network, options);

            using var session = new InferenceSession(model);
            Assert.Equal(new[] { "tokens" }, session.InputNames);
            Assert.Equal(new[] { "scores" }, session.OutputNames);
            Assert.Equal(new[] { -1, -1, Inputs }, session.InputMetadata["tokens"].Dimensions);
            Assert.Equal(new[] { "batch", "sequence", string.Empty }, session.InputMetadata["tokens"].SymbolicDimensions);
            Assert.Equal(new[] { -1, -1, Outputs }, session.OutputMetadata["scores"].Dimensions);

            AssertSameAsNetwork(network, model, Batch(2, 4, 16), "tokens");
        }

        [Fact]
        public void Export_RejectsWhatItCannotExport()
        {
            RecurrentNetwork network = Network(NeuronType.RNN, RecurrentDirection.Forward, 1, false);

            Assert.Throws<NotSupportedException>(() => OnnxExporter.ExportRecurrent(network, new OnnxExportOptions { WeightPrecision = WeightPrecision.Int8 }));
            Assert.Throws<ArgumentNullException>(() => OnnxExporter.ExportRecurrent(null));
        }
    }
}
