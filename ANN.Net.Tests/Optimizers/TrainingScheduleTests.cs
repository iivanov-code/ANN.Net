using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Recurrent;
using ANN.Net.Tests.Transformers;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Learning rate schedules, clipping by the global gradient norm, and the training loop for sequence,
    /// encoder-decoder and graph networks
    /// </summary>
    public class TrainingScheduleTests
    {
        private static RecurrentNetworkSettings Recurrent(OptimizerTypes optimizer = OptimizerTypes.Adam) => new RecurrentNetworkSettings
        {
            InputDimension = 3, HiddenDimension = 5, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU, OptimizerType = optimizer,
            Seed = 4, OutputApplySoftMax = true
        };

        private static Quad[][] Sequence(Random random, int length) =>
            Enumerable.Range(0, length).Select(_ => Enumerable.Range(0, 3).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();

        private static Quad[][] Targets(Quad[][] sequence) => sequence.Select(x => (float)x[0] > 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 }).ToArray();

        private static (Quad[][][] Sequences, Quad[][][] Targets) Data(int count, int seed)
        {
            var random = new Random(seed);
            Quad[][][] sequences = Enumerable.Range(0, count).Select(_ => Sequence(random, 4)).ToArray();
            return (sequences, sequences.Select(Targets).ToArray());
        }

        private static int[] Bits(IEnumerable<Quad[]> values) => values.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        [Fact]
        public void Schedules_GiveTheirFactors()
        {
            Assert.Equal(1, LearningRateSchedule.Constant().Factor(1000));
            Assert.Equal(new[] { 1, 1, 0.5, 0.5, 0.25 }, Enumerable.Range(0, 5).Select(LearningRateSchedule.StepDecay(2, 0.5f).Factor));
            Assert.Equal(0.81, LearningRateSchedule.Exponential(0.9f).Factor(2), 6);
            Assert.Equal(new[] { 1, 0.75, 0.5, 0.25, 0, 0 }, Enumerable.Range(0, 6).Select(LearningRateSchedule.Linear(4).Factor), new Tolerance());
            Assert.Equal(0.2, LearningRateSchedule.Linear(2, 0.2f).Factor(5), 6);

            LearningRateSchedule cosine = LearningRateSchedule.Cosine(10, 0.1f);
            Assert.Equal(1, cosine.Factor(0), 6);
            Assert.Equal(0.55, cosine.Factor(5), 6);
            Assert.Equal(0.1, cosine.Factor(10), 6);
            Assert.Equal(0.1, cosine.Factor(50), 6);

            LearningRateSchedule restarts = LearningRateSchedule.CosineWithRestarts(4, 0, 2);
            Assert.Equal(1, restarts.Factor(4), 6);
            Assert.Equal(0.5, restarts.Factor(8), 6);
            Assert.Equal(1, restarts.Factor(12), 6);

            Assert.Equal(new[] { 0.2, 0.6, 1, 0.6, 0.2, 0.6 }, Enumerable.Range(0, 6).Select(LearningRateSchedule.Triangular(2, 0.2f).Factor), new Tolerance());

            LearningRateSchedule inverse = LearningRateSchedule.InverseSquareRoot(4);
            Assert.Equal(0.25, inverse.Factor(0), 6);
            Assert.Equal(1, inverse.Factor(3), 6);
            Assert.Equal(0.5, inverse.Factor(15), 6);
        }

        [Fact]
        public void Warmup_RisesLinearlyThenRunsTheSchedule()
        {
            LearningRateSchedule schedule = LearningRateSchedule.StepDecay(2, 0.5f).WithWarmup(4);

            Assert.Equal(new[] { 0.25, 0.5, 0.75, 1, 1, 1, 0.5, 0.5, 0.25 }, Enumerable.Range(0, 9).Select(schedule.Factor), new Tolerance());
            Assert.Equal(0.55, LearningRateSchedule.Constant().WithWarmup(2, 0.1f).Factor(0), 6);
        }

        [Fact]
        public void Schedules_RejectInvalidArguments()
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.StepDecay(0, 0.5f));
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.Exponential(-1));
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.Cosine(10, float.NaN));
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.CosineWithRestarts(3, 0, 0));
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.Constant().WithWarmup(0));
            Assert.Throws<ArgumentOutOfRangeException>(() => LearningRateSchedule.Constant().Factor(-1));
        }

        [Fact]
        public void Scheduler_SetsAndRestoresTheLearningRates()
        {
            var optimizers = new LearningRateOptimizer[] { new ArrayOptimizer(OptimizerTypes.Adam, 3), new ArrayOptimizer(OptimizerTypes.Normal, 2) };
            optimizers[0].LearningRate = 0.1f;
            optimizers[1].LearningRate = 0.4f;

            var scheduler = new LearningRateScheduler(optimizers, LearningRateSchedule.Exponential(0.5f));
            Assert.Equal(0.1f, (float)optimizers[0].LearningRate);
            scheduler.Advance();
            scheduler.Advance();
            Assert.Equal(2, scheduler.Step);
            Assert.Equal(0.25, scheduler.Factor);
            Assert.Equal(0.025f, (float)optimizers[0].LearningRate, 6);
            Assert.Equal(0.1f, (float)optimizers[1].LearningRate, 6);

            scheduler.Restore();
            Assert.Equal(0.1f, (float)optimizers[0].LearningRate);
            Assert.Equal(0.4f, (float)optimizers[1].LearningRate);
        }

        [Fact]
        public void FitSequences_FollowsTheScheduleUpdateByUpdate()
        {
            var (sequences, targets) = Data(6, 1);
            LearningRateSchedule schedule = LearningRateSchedule.Cosine(6).WithWarmup(2);
            IRecurrentNetwork fitted = NetworkFactory.BuildRecurrent(Recurrent());
            IRecurrentNetwork manual = NetworkFactory.BuildRecurrent(Recurrent());
            const float rate = 0.01f;
            foreach (LearningRateOptimizer optimizer in fitted.Optimizers.Concat(manual.Optimizers)) optimizer.LearningRate = rate;

            TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(fitted, sequences, targets,
                new TrainingOptions { Epochs = 2, BatchSize = 2, Shuffle = false, Schedule = schedule, KeepBestNetwork = false });

            int step = 0;
            for (int epoch = 0; epoch < 2; epoch++)
            {
                for (int start = 0; start < 6; start += 2)
                {
                    foreach (LearningRateOptimizer optimizer in manual.Optimizers) optimizer.LearningRate = (float)(rate * schedule.Factor(step));
                    manual.TrainBatch(sequences.Skip(start).Take(2).ToArray(), targets.Skip(start).Take(2).ToArray());
                    step++;
                }
            }

            Assert.Equal(Bits(manual.Propagate(sequences[0])), Bits(fitted.Propagate(sequences[0])));
            Assert.Equal(new double?[] { schedule.Factor(3), schedule.Factor(6) }, result.History.Select(x => x.LearningRateFactor));
            Assert.All(fitted.Optimizers, x => Assert.Equal(rate, (float)x.LearningRate));
        }

        [Fact]
        public void Fit_WithoutScheduleRecordsNoFactor()
        {
            var (sequences, targets) = Data(4, 2);
            TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(NetworkFactory.BuildRecurrent(Recurrent()), sequences, targets,
                                                                                   new TrainingOptions { Epochs = 1 });

            Assert.Null(result.History[0].LearningRateFactor);
        }

        [Fact]
        public void Clipping_ScalesTheUpdateToTheMaximumNorm()
        {
            var (sequences, targets) = Data(4, 3);
            var plain = new RecurrentNetwork(Recurrent(OptimizerTypes.Normal));
            var clipped = new RecurrentNetwork(Recurrent(OptimizerTypes.Normal));
            var loose = new RecurrentNetwork(Recurrent(OptimizerTypes.Normal));
            foreach (var network in new[] { plain, clipped, loose })
            {
                foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 1;
            }

            List<Quad[]> before = plain.Tensors.Select(x => (Quad[])x.Values.Clone()).ToList();
            plain.TrainBatch(sequences, targets);
            double[][] step = plain.Tensors.Select((x, k) => x.Values.Select((v, i) => (double)before[k][i] - v).ToArray()).ToArray();
            double norm = Math.Sqrt(step.Sum(x => x.Sum(v => v * v)));

            float maximum = (float)(norm / 4);
            clipped.TrainBatch(sequences, targets, new BatchOptions { MaxGradientNorm = maximum });
            for (int k = 0; k < step.Length; k++)
            {
                for (int i = 0; i < step[k].Length; i++) Assert.Equal(step[k][i] / 4, before[k][i] - clipped.Tensors[k].Values[i], 5);
            }

            // a norm under the maximum is left alone
            loose.TrainBatch(sequences, targets, new BatchOptions { MaxGradientNorm = (float)(norm * 2) });
            Assert.Equal(Bits(plain.Tensors.Select(x => x.Values)), Bits(loose.Tensors.Select(x => x.Values)));
        }

        [Fact]
        public void Clipping_RejectsANegativeNorm()
        {
            var (sequences, targets) = Data(2, 3);
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkFactory.BuildRecurrent(Recurrent()).TrainBatch(sequences, targets, new BatchOptions { MaxGradientNorm = -1 }));
        }

        [Fact]
        public void FitSequences_LearnsValidatesAndKeepsTheBestNetwork()
        {
            var (sequences, targets) = Data(40, 5);
            var (validation, validationTargets) = Data(10, 6);
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Recurrent());
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;

            TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(network, sequences, targets,
                new TrainingOptions { Epochs = 15, BatchSize = 4, Seed = 1, Accuracy = true, BatchOptions = new BatchOptions { MaxGradientNorm = 5 } },
                validation, validationTargets);

            Assert.Equal(15, result.History.Count);
            Assert.True((float)result.History[^1].ValidationLoss < (float)result.History[0].ValidationLoss);
            Assert.True((float)result.History[^1].ValidationAccuracy > 0.8f, $"{result.History[^1].ValidationAccuracy}");
            Assert.NotNull(result.BestNetwork);
            Assert.NotSame(network, result.BestNetwork);
        }

        [Fact]
        public void FitSequences_SplitsOffValidationAndStopsEarly()
        {
            var (sequences, targets) = Data(20, 7);
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(Recurrent());
            int epochs = 0;

            TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(network, sequences, targets,
                new TrainingOptions { Epochs = 5, ValidationSplit = 0.25f, EpochCompleted = _ => ++epochs < 2 });

            Assert.True(result.Cancelled);
            Assert.Equal(2, result.History.Count);
            Assert.All(result.History, x => Assert.NotNull(x.ValidationLoss));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.FitSequences(network, sequences, targets, new TrainingOptions { ValidationSplit = 0.2f },
                                                                              sequences, targets));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.FitSequences(network, sequences, targets.Take(3).ToArray()));
        }

        [Fact]
        public void FitSequences_TrainsATransformer()
        {
            var random = new Random(2);
            Quad[][][] sequences = Enumerable.Range(0, 12).Select(_ => GradientChecker.RandomSequence(random, 4, 4)).ToArray();
            Quad[][][] targets = sequences.Select(s => s.Select(x => (float)x[0] > 0 ? new Quad[] { 1, 0, 0, 0 } : new Quad[] { 0, 1, 0, 0 }).ToArray()).ToArray();
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 1, OutputDimension = 4,
                MaxSequenceLength = 6, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Seed = 3
            });

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            TrainingResult<ISequenceNetwork> result = NetworkTrainer.FitSequences(network, sequences, targets,
                new TrainingOptions { Epochs = 10, BatchSize = 3, Seed = 2, Schedule = LearningRateSchedule.Constant().WithWarmup(4) });

            Assert.True((float)result.History[^1].TrainingLoss < (float)result.History[0].TrainingLoss, string.Join(" ", result.History.Select(x => x.TrainingLoss)));
            Assert.NotNull(result.BestNetwork);
        }

        [Fact]
        public void FitEncoderDecoder_Trains()
        {
            var random = new Random(4);
            Quad[][][] sources = Enumerable.Range(0, 8).Select(_ => GradientChecker.RandomSequence(random, 5, 5)).ToArray();
            Quad[][][] inputs = Enumerable.Range(0, 8).Select(_ => GradientChecker.RandomSequence(random, 3, 4)).ToArray();
            Quad[][][] targets = sources.Select(s => Enumerable.Range(0, 3).Select(t => (float)s[t][0] > 0 ? new Quad[] { 1, 0, 0 } : new Quad[] { 0, 0, 1 }).ToArray()).ToArray();
            IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
            {
                SourceDimension = 5, DecoderInputDimension = 4, ModelDimension = 6, HeadsCount = 2, FeedForwardDimension = 8, EncoderLayersCount = 1,
                DecoderLayersCount = 1, OutputDimension = 3, MaxSourceLength = 7, MaxTargetLength = 6, OutputApplySoftMax = true,
                OptimizerType = OptimizerTypes.Adam, Seed = 5
            });

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
            TrainingResult<IEncoderDecoderNetwork> result = NetworkTrainer.FitEncoderDecoder(network, sources.Take(6).ToArray(), inputs.Take(6).ToArray(),
                targets.Take(6).ToArray(), new TrainingOptions { Epochs = 8, BatchSize = 2, Seed = 1, Accuracy = true },
                (sources.Skip(6).ToArray(), inputs.Skip(6).ToArray(), targets.Skip(6).ToArray()));

            Assert.Equal(8, result.History.Count);
            Assert.True((float)result.History[^1].TrainingLoss < (float)result.History[0].TrainingLoss, string.Join(" ", result.History.Select(x => x.TrainingLoss)));
            Assert.All(result.History, x => Assert.NotNull(x.ValidationAccuracy));
            Assert.NotNull(result.BestNetwork);
            Assert.Throws<ArgumentException>(() => NetworkTrainer.FitEncoderDecoder(network, sources, inputs.Take(2).ToArray(), targets));
        }

        [Fact]
        public void FitGraphs_Trains()
        {
            var random = new Random(6);
            (int, int)[] edges = { (0, 1), (1, 2), (2, 3), (3, 0), (1, 3) };
            GraphData[] graphs = Enumerable.Range(0, 8).Select(_ => new GraphData(GradientChecker.RandomSequence(random, 4, 3), edges)).ToArray();
            Quad[][][] targets = graphs.Select(g => new[] { g.NodeFeatures.Sum(x => (float)x[0]) > 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 } }).ToArray();
            IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
            {
                InputDimension = 3, HiddenDimension = 6, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Convolution, HeadsCount = 2,
                Readout = GraphReadout.Mean, ActivationType = ActivationTypes.HyperbolicTangens, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam,
                Seed = 3
            });

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            TrainingResult<IGraphNeuralNetwork> result = NetworkTrainer.FitGraphs(network, graphs, targets,
                new TrainingOptions { Epochs = 10, BatchSize = 2, Seed = 3, ValidationSplit = 0.25f, Schedule = LearningRateSchedule.Linear(30, 0.1f) });

            Assert.Equal(10, result.History.Count);
            Assert.True((float)result.History[^1].TrainingLoss < (float)result.History[0].TrainingLoss);
            Assert.NotNull(result.BestNetwork);
            Assert.Equal(1 - (0.9 * 30 / 30), result.History[^1].LearningRateFactor.Value, 5);
        }

        private sealed class Tolerance : IEqualityComparer<double>
        {
            public bool Equals(double x, double y) => Math.Abs(x - y) < 1e-6;

            public int GetHashCode(double obj) => 0;
        }
    }
}
