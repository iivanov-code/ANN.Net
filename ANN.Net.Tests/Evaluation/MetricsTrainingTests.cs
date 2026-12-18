using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Evaluation;
using ANN.Net.IdentityGenerators;
using ANN.Net.Recurrent;
using ANN.Net.Tests.Transformers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Evaluation
{
    /// <summary>
    /// Metrics of networks over data sets, and the validation metrics of the training loop: recorded every epoch, and
    /// watched by early stopping and the best network in their own direction
    /// </summary>
    public class MetricsTrainingTests
    {
        private static readonly Metric[] Binary = { Metric.Accuracy, Metric.RocAuc, Metric.AveragePrecision, Metric.BinaryF1, Metric.LogLoss, Metric.MeanSquaredError };

        private static IMatrixNetwork Matrix(int seed, int outputs = 1, float rate = 0.05f)
        {
            var settings = new NetworkSettings
            {
                Seed = seed,
                IdentityGenerator = new IncrementalGenerator(),
                LossType = LossFunctionTypes.Squared,
                InputSettings = new InputLayerSettings { NeuronsCount = 2, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
                OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Sigmoid, OptimizerType = OptimizerTypes.Adam }
            };
            var hidden = new RecurrentLayerSettings
            {
                NeuronsCount = 8, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam
            };

            IMatrixNetwork network;
            using (NetworkUtils.SeedRandom(seed))
            {
                network = NetworkFactory.BuildMatrixFFN(settings, hidden);
            }

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
            return network;
        }

        /// <summary>
        /// Points of the plane; class 1 where both coordinates have the same sign, with some labels flipped
        /// </summary>
        private static (Quad[][] Inputs, Quad[][] Targets) Quadrants(int count, int seed)
        {
            var random = new Random(seed);
            Quad[][] inputs = Enumerable.Range(0, count).Select(_ => new Quad[] { (Quad)((random.NextDouble() * 2) - 1), (Quad)((random.NextDouble() * 2) - 1) }).ToArray();
            Quad[][] targets = inputs.Select(x => new Quad[] { ((float)x[0] * (float)x[1] > 0) != (random.NextDouble() < 0.1) ? 1 : 0 }).ToArray();
            return (inputs, targets);
        }

        private static float[] Losses<T>(TrainingResult<T> result) =>
            result.History.SelectMany(x => new[] { (float)x.TrainingLoss, (float?)x.ValidationLoss ?? -1 }).ToArray();

        private static void Same(IReadOnlyDictionary<Metric, Quad> recorded, Func<Metric, Quad> expected)
        {
            foreach (KeyValuePair<Metric, Quad> pair in recorded) Assert.Equal((float)expected(pair.Key), (float)pair.Value, 5);
        }

        [Fact]
        public void Classify_IsTheReportOfThePropagatedOutputs()
        {
            IMatrixNetwork network = Matrix(2, outputs: 2);
            (Quad[][] inputs, Quad[][] binary) = Quadrants(30, 3);
            Quad[][] targets = binary.Select(x => (float)x[0] == 1 ? new Quad[] { 0, 1 } : new Quad[] { 1, 0 }).ToArray();
            Quad[][] outputs = inputs.Select(x => (Quad[])network.Propagate(x).Clone()).ToArray();

            ClassificationReport report = Metrics.Classify(network, inputs, targets);
            ClassificationReport expected = Metrics.Classification(outputs, targets);

            Assert.Equal(expected.ConfusionMatrix.ToArray(), report.ConfusionMatrix.ToArray());
            Assert.Equal((float)expected.RocAuc, (float)report.RocAuc);
            Assert.Equal((float)expected.LogLoss, (float)report.LogLoss);
            Assert.Equal((float)NetworkTrainer.Evaluate(network, inputs, targets, accuracy: true).Accuracy, (float)report.Accuracy, 6);

            RegressionReport regression = Metrics.Regress(network, inputs, targets);
            double squared = outputs.Zip(targets).Average(x => x.First.Zip(x.Second).Average(v => Math.Pow((float)v.First - (float)v.Second, 2)));
            Assert.Equal(squared, (float)regression.MeanSquaredError, 5);
        }

        [Fact]
        public void Fit_RecordsValidationMetricsWithoutChangingTraining()
        {
            (Quad[][] inputs, Quad[][] targets) = Quadrants(60, 4);
            var plain = new TrainingOptions { Epochs = 12, BatchSize = 4, Seed = 2, ValidationSplit = 0.25f, Accuracy = true };
            var measured = new TrainingOptions { Epochs = 12, BatchSize = 4, Seed = 2, ValidationSplit = 0.25f, Accuracy = true, Metrics = Binary };

            TrainingResult<IMatrixNetwork> without = NetworkTrainer.Fit(Matrix(5), inputs, targets, plain);
            IMatrixNetwork network = Matrix(5);
            TrainingResult<IMatrixNetwork> with = NetworkTrainer.Fit(network, inputs, targets, measured);

            // the default records no metrics, and measuring them changes nothing else
            Assert.All(without.History, x => Assert.Null(x.ValidationMetrics));
            Assert.Null(without.BestMetric);
            Assert.Equal(Losses(without), Losses(with));
            Assert.Equal(without.BestEpoch, with.BestEpoch);
            Assert.Equal(without.BestLoss, with.BestLoss);
            Assert.Null(with.BestMetric);

            Assert.All(with.History, x => Assert.Equal(Binary.OrderBy(m => m), x.ValidationMetrics.Keys.OrderBy(m => m)));
            Assert.All(with.History, x => Assert.Equal((float)x.ValidationAccuracy, (float)x.ValidationMetrics[Metric.Accuracy], 6));

            // the last epoch's metrics are those of the trained network on the validation split (the last quarter)
            ClassificationReport report = Metrics.Classify(network, inputs.Skip(45).ToArray(), targets.Skip(45).ToArray());
            RegressionReport regression = Metrics.Regress(network, inputs.Skip(45).ToArray(), targets.Skip(45).ToArray());
            Same(with.History[^1].ValidationMetrics, m => Metrics.IsRegression(m) ? regression.Value(m) : report.Value(m));
        }

        [Theory]
        [InlineData(Metric.RocAuc)]
        [InlineData(Metric.Accuracy)]
        [InlineData(Metric.LogLoss)]
        [InlineData(Metric.MeanAbsoluteError)]
        public void Fit_KeepsTheBestEpochOfTheMonitoredMetricInItsDirection(Metric metric)
        {
            (Quad[][] inputs, Quad[][] targets) = Quadrants(60, 6);
            IMatrixNetwork network = Matrix(7, rate: 0.1f);
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets,
                new TrainingOptions { Epochs = 25, BatchSize = 4, Seed = 3, ValidationSplit = 0.25f, MonitorMetric = metric });

            float[] values = result.History.Select(x => (float)x.ValidationMetrics[metric]).ToArray();
            float best = Metrics.HigherIsBetter(metric) ? values.Max() : values.Min();

            // the first epoch with the best value, whatever the loss did
            Assert.Equal(Array.IndexOf(values, best) + 1, result.BestEpoch);
            Assert.Equal(best, (float)result.BestMetric);
            Assert.Equal(result.History[result.BestEpoch - 1].ValidationLoss, result.BestLoss);
            Assert.True(result.History[result.BestEpoch - 1].Improved);
            Assert.Equal(Enumerable.Range(0, values.Length).Count(i => i == 0 || (Metrics.HigherIsBetter(metric) ? values[i] > values[..i].Max() : values[i] < values[..i].Min())),
                         result.History.Count(x => x.Improved));

            // the best network has the best epoch's weights
            Quad[][] validationInputs = inputs.Skip(45).ToArray(), validationTargets = targets.Skip(45).ToArray();
            Quad again = Metrics.IsRegression(metric)
                ? Metrics.Regress(result.BestNetwork, validationInputs, validationTargets).Value(metric)
                : Metrics.Classify(result.BestNetwork, validationInputs, validationTargets).Value(metric);
            Assert.Equal(best, (float)again, 5);
        }

        [Fact]
        public void Fit_StopsEarlyWhenTheMonitoredMetricStopsImproving()
        {
            Quad[][] inputs = { new Quad[] { 0, 0 }, new Quad[] { 0, 1 }, new Quad[] { 1, 0 }, new Quad[] { 1, 1 } };
            Quad[][] targets = { new Quad[] { 0 }, new Quad[] { 1 }, new Quad[] { 1 }, new Quad[] { 0 } };

            // accuracy on four samples takes few values, so it soon stays the same for the patience
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(Matrix(3), inputs, targets,
                new TrainingOptions { Epochs = 500, Seed = 1, ValidationInputs = inputs, ValidationTargets = targets, MonitorMetric = Metric.Accuracy, Patience = 5 });

            Assert.True(result.StoppedEarly);
            Assert.Equal(result.BestEpoch + 6, result.History.Count);
            Assert.All(result.History.Skip(result.BestEpoch), x => Assert.False(x.Improved));
            Assert.All(result.History.Skip(result.BestEpoch), x => Assert.True((float)x.ValidationMetrics[Metric.Accuracy] <= (float)result.BestMetric));
        }

        [Fact]
        public void Fit_ChecksTheMetricOptions()
        {
            (Quad[][] inputs, Quad[][] targets) = Quadrants(8, 1);
            IMatrixNetwork network = Matrix(1);

            // a monitored metric needs validation data
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions { Epochs = 1, MonitorMetric = Metric.RocAuc }));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Fit(network, inputs, targets,
                new TrainingOptions { Epochs = 1, ValidationSplit = 0.5f, Metrics = new[] { Metric.TopKAccuracy }, TopK = 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Fit(network, inputs, targets,
                new TrainingOptions { Epochs = 1, ValidationSplit = 0.5f, Metrics = new[] { (Metric)50 } }));

            // metrics without validation data are not measured
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions { Epochs = 1, Metrics = new[] { Metric.Accuracy } });
            Assert.Null(result.History[0].ValidationMetrics);
        }

        [Fact]
        public void Distill_RecordsAndMonitorsValidationMetrics()
        {
            (Quad[][] inputs, Quad[][] binary) = Quadrants(40, 8);
            Quad[][] targets = binary.Select(x => (float)x[0] == 1 ? new Quad[] { 0, 1 } : new Quad[] { 1, 0 }).ToArray();
            IConvolutionalNetwork student;
            using (NetworkUtils.SeedRandom(3))
            {
                student = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
                {
                    InputChannels = 1, InputHeight = 1, InputWidth = 2, OutputDimension = 2, OutputApplySoftMax = true, Seed = 3, OptimizerType = OptimizerTypes.Adam,
                    Layers = { new DenseLayerSettings { NeuronsCount = 8, ActivationType = ActivationTypes.HyperbolicTangens } }
                });
            }

            foreach (LearningRateOptimizer optimizer in student.Optimizers) optimizer.LearningRate = 0.05f;
            static Quad[] Teacher(Quad[] x) => (float)x[0] * (float)x[1] > 0 ? new Quad[] { 0.1f, 0.9f } : new Quad[] { 0.9f, 0.1f };

            TrainingResult<IConvolutionalNetwork> result = NetworkTrainer.Distill(student, Teacher, inputs, targets, new DistillationOptions
            {
                Alpha = 0.5f, Temperature = 2,
                Training = new TrainingOptions { Epochs = 5, Seed = 1, ValidationSplit = 0.25f, Metrics = new[] { Metric.Accuracy }, MonitorMetric = Metric.RocAuc }
            });

            ClassificationReport report = Metrics.Classify(student, inputs.Skip(30).ToArray(), targets.Skip(30).ToArray());
            Same(result.History[^1].ValidationMetrics, m => report.Value(m));
            Assert.Equal(result.History.Max(x => (float)x.ValidationMetrics[Metric.RocAuc]), (float)result.BestMetric);
        }

        private static RecurrentNetworkSettings Recurrent() => new RecurrentNetworkSettings
        {
            InputDimension = 3, HiddenDimension = 5, LayersCount = 1, OutputDimension = 2, CellType = NeuronType.GRU, OptimizerType = OptimizerTypes.Adam,
            Seed = 4, OutputApplySoftMax = true
        };

        private static (Quad[][][] Sequences, Quad[][][] Targets) Sequences(int count, int seed)
        {
            var random = new Random(seed);
            Quad[][][] sequences = Enumerable.Range(0, count).Select(_ => GradientChecker.RandomSequence(random, 4, 3)).ToArray();
            Quad[][][] targets = sequences.Select(s => s.Select((x, t) => t == 0 ? null : (float)x[0] > 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 }).ToArray()).ToArray();
            return (sequences, targets);
        }

        [Fact]
        public void FitSequences_RecordsMetricsOfTheLabelledPositions()
        {
            var (sequences, targets) = Sequences(24, 5);
            var (validation, validationTargets) = Sequences(8, 6);
            IRecurrentNetwork network;
            using (NetworkUtils.SeedRandom(4))
            {
                network = NetworkFactory.BuildRecurrent(Recurrent());
            }

            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.02f;
            TrainingResult<IRecurrentNetwork> result = NetworkTrainer.FitSequences(network, sequences, targets,
                new TrainingOptions { Epochs = 6, BatchSize = 4, Seed = 1, Accuracy = true, Metrics = new[] { Metric.Accuracy, Metric.MacroF1, Metric.RocAuc },
                                      MonitorMetric = Metric.MacroF1 },
                validation, validationTargets);

            Assert.All(result.History, x => Assert.Equal((float)x.ValidationAccuracy, (float)x.ValidationMetrics[Metric.Accuracy], 6));
            Assert.Equal(result.History.Max(x => (float)x.ValidationMetrics[Metric.MacroF1]), (float)result.BestMetric);

            ClassificationReport report = Metrics.ClassifySequences(network, validation, validationTargets);
            Assert.Equal(8 * 3, report.SampleCount);
            Same(result.History[^1].ValidationMetrics, m => report.Value(m));
            Assert.Equal((float)result.BestMetric, (float)Metrics.ClassifySequences(result.BestNetwork, validation, validationTargets).MacroF1, 5);
        }

        [Fact]
        public void FitEncoderDecoderAndGraphs_RecordMetrics()
        {
            var random = new Random(4);
            Quad[][][] sources = Enumerable.Range(0, 8).Select(_ => GradientChecker.RandomSequence(random, 5, 5)).ToArray();
            Quad[][][] inputs = Enumerable.Range(0, 8).Select(_ => GradientChecker.RandomSequence(random, 3, 4)).ToArray();
            Quad[][][] targets = sources.Select(s => Enumerable.Range(0, 3).Select(t => (float)s[t][0] > 0 ? new Quad[] { 1, 0, 0 } : new Quad[] { 0, 0, 1 }).ToArray()).ToArray();
            IEncoderDecoderNetwork encoderDecoder;
            using (NetworkUtils.SeedRandom(5))
            {
                encoderDecoder = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
                {
                    SourceDimension = 5, DecoderInputDimension = 4, ModelDimension = 6, HeadsCount = 2, FeedForwardDimension = 8, EncoderLayersCount = 1,
                    DecoderLayersCount = 1, OutputDimension = 3, MaxSourceLength = 7, MaxTargetLength = 6, OutputApplySoftMax = true,
                    OptimizerType = OptimizerTypes.Adam, Seed = 5
                });
            }

            foreach (LearningRateOptimizer optimizer in encoderDecoder.Optimizers) optimizer.LearningRate = 0.01f;
            TrainingResult<IEncoderDecoderNetwork> translated = NetworkTrainer.FitEncoderDecoder(encoderDecoder, sources.Take(6).ToArray(), inputs.Take(6).ToArray(),
                targets.Take(6).ToArray(), new TrainingOptions { Epochs = 3, BatchSize = 2, Seed = 1, Metrics = new[] { Metric.WeightedF1, Metric.TopKAccuracy }, TopK = 2 },
                (sources.Skip(6).ToArray(), inputs.Skip(6).ToArray(), targets.Skip(6).ToArray()));

            ClassificationReport report = Metrics.ClassifyEncoderDecoder(encoderDecoder, sources.Skip(6).ToArray(), inputs.Skip(6).ToArray(), targets.Skip(6).ToArray());
            Same(translated.History[^1].ValidationMetrics, m => report.Value(m, 2));

            (int, int)[] edges = { (0, 1), (1, 2), (2, 3), (3, 0), (1, 3) };
            GraphData[] graphs = Enumerable.Range(0, 8).Select(_ => new GraphData(GradientChecker.RandomSequence(random, 4, 3), edges)).ToArray();
            Quad[][][] labels = graphs.Select(g => new[] { g.NodeFeatures.Sum(x => (float)x[0]) > 0 ? new Quad[] { 1, 0 } : new Quad[] { 0, 1 } }).ToArray();
            IGraphNeuralNetwork graphNetwork;
            using (NetworkUtils.SeedRandom(3))
            {
                graphNetwork = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
                {
                    InputDimension = 3, HiddenDimension = 6, LayersCount = 2, OutputDimension = 2, LayerType = GraphLayerType.Convolution, HeadsCount = 2,
                    Readout = GraphReadout.Mean, ActivationType = ActivationTypes.HyperbolicTangens, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam,
                    Seed = 3
                });
            }

            foreach (LearningRateOptimizer optimizer in graphNetwork.Optimizers) optimizer.LearningRate = 0.02f;
            TrainingResult<IGraphNeuralNetwork> classified = NetworkTrainer.FitGraphs(graphNetwork, graphs, labels,
                new TrainingOptions { Epochs = 3, BatchSize = 2, Seed = 3, ValidationSplit = 0.25f, Metrics = new[] { Metric.Accuracy, Metric.LogLoss } });

            ClassificationReport graphReport = Metrics.ClassifyGraphs(graphNetwork, graphs.Skip(6).ToArray(), labels.Skip(6).ToArray());
            Assert.Equal(2, graphReport.SampleCount);
            Same(classified.History[^1].ValidationMetrics, m => graphReport.Value(m));
        }
    }
}
