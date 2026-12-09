using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// The training loop: epochs, batches, validation, early stopping and the best network; and the loss of a
    /// propagation without training, which validation uses
    /// </summary>
    public class NetworkTrainerTests
    {
        private static readonly Quad[][] XorInputs = { new Quad[] { 0, 0 }, new Quad[] { 0, 1 }, new Quad[] { 1, 0 }, new Quad[] { 1, 1 } };
        private static readonly Quad[][] XorTargets = { new Quad[] { 0 }, new Quad[] { 1 }, new Quad[] { 1 }, new Quad[] { 0 } };

        private static NetworkSettings Settings(int inputs, int outputs, int seed, OptimizerTypes optimizer) => new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = LossFunctionTypes.Squared,
            InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Sigmoid, OptimizerType = optimizer }
        };

        private static RecurrentLayerSettings Hidden(ushort neurons, OptimizerTypes optimizer, float dropout = 0) => new RecurrentLayerSettings
        {
            NeuronsCount = neurons, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, Dropout = dropout
        };

        private static IMatrixNetwork Matrix(int seed = 3, float rate = 0.05f, float dropout = 0, int inputs = 2, int outputs = 1)
        {
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(Settings(inputs, outputs, seed, OptimizerTypes.Adam), Hidden(8, OptimizerTypes.Adam, dropout));
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = rate;
            return network;
        }

        /// <summary>
        /// Noisy samples of a smooth function, so more training stops helping the validation loss at some point
        /// </summary>
        private static (Quad[][] Inputs, Quad[][] Targets) Regression(int count, int seed)
        {
            var random = new Random(seed);
            Quad[][] inputs = Enumerable.Range(0, count).Select(_ => new Quad[] { (Quad)((random.NextDouble() * 2) - 1), (Quad)((random.NextDouble() * 2) - 1) }).ToArray();
            Quad[][] targets = inputs.Select(x => new Quad[] { (Quad)(0.5 + (0.3 * Math.Sin(3 * (float)x[0]) * (float)x[1]) + (0.1 * ((random.NextDouble() * 2) - 1))) }).ToArray();
            return (inputs, targets);
        }

        private static float[] Losses(TrainingResult<IMatrixNetwork> result) =>
            result.History.SelectMany(x => new[] { (float)x.TrainingLoss, (float?)x.ValidationLoss ?? -1 }).ToArray();

        [Fact]
        public void Fit_LearnsXorSampleBySample()
        {
            IMatrixNetwork network = Matrix();
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, XorInputs, XorTargets, new TrainingOptions { Epochs = 600, Seed = 1, Accuracy = true });

            Assert.Equal(600, result.History.Count);
            Assert.False(result.StoppedEarly || result.Diverged || result.Cancelled);
            Assert.Equal(1, (float)result.History[^1].TrainingAccuracy);
            Assert.True((float)result.History[^1].TrainingLoss < 0.01f, $"loss {(float)result.History[^1].TrainingLoss}");
            Assert.Equal(result.History.Select(x => (float)x.TrainingLoss).Min(), (float)result.BestLoss);
            Assert.True(result.History[result.BestEpoch - 1].Improved);
            Assert.All(XorInputs.Zip(XorTargets), x => Assert.Equal((float)x.Second[0], (float)network.Propagate(x.First)[0], 0.2f));
        }

        [Fact]
        public void Fit_LearnsXorInBatchesAndTheSameSeedGivesTheSameHistory()
        {
            var options = new TrainingOptions { Epochs = 30, BatchSize = 2, Seed = 4, ValidationInputs = XorInputs, ValidationTargets = XorTargets };

            float[] first = Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, options));
            float[] second = Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, options));
            options.Seed = 5;
            float[] reshuffled = Losses(NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, options));

            Assert.Equal(first, second);
            Assert.NotEqual(first, reshuffled);
        }

        [Fact]
        public void Fit_StopsWhenTheValidationLossNoLongerImprovesAndKeepsTheBestNetwork()
        {
            (Quad[][] inputs, Quad[][] targets) = Regression(30, 1);
            (Quad[][] validationInputs, Quad[][] validationTargets) = Regression(30, 2);
            IMatrixNetwork network = Matrix(rate: 0.2f);
            var bestByEpoch = new Dictionary<int, float>();

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
            {
                Epochs = 400, Seed = 2, Patience = 5, ValidationInputs = validationInputs, ValidationTargets = validationTargets,
                EpochCompleted = epoch =>
                {
                    bestByEpoch[epoch.Epoch] = (float)NetworkTrainer.Evaluate(network, validationInputs, validationTargets).Loss;
                    return true;
                }
            });

            Assert.True(result.StoppedEarly);
            Assert.Equal(result.BestEpoch + 6, result.History.Count);
            Assert.All(result.History, x => Assert.Equal(bestByEpoch[x.Epoch], (float)x.ValidationLoss));
            Assert.All(result.History.Skip(result.BestEpoch), x => Assert.False(x.Improved));
            Assert.Equal(bestByEpoch[result.BestEpoch], (float)result.BestLoss);

            // the copy holds the weights of the best epoch, not of the last one
            Assert.Equal(bestByEpoch[result.BestEpoch], (float)NetworkTrainer.Evaluate(result.BestNetwork, validationInputs, validationTargets).Loss, 6);
            Assert.NotEqual(bestByEpoch[result.BestEpoch], (float)NetworkTrainer.Evaluate(network, validationInputs, validationTargets).Loss);
        }

        [Fact]
        public void Fit_ValidatesOnTheLastSamplesOfASplitWithoutDropout()
        {
            (Quad[][] inputs, Quad[][] targets) = Regression(20, 3);
            IMatrixNetwork network = Matrix(dropout: 0.5f);

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
            {
                Epochs = 3, ValidationSplit = 0.25f, KeepBestNetwork = false,
                EpochCompleted = epoch =>
                {
                    // validation is outside training mode, so measuring again gives the same loss
                    Quad again = NetworkTrainer.Evaluate(network, inputs[15..], targets[15..]).Loss;
                    Assert.Equal(BitConverter.SingleToInt32Bits(again), BitConverter.SingleToInt32Bits(epoch.ValidationLoss.Value));
                    Assert.True(network.Training);
                    return true;
                }
            });

            Assert.Equal(3, result.History.Count);
            Assert.Null(result.BestNetwork);
            Assert.True(network.Training);

            network.Training = false;
            NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions { Epochs = 1 });
            Assert.False(network.Training);
        }

        [Fact]
        public void Fit_StopsWhenTheLossIsNotANumberOrTheCallbackSaysSo()
        {
            Quad[][] targets = XorTargets.Select(x => new Quad[] { float.NaN }).ToArray();
            TrainingResult<IMatrixNetwork> diverged = NetworkTrainer.Fit(Matrix(), XorInputs, targets, new TrainingOptions { Epochs = 10 });
            Assert.True(diverged.Diverged);
            Assert.Single(diverged.History);
            Assert.Equal(0, diverged.BestEpoch);
            Assert.Null(diverged.BestNetwork);

            TrainingResult<IMatrixNetwork> cancelled = NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, new TrainingOptions { Epochs = 10, EpochCompleted = x => x.Epoch < 4 });
            Assert.True(cancelled.Cancelled);
            Assert.Equal(4, cancelled.History.Count);
        }

        [Fact]
        public void Fit_CountsOnlyImprovementsLargerThanMinDelta()
        {
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(Matrix(), XorInputs, XorTargets, new TrainingOptions { Epochs = 50, Patience = 2, MinDelta = 10 });

            Assert.True(result.StoppedEarly);
            Assert.Equal(1, result.BestEpoch);
            Assert.Equal(4, result.History.Count);
        }

        [Fact]
        public void Fit_RejectsInvalidOptions()
        {
            IMatrixNetwork network = Matrix();
            void Fit(TrainingOptions options) => NetworkTrainer.Fit(network, XorInputs, XorTargets, options);

            Assert.Throws<ArgumentOutOfRangeException>(() => Fit(new TrainingOptions { Epochs = 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Fit(new TrainingOptions { BatchSize = 0 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Fit(new TrainingOptions { ValidationSplit = 1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Fit(new TrainingOptions { Patience = -1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Fit(new TrainingOptions { MinDelta = float.NaN }));
            Assert.Throws<ArgumentException>(() => Fit(new TrainingOptions { ValidationSplit = 0.1f }));
            Assert.Throws<ArgumentException>(() => Fit(new TrainingOptions { ValidationInputs = XorInputs }));
            Assert.Throws<ArgumentException>(() => Fit(new TrainingOptions { ValidationInputs = XorInputs, ValidationTargets = XorTargets, ValidationSplit = 0.5f }));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Fit(network, XorInputs, XorTargets.Take(3).ToArray()));

            INetwork neurons = NetworkFactory.BuildFFN(Settings(2, 1, 1, OptimizerTypes.Normal), Hidden(4, OptimizerTypes.Normal));
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Fit(neurons, XorInputs, XorTargets, new TrainingOptions { BatchSize = 2 }));
        }

        [Fact]
        public void Fit_TrainsNeuronAndConvolutionalNetworks()
        {
            INetwork neurons = NetworkFactory.BuildFFN(Settings(2, 1, 2, OptimizerTypes.Adam), Hidden(6, OptimizerTypes.Adam));
            TrainingResult<INetwork> fromNeurons = NetworkTrainer.Fit(neurons, XorInputs, XorTargets, new TrainingOptions { Epochs = 20, Seed = 1 });
            Assert.Equal(20, fromNeurons.History.Count);
            Assert.IsAssignableFrom<INetwork>(fromNeurons.BestNetwork);

            IConvolutionalNetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 1, InputWidth = 2, OutputDimension = 2, OutputApplySoftMax = true, Seed = 3, OptimizerType = OptimizerTypes.Adam,
                Layers = { new DenseLayerSettings { NeuronsCount = 8, ActivationType = ActivationTypes.HyperbolicTangens }, new DropoutLayerSettings(0.1f) }
            });
            foreach (LearningRateOptimizer optimizer in convolutional.Optimizers) optimizer.LearningRate = 0.05f;
            Quad[][] oneHot = XorTargets.Select(x => (float)x[0] == 1 ? new Quad[] { 0, 1 } : new Quad[] { 1, 0 }).ToArray();
            TrainingResult<IConvolutionalNetwork> fromConvolutional = NetworkTrainer.Fit(convolutional, XorInputs, oneHot,
                new TrainingOptions { Epochs = 200, BatchSize = 4, Seed = 1, Accuracy = true, ValidationInputs = XorInputs, ValidationTargets = oneHot });
            Assert.Equal(1, (float)fromConvolutional.History[^1].ValidationAccuracy);
            Assert.True(fromConvolutional.BestNetwork.Training);
        }

        public static TheoryData<string> LossNetworks() => new TheoryData<string> { "neurons", "matrix", "convolutional", "softmax", "graph", "nested", "experts" };

        private static (INetwork Network, int Inputs, int Outputs) Build(string kind)
        {
            switch (kind)
            {
                case "neurons":
                    return (NetworkFactory.BuildFFN(Settings(3, 2, 1, OptimizerTypes.Adam), Hidden(4, OptimizerTypes.Adam)), 3, 2);
                case "matrix":
                    return (Matrix(inputs: 3, outputs: 2), 3, 2);
                case "convolutional":
                case "softmax":
                    return (NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
                    {
                        InputChannels = 1, InputHeight = 1, InputWidth = 3, OutputDimension = 2, OutputApplySoftMax = kind == "softmax", Seed = 2,
                        Layers = { new DenseLayerSettings { NeuronsCount = 4 } }
                    }), 3, 2);
                case "graph":
                    return (NetworkFactory.BuildGraph(new GraphNetworkSettings
                    {
                        Nodes = { new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.INPUT), new GraphNode(2, NodeType.INPUT), new GraphNode(5, NodeType.OUTPUT), new GraphNode(6, NodeType.OUTPUT) },
                        Connections = { new GraphConnection(1, 0, 5, 0.5f), new GraphConnection(2, 1, 5, -0.4f), new GraphConnection(3, 2, 6, 0.9f) },
                        OutputActivationType = ActivationTypes.Sigmoid
                    }), 3, 2);
                case "nested":
                    return (NetworkFactory.BuildNested(new NestedNetworkSettings
                    {
                        InputSize = 3,
                        Nodes = { new NestedNode(1, Matrix(inputs: 3, outputs: 2), NestedNetworkSettings.InputNode) },
                        Outputs = { 1 }
                    }), 3, 2);
                default:
                    var experts = new MixtureOfExpertsSettings { Gate = Matrix(seed: 1, inputs: 3, outputs: 2), ExpertsPerInput = 1 };
                    experts.Experts.Add(Matrix(seed: 2, inputs: 3, outputs: 2));
                    experts.Experts.Add(Matrix(seed: 4, inputs: 3, outputs: 2));
                    return (NetworkFactory.BuildMixtureOfExperts(experts), 3, 2);
            }
        }

        [Theory]
        [MemberData(nameof(LossNetworks))]
        public void Loss_IsTheLossOfBackpropagateWithoutTraining(string kind)
        {
            (INetwork network, int inputs, int outputs) = Build(kind);
            foreach (LearningRateOptimizer optimizer in ((IVectorNetwork)network).Optimizers) optimizer.LearningRate = 0.1f;
            Quad[] input = Enumerable.Range(0, inputs).Select(i => (Quad)(0.3f * (i + 1))).ToArray();
            Quad[] target = Enumerable.Range(0, outputs).Select(i => (Quad)(i == 0 ? 1 : 0)).ToArray();

            Quad[] before = (Quad[])network.Propagate(input).Clone();
            Quad loss = network.Loss(target);
            Assert.Equal(before.Select(x => (float)x), network.Propagate(input).Select(x => (float)x));
            Assert.Equal(loss, network.Loss(target));

            if (kind == "softmax") Assert.Equal(-Math.Log((float)before[0]), (float)loss, 5);
            if (kind == "convolutional") Assert.Equal(before.Zip(target, (v, t) => 0.5 * ((float)v - (float)t) * ((float)v - (float)t)).Sum(), (float)loss, 5);

            Assert.Equal(BitConverter.SingleToInt32Bits(loss), BitConverter.SingleToInt32Bits(network.Backpropagate(target)));
            Assert.NotEqual(before.Select(x => (float)x), network.Propagate(input).Select(x => (float)x));
        }
    }
}
