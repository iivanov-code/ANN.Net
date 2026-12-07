using System;
using System.Collections.Generic;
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
    /// Propagation with only some inputs (<see cref="IPartialInputNetwork"/>): a missing input stays silent, or takes a default
    /// </summary>
    public class PartialInputTests
    {
        private const int Inputs = 4;

        /// <summary>
        /// Sigmoid inputs with normalization: an input value of 0 would still send a signal, unlike a silent input
        /// </summary>
        private static NetworkSettings Settings(bool normalize = true, ActivationTypes inputActivation = ActivationTypes.Sigmoid,
                                                OptimizerTypes optimizer = OptimizerTypes.Adam) => new NetworkSettings
        {
            Seed = 4,
            LossType = LossFunctionTypes.Squared,
            IdentityGenerator = new IncrementalGenerator(),
            ShouldNormalize = normalize,
            MinMaxValues = normalize ? Enumerable.Range(0, Inputs).Select(i => Tuple.Create<Quad, Quad>(-2 - i, 3 + i)).ToList() : null,
            InputSettings = new InputLayerSettings { NeuronsCount = Inputs, HasBiasNeuron = true, ActivationType = inputActivation },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier }
        };

        private static RecurrentLayerSettings Hidden(OptimizerTypes optimizer = OptimizerTypes.Adam) => new RecurrentLayerSettings
        {
            NeuronsCount = 5, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
        };

        private static IMatrixNetwork Matrix(bool normalize = true, ActivationTypes inputActivation = ActivationTypes.Sigmoid, OptimizerTypes optimizer = OptimizerTypes.Adam) =>
            NetworkFactory.BuildMatrixFFN(Settings(normalize, inputActivation, optimizer), Hidden(optimizer));

        private static INetwork Neurons(bool normalize = true, ActivationTypes inputActivation = ActivationTypes.Sigmoid) =>
            NetworkFactory.BuildFFN(Settings(normalize, inputActivation), Hidden());

        private static float[] Floats(Quad[] values) => values.Select(x => (float)x).ToArray();

        private static void Close(Quad[] expected, Quad[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal((float)expected[i], (float)actual[i], 6);
        }

        [Fact]
        public void SilentInput_IsLikeAnInputWithoutConnections()
        {
            Quad?[] partial = { 0.7f, null, -1.5f, null };

            IMatrixNetwork network = Matrix();
            Quad[] actual = network.PropagatePartial(partial);

            // the same network with every weight from inputs 1 and 3 removed sees nothing of whatever they get
            var reference = (Matrix.MatrixNetwork)Matrix();
            int width = reference.Layers[0].Outputs;
            foreach (int input in new[] { 1, 3 }) Array.Clear(reference.Layers[0].Weights, input * width, width);
            Close(reference.Propagate(0.7f, 123, -1.5f, -45), actual);

            // a silent input is not an input of 0: sigmoid and normalization turn 0 into a signal
            Assert.NotEqual(Floats(network.Propagate(0.7f, 0, -1.5f, 0)), Floats(actual));
        }

        [Fact]
        public void NeuronNetwork_PropagatesPartialInputs_LikeTheMatrixNetwork()
        {
            INetwork neurons = Neurons();
            IMatrixNetwork matrix = Matrix();
            Quad?[] partial = { null, 0.4f, null, 2.5f };

            Close(matrix.PropagatePartial(partial), neurons.PropagatePartial(partial));
        }

        [Fact]
        public void WithIdentityInputsAndNoNormalization_SilentEqualsZero()
        {
            INetwork network = Neurons(normalize: false, inputActivation: ActivationTypes.Identity);
            Assert.Equal(Floats(network.Propagate(0.3f, 0, 0, -0.8f)), Floats(network.PropagatePartial(new Quad?[] { 0.3f, null, null, -0.8f })));
        }

        [Fact]
        public void IndexedValues_AreTheSameAsANullableArray()
        {
            IMatrixNetwork network = Matrix();
            Quad[] byArray = network.PropagatePartial(new Quad?[] { null, 1.1f, null, -0.2f });
            Quad[] byIndex = network.PropagatePartial(new Dictionary<int, Quad> { [3] = -0.2f, [1] = 1.1f });
            Assert.Equal(Floats(byArray), Floats(byIndex));
        }

        [Fact]
        public void Defaults_StandInForTheMissingInputs()
        {
            Quad[] defaults = { 0.5f, -1, 2, 0.25f };
            foreach (INetwork network in new INetwork[] { Neurons(), Matrix() })
            {
                Quad[] partial = network.PropagatePartial(new Quad?[] { null, 3, null, -1 }, defaults);
                Assert.Equal(Floats(network.Propagate(0.5f, 3, 2, -1)), Floats(partial));
            }
        }

        /// <summary>
        /// A neuron fires once it has heard from all its inputs; silent inputs still fire (with 0), so nothing is left half
        /// collected for the next propagation
        /// </summary>
        [Fact]
        public void PartialAndFullPropagations_DoNotDisturbEachOther()
        {
            INetwork network = Neurons(), untouched = Neurons();
            Quad[] full = { 0.9f, -0.3f, 1.7f, 0.2f };

            network.PropagatePartial(new Quad?[] { 0.1f, null, null, null });
            Assert.Equal(Floats(untouched.Propagate(full)), Floats(network.Propagate(full)));
            network.PropagatePartial(new Dictionary<int, Quad> { [2] = 5 });
            network.PropagatePartial(new Quad?[Inputs]);
            Assert.Equal(Floats(untouched.Propagate(full)), Floats(network.Propagate(full)));
        }

        [Fact]
        public void Training_AfterAPartialPropagation_LeavesTheSilentInputsWeights()
        {
            var network = (Matrix.MatrixNetwork)Matrix(optimizer: OptimizerTypes.Normal);
            foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.1f;
            int width = network.Layers[0].Outputs;
            Quad[] before = (Quad[])network.Layers[0].Weights.Clone();

            network.PropagatePartial(new Quad?[] { 0.5f, null, 1, -1 });
            network.Backpropagate(1, 0);

            Quad[] after = network.Layers[0].Weights;
            Assert.Equal(Floats(before.Skip(width).Take(width).ToArray()), Floats(after.Skip(width).Take(width).ToArray()));
            Assert.NotEqual(Floats(before.Take(width).ToArray()), Floats(after.Take(width).ToArray()));
        }

        [Fact]
        public void InputGradients_AreZeroForSilentInputs_AndMatchFiniteDifferencesForTheOthers()
        {
            foreach (INetwork built in new INetwork[] { Neurons(), Matrix(optimizer: OptimizerTypes.Normal) })
            {
                var network = (IVectorNetwork)built;
                foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0;
                Quad?[] partial = { 0.6f, null, -0.4f, 1.2f };
                Quad[] c = { 0.7f, -1.3f };
                double Loss(Quad?[] x) => built.PropagatePartial(x).Zip(c, (y, w) => (double)y * w).Sum();

                built.PropagatePartial(partial);
                Quad[] analytic = network.BackpropagateGradient(c);
                Assert.Equal(0f, (float)analytic[1]);
                foreach (int i in new[] { 0, 2, 3 })
                {
                    const float step = 1e-2f;
                    Quad?[] plus = (Quad?[])partial.Clone(), minus = (Quad?[])partial.Clone();
                    plus[i] += step;
                    minus[i] -= step;
                    Assert.Equal((Loss(plus) - Loss(minus)) / (2 * step), analytic[i], 3);
                }
            }
        }

        [Fact]
        public void GraphNetwork_SupportsPartialInputs()
        {
            // output = 2 x0 + 3 x1 + 0.5; a silent x1 sends nothing
            IGraphNetwork graph = NetworkFactory.BuildGraph(new GraphNetworkSettings
            {
                Nodes = { new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.INPUT), new GraphNode(2, NodeType.BIAS), new GraphNode(3, NodeType.OUTPUT) },
                Connections = { new GraphConnection(0, 0, 3, 2), new GraphConnection(1, 1, 3, 3), new GraphConnection(2, 2, 3, 0.5f) },
                InputActivationType = ActivationTypes.Sigmoid,
                OutputActivationType = ActivationTypes.Identity
            });

            float sigmoid = 1 / (1 + MathF.Exp(-0.4f));
            Assert.Equal((2 * sigmoid) + 0.5f, (float)graph.PropagatePartial(new Quad?[] { 0.4f, null })[0], 5);
            Assert.Equal((2 * sigmoid) + 0.5f, (float)graph.PropagatePartial(new Dictionary<int, Quad> { [0] = 0.4f })[0], 5);
        }

        [Fact]
        public void InvalidInputs_AreRejected()
        {
            INetwork network = Neurons();
            Assert.Throws<ArgumentException>(() => network.PropagatePartial(new Quad?[3]));
            Assert.Throws<ArgumentException>(() => network.PropagatePartial(new Quad?[Inputs], new Quad[2]));
            Assert.Throws<ArgumentOutOfRangeException>(() => network.PropagatePartial(new Dictionary<int, Quad> { [4] = 1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => Matrix().PropagatePartial(new Dictionary<int, Quad> { [-1] = 1 }));
            Assert.Throws<ArgumentNullException>(() => network.PropagatePartial((Quad?[])null));

            INetwork convolutional = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings { InputHeight = 2, InputWidth = 2, OutputDimension = 1 });
            Assert.Throws<NotSupportedException>(() => convolutional.PropagatePartial(new Quad?[4]));
        }
    }
}
