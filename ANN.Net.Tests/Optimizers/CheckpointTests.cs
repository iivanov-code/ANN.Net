using System;
using System.IO;
using System.Linq;
using System.Text;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.IdentityGenerators;
using ANN.Net.Optimizers;
using ANN.Net.Utils;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Saving what the optimizers remember (<see cref="SaveOptions.OptimizerState"/>), so training goes on after loading
    /// exactly as if it had not stopped
    /// </summary>
    public class CheckpointTests
    {
        public static TheoryData<OptimizerTypes> StatefulOptimizers()
        {
            var data = new TheoryData<OptimizerTypes>();
            foreach (OptimizerTypes type in Enum.GetValues<OptimizerTypes>().Where(x => x != OptimizerTypes.Normal)) data.Add(type);
            return data;
        }

        private static NetworkSettings Settings(OptimizerTypes optimizer) => new NetworkSettings
        {
            Seed = 5,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = LossFunctionTypes.Squared,
            InputSettings = new InputLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.Identity, HasBiasNeuron = true, OptimizerType = optimizer },
            OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Sigmoid, OptimizerType = optimizer }
        };

        private static RecurrentLayerSettings Hidden(OptimizerTypes optimizer) => new RecurrentLayerSettings
        {
            NeuronsCount = 4,
            LayersCount = 1,
            CellType = NeuronType.Normal,
            PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens,
            HasBiasNeuron = true,
            OptimizerType = optimizer
        };

        private static ConvolutionalNetworkSettings Convolutional(OptimizerTypes optimizer) => new ConvolutionalNetworkSettings
        {
            Seed = 3,
            InputChannels = 1,
            InputHeight = 5,
            InputWidth = 5,
            OptimizerType = optimizer,
            Layers =
            {
                new ConvolutionLayerSettings { Filters = 2, KernelSize = 3, ActivationType = ActivationTypes.HyperbolicTangens },
                new DenseLayerSettings { NeuronsCount = 3, ActivationType = ActivationTypes.HyperbolicTangens }
            },
            OutputDimension = 2,
            OutputActivationType = ActivationTypes.Sigmoid
        };

        private static void SetLearningRate(INetwork network, float rate)
        {
            foreach (LearningRateOptimizer optimizer in ((IVectorNetwork)network).Optimizers) optimizer.LearningRate = rate;
        }

        private static Quad[] Input(int step, int width) => Enumerable.Range(0, width).Select(i => (Quad)MathF.Sin((step * 7) + (i * 3))).ToArray();

        private static int Width(INetwork network) => ((IVectorNetwork)network).InputSize;

        private static void Train(INetwork network, int from, int steps)
        {
            int width = Width(network);
            for (int step = from; step < from + steps; step++)
            {
                network.Propagate(Input(step, width));
                network.Backpropagate(0.2f + (0.1f * (step % 3)), 0.7f);
            }
        }

        private static int[] Bits(INetwork network)
        {
            int width = Width(network);
            return Enumerable.Range(0, 4).SelectMany(i => network.Propagate(Input(100 + i, width))).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();
        }

        private static byte[] Save(INetwork network, bool state)
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream, new SaveOptions { OptimizerState = state });
            return stream.ToArray();
        }

        private static INetwork Load(byte[] file)
        {
            using var stream = new MemoryStream(file);
            return NetworkSerializer.Load(stream);
        }

        /// <summary>
        /// Trains <paramref name="network"/>, saves it, and checks the loaded copy trains on exactly as the original does;
        /// a copy saved without the state trains differently
        /// </summary>
        private static void AssertResumes(INetwork network)
        {
            SetLearningRate(network, 0.05f);
            Train(network, 0, 12);
            INetwork resumed = Load(Save(network, true));
            INetwork fresh = Load(Save(network, false));
            Assert.Equal(Bits(network), Bits(resumed));

            Train(network, 12, 12);
            Train(resumed, 12, 12);
            Train(fresh, 12, 12);

            Assert.Equal(Bits(network), Bits(resumed));
            Assert.NotEqual(Bits(network), Bits(fresh));
        }

        [Theory]
        [MemberData(nameof(StatefulOptimizers))]
        public void NeuronNetwork_ResumesExactly(OptimizerTypes optimizer) =>
            AssertResumes(NetworkFactory.BuildFFN(Settings(optimizer), Hidden(optimizer)));

        [Theory]
        [MemberData(nameof(StatefulOptimizers))]
        public void MatrixNetwork_ResumesExactly(OptimizerTypes optimizer) =>
            AssertResumes(NetworkFactory.BuildMatrixFFN(Settings(optimizer), Hidden(optimizer)));

        [Theory]
        [MemberData(nameof(StatefulOptimizers))]
        public void ConvolutionalNetwork_ResumesExactly(OptimizerTypes optimizer) =>
            AssertResumes(NetworkFactory.BuildConvolutional(Convolutional(optimizer)));

        private static INetwork WithLookahead(INetwork network)
        {
            // 12 training steps before the save end 2 steps into the third cycle of 5
            foreach (LearningRateOptimizer optimizer in ((IVectorNetwork)network).Optimizers) optimizer.LookaheadSteps = 5;
            return network;
        }

        [Theory]
        [InlineData(OptimizerTypes.Adam)]
        [InlineData(OptimizerTypes.Momentum)]
        [InlineData(OptimizerTypes.Lion)]
        [InlineData(OptimizerTypes.Lamb)]
        public void WithLookahead_EveryKindOfNetworkResumesExactly(OptimizerTypes optimizer)
        {
            AssertResumes(WithLookahead(NetworkFactory.BuildFFN(Settings(optimizer), Hidden(optimizer))));
            AssertResumes(WithLookahead(NetworkFactory.BuildMatrixFFN(Settings(optimizer), Hidden(optimizer))));
            AssertResumes(WithLookahead(NetworkFactory.BuildConvolutional(Convolutional(optimizer))));
        }

        [Fact]
        public void WithLookahead_ToMatrixKeepsTheSlowWeights()
        {
            INetwork network = WithLookahead(NetworkFactory.BuildFFN(Settings(OptimizerTypes.Adadelta), Hidden(OptimizerTypes.Adadelta)));
            SetLearningRate(network, 0.5f);
            Train(network, 0, 7);

            IMatrixNetwork matrix = NetworkFactory.ToMatrix(network);
            Assert.All(matrix.Optimizers, x => Assert.Equal(5, x.LookaheadSteps));
            Train(network, 7, 10);
            Train(matrix, 7, 10);
            Assert.Equal(Bits(network), Bits(matrix));
        }

        [Fact]
        public void WithLookahead_PlainGradientDescentKeepsAnOptimizerPerSynapse()
        {
            // a layered network shares one plain optimizer per layer, which takes no Lookahead; a matrix network has
            // its own arrays, and saved as a layered network it loads with one optimizer per synapse
            INetwork shared = NetworkFactory.BuildFFN(Settings(OptimizerTypes.Normal), Hidden(OptimizerTypes.Normal));
            Assert.Throws<NotSupportedException>(() => ((IVectorNetwork)shared).Optimizers.First().LookaheadSteps = 5);

            INetwork matrix = WithLookahead(NetworkFactory.BuildMatrixFFN(Settings(OptimizerTypes.Normal), Hidden(OptimizerTypes.Normal)));
            AssertResumes(matrix);
        }

        [Fact]
        public void SharedWeights_ResumeExactly()
        {
            AssertResumes(Networks.LocalConnectionTests.Build(5, LayerConnectionType.Convolutional, 2, 1, 0, filters: 2, inputBias: true,
                                                              hiddenActivation: ActivationTypes.HyperbolicTangens, optimizer: OptimizerTypes.Adam, outputs: 2));
        }

        [Fact]
        public void WithoutTheOption_TheFileHoldsNoState()
        {
            INetwork network = NetworkFactory.BuildFFN(Settings(OptimizerTypes.Adam), Hidden(OptimizerTypes.Adam));
            SetLearningRate(network, 0.05f);
            Train(network, 0, 3);

            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            Assert.DoesNotContain("\"state\"", Encoding.UTF8.GetString(stream.ToArray()), StringComparison.Ordinal);
            Assert.Contains("\"state\"", Encoding.UTF8.GetString(Save(network, true)), StringComparison.Ordinal);

            // plain gradient descent keeps nothing to save
            INetwork plain = NetworkFactory.BuildFFN(Settings(OptimizerTypes.Normal), Hidden(OptimizerTypes.Normal));
            Assert.DoesNotContain("\"state\"", Encoding.UTF8.GetString(Save(plain, true)), StringComparison.Ordinal);
        }

        [Fact]
        public void ToMatrix_KeepsTheState()
        {
            INetwork network = NetworkFactory.BuildFFN(Settings(OptimizerTypes.AmsGrad), Hidden(OptimizerTypes.AmsGrad));
            SetLearningRate(network, 0.05f);
            Train(network, 0, 10);

            IMatrixNetwork matrix = NetworkFactory.ToMatrix(network);
            Train(network, 10, 10);
            Train(matrix, 10, 10);
            Assert.Equal(Bits(network), Bits(matrix));
        }

        [Theory]
        [MemberData(nameof(OptimizerTests.AllOptimizers), MemberType = typeof(OptimizerTests))]
        public void EveryOptimizer_ContinuesFromItsState(OptimizerTypes type)
        {
            var optimizer = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            var array = new ArrayOptimizer(type, 2) { LearningRate = 0.1f };
            optimizer.LearningRate = 0.1f;
            Quad weight = 0.5f;
            Quad[] values = { 0.5f, -0.5f };
            foreach (float gradient in new[] { 0.3f, -1, 2 })
            {
                weight = ((IOptimizer)optimizer).Calculate(gradient, weight);
                array.Step(values, new Quad[] { gradient, -gradient }, 0);
                array.Advance();
            }

            var stateful = (IStatefulOptimizer)optimizer;
            if (type == OptimizerTypes.Normal)
            {
                // plain gradient descent remembers nothing without Lookahead
                Assert.Null(stateful.SaveState());
                Assert.Null(array.SaveState());
                return;
            }

            var copy = (LearningRateOptimizer)NetworkUtils.GetOptimizer(type);
            copy.LearningRate = 0.1f;
            ((IStatefulOptimizer)copy).RestoreState(stateful.SaveState());
            var arrayCopy = new ArrayOptimizer(type, 2) { LearningRate = 0.1f };
            arrayCopy.RestoreState(array.SaveState());
            var single = new ArrayOptimizer(type, 1) { LearningRate = 0.1f };
            single.RestoreAt(0, stateful.SaveState());

            Quad[] copied = (Quad[])values.Clone();
            Quad[] one = { weight };
            Quad other = weight;
            foreach (float gradient in new[] { 0.7f, -0.2f })
            {
                weight = ((IOptimizer)optimizer).Calculate(gradient, weight);
                other = ((IOptimizer)copy).Calculate(gradient, other);
                Assert.Equal(BitConverter.SingleToInt32Bits(weight), BitConverter.SingleToInt32Bits(other));

                array.Step(values, new Quad[] { gradient, -gradient }, 0);
                array.Advance();
                arrayCopy.Step(copied, new Quad[] { gradient, -gradient }, 0);
                arrayCopy.Advance();
                Assert.Equal(values.Select(x => BitConverter.SingleToInt32Bits(x)), copied.Select(x => BitConverter.SingleToInt32Bits(x)));

                single.Step(one, new Quad[] { gradient }, 0);
                single.Advance();
                Assert.Equal(BitConverter.SingleToInt32Bits(weight), BitConverter.SingleToInt32Bits(one[0]));
            }
        }

        [Fact]
        public void InvalidState_IsRejected()
        {
            var adam = (IStatefulOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.Adam);
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(null));
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(new OptimizerState { Step = 2, Values = new float[] { 1 } }));
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(new OptimizerState { Values = new float[] { 1, 2 } }));
            Assert.Throws<InvalidDataException>(() => adam.RestoreState(new OptimizerState { Step = 0, Values = new float[] { 1, 2 } }));
            var rmsprop = (IStatefulOptimizer)NetworkUtils.GetOptimizer(OptimizerTypes.RMSprop);
            Assert.Throws<InvalidDataException>(() => rmsprop.RestoreState(new OptimizerState { Step = 2, Values = new float[] { 1 } }));
            Assert.Throws<InvalidDataException>(() => new ArrayOptimizer(OptimizerTypes.Adam, 3).RestoreState(new OptimizerState { Step = 2, Values = new float[4] }));

            // a file that gives state to plain gradient descent
            INetwork network = NetworkFactory.BuildFFN(Settings(OptimizerTypes.Normal), Hidden(OptimizerTypes.Normal));
            string json = Encoding.UTF8.GetString(Save(network, false)).Replace("\"weight\":", "\"state\": { \"values\": [1] }, \"weight\":", StringComparison.Ordinal);
            Assert.Throws<InvalidDataException>(() => Load(Encoding.UTF8.GetBytes(json)));
        }
    }
}
