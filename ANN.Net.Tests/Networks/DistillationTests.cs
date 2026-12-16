using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.IdentityGenerators;
using ANN.Net.Onnx;
using Xunit;
using RecurrentNetworkClass = global::ANN.Net.Recurrent.RecurrentNetwork;
using TransformerNetworkClass = global::ANN.Net.Transformers.TransformerNetwork;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Knowledge distillation with <see cref="NetworkTrainer.Distill{TStudent}(TStudent, Func{Quad[], Quad[]}, IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]}, DistillationOptions)"/>
    /// and <c>DistillSequences</c>: the gradient that reaches every kind of student, the equivalence with ordinary
    /// training without the teacher, what the student learns, and what is refused
    /// </summary>
    public class DistillationTests
    {
        // ---------------------------------------------------------------- the task: three classes of points in a square

        /// <summary>
        /// A smooth teacher: its probabilities say how near a point is to the other classes
        /// </summary>
        private static Quad[] TeacherLogits(Quad[] x)
        {
            double a = x[0], b = x[1];
            return new[] { (Quad)((3 * a) + (1.5 * Math.Sin(3 * b))), (Quad)((3 * b) - (2 * a * a)), (Quad)0 };
        }

        private static Quad[] TeacherProbabilities(Quad[] x) => SoftMax(TeacherLogits(x));

        private static Quad[] SoftMax(Quad[] logits)
        {
            double max = logits.Max(x => (float)x);
            double[] e = logits.Select(x => Math.Exp((float)x - max)).ToArray();
            return e.Select(x => (Quad)(x / e.Sum())).ToArray();
        }

        private static int ArgMax(Quad[] values) => Array.IndexOf(values, values.MaxBy(x => (float)x));

        private static Quad[] OneHot(int index, int count)
        {
            var values = new Quad[count];
            values[index] = 1;
            return values;
        }

        private static Quad[][] Points(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => new[] { (Quad)((random.NextDouble() * 2) - 1), (Quad)((random.NextDouble() * 2) - 1) }).ToArray();
        }

        /// <summary>
        /// How often the student picks the teacher's class, and the mean KL(teacher ‖ student) of the distributions
        /// </summary>
        private static (double Agreement, double Divergence) Compare(Func<Quad[], Quad[]> student, Func<Quad[], Quad[]> teacher, IReadOnlyList<Quad[]> inputs)
        {
            int agreed = 0;
            double divergence = 0;
            foreach (Quad[] x in inputs)
            {
                Quad[] p = teacher(x), q = student(x);
                if (ArgMax(p) == ArgMax(q)) agreed++;
                for (int i = 0; i < p.Length; i++)
                {
                    if ((float)p[i] > 0) divergence += (float)p[i] * Math.Log((float)p[i] / Math.Max((float)q[i], 1e-12));
                }
            }

            return ((double)agreed / inputs.Count, divergence / inputs.Count);
        }

        // ---------------------------------------------------------------- networks

        private static NetworkSettings Settings(int inputs, int outputs, int seed, bool softMax = true, SoftMaxType type = SoftMaxType.Exponential,
                                                OptimizerTypes optimizer = OptimizerTypes.Adam, bool normalize = false) => new NetworkSettings
        {
            Seed = seed,
            IdentityGenerator = new IncrementalGenerator(),
            LossType = softMax ? LossFunctionTypes.CrossEntropy : LossFunctionTypes.Squared,
            OutputApplySoftMax = softMax,
            SoftMaxType = type,
            ShouldNormalize = normalize,
            MinMaxValues = normalize ? Enumerable.Range(0, Math.Max(inputs, outputs)).Select(_ => Tuple.Create((Quad)(-1), (Quad)1)).ToList() : null,
            InputSettings = new InputLayerSettings { NeuronsCount = (ushort)inputs, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
            OutputSettings = new OutputLayerSettings { NeuronsCount = (ushort)outputs, ActivationType = ActivationTypes.Identity, OptimizerType = optimizer }
        };

        private static RecurrentLayerSettings Hidden(int neurons, OptimizerTypes optimizer = OptimizerTypes.Adam, float dropout = 0) => new RecurrentLayerSettings
        {
            NeuronsCount = (ushort)neurons, LayersCount = 1, CellType = NeuronType.Normal, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
            ActivationType = ActivationTypes.HyperbolicTangens, HasBiasNeuron = true, OptimizerType = optimizer, Dropout = dropout
        };

        private static TNetwork WithRate<TNetwork>(TNetwork network, IEnumerable<LearningRateOptimizer> optimizers, float rate)
        {
            foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = rate;
            return network;
        }

        private static IMatrixNetwork Matrix(int hidden, int seed, float rate, int inputs = 2, int outputs = 3, bool softMax = true, SoftMaxType type = SoftMaxType.Exponential,
                                             OptimizerTypes optimizer = OptimizerTypes.Adam, float dropout = 0)
        {
            IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(Settings(inputs, outputs, seed, softMax, type, optimizer), Hidden(hidden, optimizer, dropout));
            return WithRate(network, network.Optimizers, rate);
        }

        private static IConvolutionalNetwork Convolutional(int seed, float rate, bool softMax = true, OptimizerTypes optimizer = OptimizerTypes.Adam, int outputs = 3)
        {
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 1, InputHeight = 4, InputWidth = 4, Seed = seed, OptimizerType = optimizer, OutputDimension = outputs, OutputApplySoftMax = softMax,
                Layers =
                {
                    new ConvolutionLayerSettings { Filters = 4, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new PoolingLayerSettings { Size = 2, Type = PoolingType.Average },
                    new DenseLayerSettings { NeuronsCount = 8, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            });
            return WithRate(network, network.Optimizers, rate);
        }

        private static ISequenceNetwork Transformer(int seed, float rate, OptimizerTypes optimizer = OptimizerTypes.Adam, bool softMax = true, int model = 8)
        {
            ISequenceNetwork network = NetworkFactory.BuildTransformer(new TransformerSettings
            {
                InputDimension = 4, ModelDimension = (ushort)model, HeadsCount = 2, FeedForwardDimension = 16, LayersCount = 1, OutputDimension = 3, MaxSequenceLength = 6,
                UseCausalMask = true, OutputApplySoftMax = softMax, OptimizerType = optimizer, Seed = seed
            });
            return WithRate(network, network.Optimizers, rate);
        }

        private static IRecurrentNetwork Recurrent(int seed, float rate, OptimizerTypes optimizer = OptimizerTypes.Adam, bool softMax = true)
        {
            IRecurrentNetwork network = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 4, HiddenDimension = 10, OutputDimension = 3, CellType = NeuronType.GRU, OutputApplySoftMax = softMax, OptimizerType = optimizer, Seed = seed
            });
            return WithRate(network, network.Optimizers, rate);
        }

        // ---------------------------------------------------------------- the sequence task: a class from this token and the one before

        private static readonly double[,] Current = { { 2, -1, 0 }, { -1, 2, 0.5 }, { 0, 0.5, 2 }, { 1, 1, -1.5 } };

        private static readonly double[,] Previous = { { 1.5, 0, -1 }, { 0, -1.5, 1 }, { -1, 1, 0 }, { 0.5, 0.5, 0.5 } };

        private static Quad[][][] TokenSequences(int count, int seed, int length = 5)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, length).Select(_ => OneHot(random.Next(4), 4)).ToArray()).ToArray();
        }

        private static Quad[][] SequenceTeacherLogits(Quad[][] sequence) => sequence.Select((x, t) =>
        {
            int token = ArgMax(x), previous = t == 0 ? -1 : ArgMax(sequence[t - 1]);
            return Enumerable.Range(0, 3).Select(k => (Quad)(Current[token, k] + (previous < 0 ? 0 : Previous[previous, k]))).ToArray();
        }).ToArray();

        private static Quad[][] SequenceTeacher(Quad[][] sequence) => SequenceTeacherLogits(sequence).Select(SoftMax).ToArray();

        private static (double Agreement, double Divergence) CompareSequences(Func<Quad[][], Quad[][]> student, IReadOnlyList<Quad[][]> sequences)
        {
            var positions = new List<(Quad[] Student, Quad[] Teacher)>();
            foreach (Quad[][] sequence in sequences) positions.AddRange(student(sequence).Zip(SequenceTeacher(sequence)));
            var lookup = positions.Select((x, i) => (x, i)).ToDictionary(x => x.i, x => x.x);
            Quad[][] indexes = Enumerable.Range(0, positions.Count).Select(i => new Quad[] { i }).ToArray();
            return Compare(x => lookup[(int)(float)x[0]].Student, x => lookup[(int)(float)x[0]].Teacher, indexes);
        }

        private static Quad[][] Images(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, 16).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray()).ToArray();
        }

        /// <summary>
        /// Brighter on the left, brighter on the top, or neither
        /// </summary>
        private static Quad[] ImageTeacher(Quad[] image)
        {
            double left = 0, top = 0;
            for (int r = 0; r < 4; r++)
            {
                for (int c = 0; c < 4; c++)
                {
                    left += (c < 2 ? 1 : -1) * (float)image[(r * 4) + c];
                    top += (r < 2 ? 1 : -1) * (float)image[(r * 4) + c];
                }
            }

            return SoftMax(new[] { (Quad)(0.8 * left), (Quad)(0.8 * top), (Quad)0.5 });
        }

        private static int[] Bits(Quad[] values) => values.Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        // ---------------------------------------------------------------- the gradient that reaches each kind of student

        /// <summary>
        /// The loss of the outputs a student gives for its logits, as distillation computes it
        /// </summary>
        private static double Loss(Quad[] logits, Quad[] teacher, Quad[] label, double temperature, double alpha, bool softMax, Quad[] gradient = null)
        {
            gradient ??= new Quad[logits.Length];
            return softMax
                ? DistillationLoss.Classification(logits, DistillationLoss.SoftTargets(teacher, temperature, TeacherOutputType.Probabilities), label, temperature, alpha, gradient, out _)
                : DistillationLoss.Regression(logits, DistillationLoss.Values(teacher), label, alpha, gradient);
        }

        /// <summary>
        /// With every learning rate 0, the hook backpropagates the gradient of the distillation loss with respect to the
        /// logits to the inputs; that must be the derivative of the loss with respect to every input
        /// </summary>
        private static void AssertInputGradients(INetwork network, IEnumerable<LearningRateOptimizer> optimizers, int inputs, int outputs, bool softMax, int seed)
        {
            WithRate(network, optimizers, 0);
            var student = (IDistillationStudent<Quad[], Quad[]>)network;
            var random = new Random(seed);
            Quad[] x = Enumerable.Range(0, inputs).Select(_ => (Quad)((random.NextDouble() * 2) - 1)).ToArray();
            Quad[] teacher = SoftMax(Enumerable.Range(0, outputs).Select(_ => (Quad)((random.NextDouble() * 4) - 2)).ToArray());
            Quad[] label = OneHot(random.Next(outputs), outputs);
            if (!softMax) label = label.Select(v => (Quad)((float)v - 0.3f)).ToArray();
            const double temperature = 2.5, alpha = 0.6;

            var gradient = new Quad[outputs];
            Loss(student.PropagateLogits(x), teacher, label, temperature, alpha, softMax, gradient);
            student.BackpropagateLogits(gradient);
            Quad[] analytic = (Quad[])network.InputGradients.Clone();

            for (int i = 0; i < inputs; i++)
            {
                Quad[] up = (Quad[])x.Clone(), down = (Quad[])x.Clone();
                up[i] += 1e-2f;
                down[i] -= 1e-2f;
                double numeric = (Loss(student.PropagateLogits(up), teacher, label, temperature, alpha, softMax)
                                  - Loss(student.PropagateLogits(down), teacher, label, temperature, alpha, softMax)) / ((float)up[i] - (float)down[i]);
                Assert.True(Math.Abs(numeric - (float)analytic[i]) < 2e-3 + (0.02 * Math.Abs(numeric)), $"input {i}: analytic {(float)analytic[i]}, numeric {numeric}");
            }

            Assert.Contains(analytic, v => Math.Abs((float)v) > 1e-3);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_MatrixNetworkReceivesTheGradientOfTheDistillationLoss(bool softMax)
        {
            IMatrixNetwork network = Matrix(5, 1, 0, inputs: 3, outputs: 4, softMax: softMax, optimizer: OptimizerTypes.Normal);
            AssertInputGradients(network, network.Optimizers, 3, 4, softMax, 1);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_NeuronNetworkReceivesTheGradientOfTheDistillationLoss(bool softMax)
        {
            var network = (Network)NetworkFactory.BuildFFN(Settings(3, 4, 2, softMax, optimizer: OptimizerTypes.Normal), Hidden(5, OptimizerTypes.Normal));
            AssertInputGradients(network, network.Optimizers, 3, 4, softMax, 2);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_ConvolutionalNetworkReceivesTheGradientOfTheDistillationLoss(bool softMax)
        {
            IConvolutionalNetwork network = Convolutional(3, 0, softMax, OptimizerTypes.Normal);
            AssertInputGradients(network, network.Optimizers, 16, 3, softMax, 3);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_VolumeNetworkReceivesTheGradientOfTheDistillationLoss(bool softMax)
        {
            // a 3-D convolutional student: two frames of 3 x 4, kernels that reach across frames
            IConvolutionalNetwork network = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
            {
                InputChannels = 2, InputDepth = 2, InputHeight = 3, InputWidth = 4, Seed = 8, OptimizerType = OptimizerTypes.Normal, OutputDimension = 3,
                OutputApplySoftMax = softMax,
                Layers =
                {
                    new Convolution3DLayerSettings { Filters = 3, KernelDepth = 2, KernelHeight = 2, KernelWidth = 3, PaddingWidth = 1, ActivationType = ActivationTypes.HyperbolicTangens },
                    new DenseLayerSettings { NeuronsCount = 5, ActivationType = ActivationTypes.HyperbolicTangens }
                }
            });

            AssertInputGradients(network, network.Optimizers, 48, 3, softMax, 4);
        }

        [Fact]
        public void Hook_GraphNetworkReceivesTheGradientOfTheDistillationLoss()
        {
            // 0, 1 inputs, 2 bias, 3 and 4 hidden, 5 and 6 outputs; a graph network has no exponential soft-max
            var random = new Random(4);
            var connections = new List<GraphConnection>();
            uint id = 0;
            foreach ((uint from, uint to) in new (uint, uint)[] { (0, 3), (1, 3), (2, 3), (0, 4), (1, 4), (3, 4), (3, 5), (4, 5), (2, 5), (1, 6), (4, 6), (2, 6) })
            {
                connections.Add(new GraphConnection(id++, from, to, (Quad)((random.NextDouble() * 2) - 1)));
            }

            IGraphNetwork network = NetworkFactory.BuildGraph(new GraphNetworkSettings
            {
                Nodes = new List<GraphNode>
                {
                    new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.INPUT), new GraphNode(2, NodeType.BIAS), new GraphNode(3, NodeType.HIDDEN),
                    new GraphNode(4, NodeType.HIDDEN), new GraphNode(5, NodeType.OUTPUT), new GraphNode(6, NodeType.OUTPUT)
                },
                Connections = connections, OutputActivationType = ActivationTypes.Identity, IdentityGenerator = new IncrementalGenerator()
            });
            AssertInputGradients(network, network.Optimizers, 2, 2, false, 4);
        }

        [Fact]
        public void Hook_KanNetworkReceivesTheGradientOfTheDistillationLoss()
        {
            IKanNetwork network = NetworkFactory.BuildKan(new KanSettings { LayerSizes = new[] { 3, 4, 2 }, Seed = 5 });
            AssertInputGradients(network, network.Optimizers, 3, 2, false, 5);
        }

        /// <summary>
        /// One trainable tensor of a network, read and written value by value
        /// </summary>
        private sealed record Tensor(int Length, Func<int, float> Get, Action<int, float> Set);

        /// <summary>
        /// With plain gradient descent, the step the hook takes moves every weight by −rate · ∂loss/∂weight; checked
        /// against finite differences of the loss summed over the positions of a sequence
        /// </summary>
        private static void AssertWeightSteps(ISequenceNetwork network, IReadOnlyList<Tensor> tensors, bool softMax, int seed)
        {
            const float rate = 1e-3f;
            const double temperature = 3, alpha = 0.4;
            WithRate(network, network.Optimizers, rate);
            var student = (IDistillationStudent<Quad[][], Quad[][]>)network;
            Quad[][] sequence = TokenSequences(1, seed, 4)[0];
            Quad[][] teacher = SequenceTeacher(sequence);
            Quad[][] labels = { OneHot(0, 3), null, OneHot(2, 3), OneHot(1, 3) };

            double SequenceLoss(Quad[][] logits, Quad[][] gradients = null) =>
                logits.Select((z, t) => Loss(z, teacher[t], labels[t], temperature, alpha, softMax, gradients?[t])).Sum();

            var picked = new List<(Tensor Tensor, int Index, double Numeric)>();
            foreach (Tensor tensor in new[] { tensors[0], tensors[tensors.Count / 2], tensors[^1] })
            {
                for (int index = 0; index < Math.Min(3, tensor.Length); index++)
                {
                    float original = tensor.Get(index);
                    tensor.Set(index, original + 1e-2f);
                    double up = SequenceLoss(student.PropagateLogits(sequence));
                    tensor.Set(index, original - 1e-2f);
                    double down = SequenceLoss(student.PropagateLogits(sequence));
                    tensor.Set(index, original);
                    picked.Add((tensor, index, (up - down) / 2e-2));
                }
            }

            float[] before = picked.Select(x => x.Tensor.Get(x.Index)).ToArray();
            var gradient = new Quad[sequence.Length][];
            for (int t = 0; t < gradient.Length; t++) gradient[t] = new Quad[3];
            SequenceLoss(student.PropagateLogits(sequence), gradient);
            student.BackpropagateLogits(gradient);

            for (int k = 0; k < picked.Count; k++)
            {
                double analytic = (before[k] - picked[k].Tensor.Get(picked[k].Index)) / rate;
                Assert.True(Math.Abs(analytic - picked[k].Numeric) < 3e-3 + (0.03 * Math.Abs(picked[k].Numeric)), $"weight {k}: analytic {analytic}, numeric {picked[k].Numeric}");
            }

            Assert.Contains(picked, x => Math.Abs(x.Numeric) > 1e-2);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_TransformerReceivesTheGradientOfTheDistillationLossAtEveryPosition(bool softMax)
        {
            var network = (TransformerNetworkClass)Transformer(5, 0, OptimizerTypes.Normal, softMax);
            IReadOnlyList<Tensor> tensors = network.EnumerateTensors().Links
                .Select(x => new Tensor(x.Values().Length, i => x.Values()[i], (i, v) => x.Values()[i] = v)).ToList();
            AssertWeightSteps(network, tensors, softMax, 5);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void Hook_RecurrentNetworkReceivesTheGradientOfTheDistillationLossAtEveryPosition(bool softMax)
        {
            var network = (RecurrentNetworkClass)Recurrent(6, 0, OptimizerTypes.Normal, softMax);
            IReadOnlyList<Tensor> tensors = network.Tensors.Select(x => new Tensor(x.Length, i => x.Weights[i], (i, v) => x.Weights[i] = v)).ToList();
            AssertWeightSteps(network, tensors, softMax, 6);
        }
        // ---------------------------------------------------------------- α = 0 is ordinary training

        [Theory]
        [InlineData(1, true)]
        [InlineData(4, true)]
        [InlineData(1, false)]
        [InlineData(3, false)]
        public void AlphaZero_ConvolutionalTrainsExactlyAsFit(int batch, bool softMax)
        {
            Quad[][] images = Images(24, 1);
            Quad[][] labels = softMax
                ? images.Select(x => OneHot(ArgMax(ImageTeacher(x)), 3)).ToArray()
                : images.Select(x => ImageTeacher(x).Select(v => (Quad)((float)v * 2)).ToArray()).ToArray();
            var training = new TrainingOptions { Epochs = 3, BatchSize = batch, Seed = 2, KeepBestNetwork = false };
            IConvolutionalNetwork fitted = Convolutional(7, 0.01f, softMax), distilled = Convolutional(7, 0.01f, softMax);

            TrainingResult<IConvolutionalNetwork> fit = NetworkTrainer.Fit(fitted, images, labels, training);
            TrainingResult<IConvolutionalNetwork> distillation = NetworkTrainer.Distill(distilled, ImageTeacher, images, labels,
                                                                                        new DistillationOptions { Alpha = 0, Temperature = 3, Training = training });

            foreach (Quad[] x in Images(5, 9)) Assert.Equal(Bits(fitted.Propagate(x)), Bits(distilled.Propagate(x)));
            for (int e = 0; e < 3; e++) Assert.Equal((float)fit.History[e].TrainingLoss, (float)distillation.History[e].TrainingLoss, 5);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void AlphaZero_TransformerAndRecurrentNetworkTrainExactlyAsFitSequences(int batch)
        {
            Quad[][][] sequences = TokenSequences(12, 3);
            Quad[][][] labels = sequences.Select(x => SequenceTeacher(x).Select(p => OneHot(ArgMax(p), 3)).ToArray()).ToArray();
            var training = new TrainingOptions { Epochs = 2, BatchSize = batch, Seed = 4, KeepBestNetwork = false };
            var options = new DistillationOptions { Alpha = 0, Temperature = 2, Training = training };

            ISequenceNetwork fitted = Transformer(8, 0.01f), distilled = Transformer(8, 0.01f);
            NetworkTrainer.FitSequences(fitted, sequences, labels, training);
            NetworkTrainer.DistillSequences(distilled, SequenceTeacher, sequences, labels, options);
            foreach (Quad[][] x in TokenSequences(3, 10)) Assert.Equal(fitted.Propagate(x).SelectMany(Bits), distilled.Propagate(x).SelectMany(Bits));

            IRecurrentNetwork fittedRecurrent = Recurrent(9, 0.01f), distilledRecurrent = Recurrent(9, 0.01f);
            NetworkTrainer.FitSequences(fittedRecurrent, sequences, labels, training);
            NetworkTrainer.DistillSequences(distilledRecurrent, SequenceTeacher, sequences, labels, options);
            foreach (Quad[][] x in TokenSequences(3, 10)) Assert.Equal(fittedRecurrent.Propagate(x).SelectMany(Bits), distilledRecurrent.Propagate(x).SelectMany(Bits));
        }

        [Fact]
        public void AlphaZero_MatrixNetworkTrainsAsFitWithTheCrossEntropy()
        {
            // the matrix network takes its cross entropy through the derivative with respect to its probabilities, so the
            // two agree up to rounding
            Quad[][] inputs = Points(40, 1);
            Quad[][] labels = inputs.Select(x => OneHot(ArgMax(TeacherLogits(x)), 3)).ToArray();
            var training = new TrainingOptions { Epochs = 4, Seed = 3, KeepBestNetwork = false };
            IMatrixNetwork fitted = Matrix(8, 2, 0.02f), distilled = Matrix(8, 2, 0.02f);

            TrainingResult<IMatrixNetwork> fit = NetworkTrainer.Fit(fitted, inputs, labels, training);
            TrainingResult<IMatrixNetwork> distillation = NetworkTrainer.Distill(distilled, TeacherProbabilities, inputs, labels,
                                                                                 new DistillationOptions { Alpha = 0, Training = training });

            foreach (Quad[] x in Points(10, 2))
            {
                Quad[] a = fitted.Propagate(x), b = distilled.Propagate(x);
                for (int i = 0; i < 3; i++) Assert.Equal((float)a[i], (float)b[i], 4);
            }

            for (int e = 0; e < 4; e++) Assert.Equal((float)fit.History[e].TrainingLoss, (float)distillation.History[e].TrainingLoss, 4);
            Assert.True((float)distillation.History[^1].TrainingLoss < (float)distillation.History[0].TrainingLoss);
        }

        // ---------------------------------------------------------------- the loss of an epoch, with the weights kept

        /// <summary>
        /// With every learning rate 0 the weights stay, so the loss of every epoch must be the mean of the loss of every
        /// sample against its own teacher outputs and label, whatever order the shuffled epochs visit the samples in
        /// </summary>
        [Theory]
        [InlineData(1)]
        [InlineData(3)]
        public void EpochLoss_IsTheMeanLossOfEverySampleAgainstItsOwnTeacherOutputs(int batch)
        {
            Quad[][] inputs = Points(17, 4);
            Quad[][] labels = inputs.Select((x, i) => i % 3 == 0 ? null : OneHot(ArgMax(TeacherLogits(x)) == 0 ? 1 : 0, 3)).ToArray();
            IMatrixNetwork student = Matrix(6, 5, 0, optimizer: OptimizerTypes.Normal);
            var options = new DistillationOptions
            {
                Temperature = 2.5f, Alpha = 0.6f, TeacherOutputs = TeacherOutputType.Logits,
                Training = new TrainingOptions { Epochs = 3, BatchSize = batch, Seed = 8, KeepBestNetwork = false, Accuracy = true }
            };

            double expected = 0;
            int correct = 0, counted = 0;
            for (int i = 0; i < inputs.Length; i++)
            {
                Quad[] logits = ((IDistillationStudent<Quad[], Quad[]>)student).PropagateLogits(inputs[i]);
                expected += DistillationLoss.Classification(logits, DistillationLoss.SoftTargets(TeacherLogits(inputs[i]), 2.5, TeacherOutputType.Logits), labels[i], 2.5, 0.6,
                                                            new Quad[3], out Quad[] probabilities);
                if (labels[i] == null) continue;
                counted++;
                if (ArgMax(probabilities) == ArgMax(labels[i])) correct++;
            }

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(student, TeacherLogits, inputs, labels, options);

            Assert.All(result.History, x => Assert.Equal(expected / inputs.Length, (float)x.TrainingLoss, 1e-5));
            Assert.All(result.History, x => Assert.Equal((double)correct / counted, (float)x.TrainingAccuracy, 1e-6));
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        public void EpochLoss_OfSequencesIsTheMeanOverSequencesOfTheLossSummedOverPositions(int batch)
        {
            Quad[][][] sequences = TokenSequences(7, 5);
            Quad[][][] labels = sequences.Select((x, s) => s == 2 ? null : SequenceTeacher(x).Select((p, t) => t == 1 ? null : OneHot((ArgMax(p) + 1) % 3, 3)).ToArray()).ToArray();
            ISequenceNetwork student = Transformer(11, 0, OptimizerTypes.Normal);
            var options = new DistillationOptions { Temperature = 2, Alpha = 0.3f, Training = new TrainingOptions { Epochs = 2, BatchSize = batch, Seed = 1, KeepBestNetwork = false } };

            double expected = 0;
            for (int s = 0; s < sequences.Length; s++)
            {
                Quad[][] logits = ((IDistillationStudent<Quad[][], Quad[][]>)student).PropagateLogits(sequences[s]);
                Quad[][] teacher = SequenceTeacher(sequences[s]);
                expected += logits.Select((z, t) => Loss(z, teacher[t], labels[s]?[t], 2, 0.3, true)).Sum();
            }

            TrainingResult<ISequenceNetwork> result = NetworkTrainer.DistillSequences(student, SequenceTeacher, sequences, labels, options);

            Assert.All(result.History, x => Assert.Equal(expected / sequences.Length, (float)x.TrainingLoss, 1e-4));
        }

        // ---------------------------------------------------------------- what students learn

        [Fact]
        public void Distill_WithoutLabelsTheStudentImitatesTheTeacher()
        {
            IMatrixNetwork student = Matrix(12, 3, 0.01f);
            Quad[][] heldOut = Points(400, 99);
            (double agreementBefore, double divergenceBefore) = Compare(student.Propagate, TeacherProbabilities, heldOut);

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(student, TeacherProbabilities, Points(300, 5), null,
                                                                           new DistillationOptions { Alpha = 1, Temperature = 2, Training = new TrainingOptions { Epochs = 30, Seed = 1, Accuracy = true } });

            (double agreement, double divergence) = Compare(student.Propagate, TeacherProbabilities, heldOut);
            Assert.True(agreement > 0.93 && agreement > agreementBefore, $"agreement {agreementBefore} → {agreement}");
            Assert.True(divergence < 0.05 && divergence < divergenceBefore / 5, $"KL {divergenceBefore} → {divergence}");
            Assert.All(result.History, x => Assert.Null(x.TrainingAccuracy));
            Assert.True((float)result.History[^1].TrainingLoss < (float)result.History[0].TrainingLoss / 2);
        }

        /// <summary>
        /// Few labels and many unlabelled samples: the teacher's soft outputs on the unlabelled samples teach the student
        /// what the labels alone cannot
        /// </summary>
        [Fact]
        public void Distill_SoftTargetsOnTransferDataBeatTrainingOnTheFewLabels()
        {
            Quad[][] labelled = Points(12, 21), transfer = Points(400, 22), heldOut = Points(500, 23);
            Quad[][] labels = labelled.Select(x => OneHot(ArgMax(TeacherLogits(x)), 3)).ToArray();

            IMatrixNetwork hard = Matrix(16, 7, 0.01f);
            NetworkTrainer.Fit(hard, labelled, labels, new TrainingOptions { Epochs = 300, Seed = 3 });

            IMatrixNetwork distilled = Matrix(16, 7, 0.01f);
            NetworkTrainer.Distill(distilled, TeacherProbabilities, labelled.Concat(transfer).ToArray(), labels.Concat(new Quad[transfer.Length][]).ToArray(),
                                   new DistillationOptions { Alpha = 0.9f, Temperature = 2, Training = new TrainingOptions { Epochs = 30, Seed = 3 } });

            (double hardAgreement, double hardDivergence) = Compare(hard.Propagate, TeacherProbabilities, heldOut);
            (double agreement, double divergence) = Compare(distilled.Propagate, TeacherProbabilities, heldOut);
            Assert.True(agreement > 0.93 && agreement > hardAgreement + 0.05, $"agreement: labels {hardAgreement}, distilled {agreement}");
            Assert.True(divergence < hardDivergence / 4, $"KL: labels {hardDivergence}, distilled {divergence}");
        }

        [Fact]
        public void Distill_RegressionStudentMatchesTheTeacherOutputs()
        {
            static Quad[] Teacher(Quad[] x) => new[] { (Quad)(Math.Sin(2 * (float)x[0]) * (float)x[1]), (Quad)((0.5 * (float)x[0]) - (float)x[1]) };
            IMatrixNetwork student = Matrix(12, 4, 0.01f, outputs: 2, softMax: false);
            Quad[][] heldOut = Points(200, 31);
            double Error() => heldOut.Average(x => student.Propagate(x).Zip(Teacher(x), (a, b) => Math.Pow((float)a - (float)b, 2)).Sum());
            double before = Error();

            NetworkTrainer.Distill(student, Teacher, Points(300, 30), null, new DistillationOptions { Alpha = 1, Training = new TrainingOptions { Epochs = 40, Seed = 2 } });

            double after = Error();
            Assert.True(after < 0.02 && after < before / 10, $"squared error {before} → {after}");
        }

        [Fact]
        public void Distill_ConvolutionalStudentLearnsFromTheTeacher()
        {
            IConvolutionalNetwork student = Convolutional(12, 0.01f);
            Quad[][] heldOut = Images(200, 41);
            (double agreementBefore, double divergenceBefore) = Compare(student.Propagate, ImageTeacher, heldOut);

            NetworkTrainer.Distill(student, ImageTeacher, Images(300, 40), null,
                                   new DistillationOptions { Alpha = 1, Temperature = 2, Training = new TrainingOptions { Epochs = 25, BatchSize = 4, Seed = 5 } });

            (double agreement, double divergence) = Compare(student.Propagate, ImageTeacher, heldOut);
            Assert.True(agreement > 0.9, $"agreement {agreementBefore} → {agreement}");
            Assert.True(divergence < divergenceBefore / 5, $"KL {divergenceBefore} → {divergence}");
        }

        [Fact]
        public void DistillSequences_TransformerAndRecurrentStudentsLearnEveryPositionFromItsOwnTeacherDistribution()
        {
            // the teacher's distribution at a position depends on the token there and the one before, so outputs moved by
            // one position would teach a different task
            Quad[][][] transfer = TokenSequences(200, 50), heldOut = TokenSequences(60, 51);
            var options = new DistillationOptions { Alpha = 1, Temperature = 2, Training = new TrainingOptions { Epochs = 30, BatchSize = 4, Seed = 6 } };

            ISequenceNetwork transformer = Transformer(13, 0.01f);
            (double transformerBefore, _) = CompareSequences(transformer.Propagate, heldOut);
            NetworkTrainer.DistillSequences(transformer, SequenceTeacher, transfer, null, options);
            (double transformerAgreement, double transformerDivergence) = CompareSequences(transformer.Propagate, heldOut);
            Assert.True(transformerAgreement > 0.92 && transformerDivergence < 0.02, $"transformer: agreement {transformerBefore} → {transformerAgreement}, KL {transformerDivergence}");

            IRecurrentNetwork recurrent = Recurrent(14, 0.01f);
            (double recurrentBefore, _) = CompareSequences(recurrent.Propagate, heldOut);
            NetworkTrainer.DistillSequences(recurrent, x => SequenceTeacherLogits(x), transfer, null,
                                            new DistillationOptions { Alpha = 1, Temperature = 2, TeacherOutputs = TeacherOutputType.Logits, Training = options.Training });
            (double recurrentAgreement, double recurrentDivergence) = CompareSequences(recurrent.Propagate, heldOut);
            Assert.True(recurrentAgreement > 0.9 && recurrentDivergence < 0.02, $"recurrent: agreement {recurrentBefore} → {recurrentAgreement}, KL {recurrentDivergence}");
        }

        [Fact]
        public void DistillSequences_SmallTransformerImitatesALargerTrainedOne()
        {
            Quad[][][] training = TokenSequences(150, 60), heldOut = TokenSequences(60, 61);
            Quad[][][] labels = training.Select(x => SequenceTeacher(x).Select(p => OneHot(ArgMax(p), 3)).ToArray()).ToArray();
            ISequenceNetwork teacher = Transformer(15, 0.01f, model: 16);
            NetworkTrainer.FitSequences(teacher, training, labels, new TrainingOptions { Epochs = 30, BatchSize = 4, Seed = 7 });
            ((ITrainingMode)teacher).Training = false;
            Quad[][][] taught = heldOut.Select(teacher.Propagate).ToArray();
            ((ITrainingMode)teacher).Training = true;

            ISequenceNetwork student = Transformer(16, 0.01f, model: 4);
            NetworkTrainer.DistillSequences(student, teacher, training, null,
                                            new DistillationOptions { Alpha = 1, Temperature = 2, Training = new TrainingOptions { Epochs = 30, BatchSize = 4, Seed = 8 } });

            int agreed = 0, positions = 0;
            for (int s = 0; s < heldOut.Length; s++)
            {
                Quad[][] outputs = student.Propagate(heldOut[s]);
                for (int t = 0; t < outputs.Length; t++, positions++)
                {
                    if (ArgMax(outputs[t]) == ArgMax(taught[s][t])) agreed++;
                }
            }

            Assert.True(agreed > 0.9 * positions, $"{agreed} of {positions}");
            Assert.True(((ITrainingMode)teacher).Training);
        }

        [Fact]
        public void DistillSequences_FromACompactTeacherWithValidationKeepsTheBestStudent()
        {
            ISequenceNetwork original = Transformer(17, 0.01f, model: 16);
            ICompactSequenceNetwork teacher = NetworkCompactor.CompactSequence(original);
            Quad[][][] sequences = TokenSequences(80, 62), validation = TokenSequences(20, 63);
            Quad[][][] validationLabels = validation.Select(x => teacher.Propagate(x).Select(p => OneHot(ArgMax(p), 3)).ToArray()).ToArray();
            double Divergence(ISequenceNetwork student) => validation.Average(x =>
                teacher.Propagate(x).Zip(student.Propagate(x), (p, q) => p.Zip(q, (a, b) => (float)a * Math.Log((float)a / (float)b)).Sum()).Sum());

            ISequenceNetwork student = Transformer(18, 0.01f);
            double before = Divergence(student);
            TrainingResult<ISequenceNetwork> result = NetworkTrainer.DistillSequences(student, teacher, sequences, null,
                                                                                      new DistillationOptions { Alpha = 1, Temperature = 1, Training = new TrainingOptions { Epochs = 15, BatchSize = 4, Seed = 9, Accuracy = true } },
                                                                                      validation, validationLabels);

            Assert.True(Divergence(student) < before / 3, $"KL {before} → {Divergence(student)}");
            Assert.All(result.History, x => Assert.NotNull(x.ValidationLoss));
            Assert.All(result.History, x => Assert.NotNull(x.ValidationAccuracy));
            Assert.IsType<TransformerNetworkClass>(result.BestNetwork);
            Assert.Equal(result.History.Min(x => (float)x.ValidationLoss), (float)result.BestLoss);
        }

        [Fact]
        public void Distill_OnnxTeacherIntoASmallerStudent()
        {
            // a larger teacher trained on labels, exported to ONNX and imported back
            Quad[][] inputs = Points(400, 70), heldOut = Points(400, 71);
            Quad[][] labels = inputs.Select(x => OneHot(ArgMax(TeacherLogits(x)), 3)).ToArray();
            IMatrixNetwork trained = Matrix(32, 9, 0.01f);
            NetworkTrainer.Fit(trained, inputs, labels, new TrainingOptions { Epochs = 30, Seed = 4 });
            OnnxModel teacher = OnnxImporter.Load(OnnxExporter.Export(trained));
            for (int i = 0; i < 5; i++)
            {
                Quad[] exported = teacher.Propagate(heldOut[i]), original = trained.Propagate(heldOut[i]);
                for (int k = 0; k < 3; k++) Assert.Equal((float)original[k], (float)exported[k], 5);
            }

            IMatrixNetwork student = Matrix(6, 10, 0.01f);
            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(student, teacher, inputs, null,
                                                                           new DistillationOptions { Alpha = 1, Temperature = 3, Training = new TrainingOptions { Epochs = 30, Seed = 5 } });

            (double agreement, double divergence) = Compare(student.Propagate, teacher.Propagate, heldOut);
            Assert.True(agreement > 0.93 && divergence < 0.05, $"agreement {agreement}, KL {divergence}");
            Assert.Equal(30, result.History.Count);
        }

        // ---------------------------------------------------------------- the teacher, validation and batches

        [Fact]
        public void Teacher_IsAskedOncePerTrainingInputAndNotForTheValidationSplit()
        {
            Quad[][] inputs = Points(20, 80);
            Quad[][] labels = inputs.Select(x => OneHot(ArgMax(TeacherLogits(x)), 3)).ToArray();
            var asked = new List<Quad[]>();
            Quad[] Teacher(Quad[] x)
            {
                asked.Add(x);
                return TeacherProbabilities(x);
            }

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(Matrix(4, 1, 0.01f), Teacher, inputs, labels,
                                                                           new DistillationOptions { Training = new TrainingOptions { Epochs = 4, ValidationSplit = 0.25f, Seed = 1 } });

            Assert.Equal(inputs.Take(15), asked);
            Assert.All(result.History, x => Assert.NotNull(x.ValidationLoss));
        }

        [Fact]
        public void Teacher_NetworkIsPropagatedOutsideTrainingMode()
        {
            Quad[][] inputs = Points(30, 81);
            IMatrixNetwork teacher = Matrix(8, 2, 0.01f, dropout: 0.5f);
            var training = new TrainingOptions { Epochs = 2, Seed = 1, KeepBestNetwork = false };

            IMatrixNetwork byNetwork = Matrix(4, 3, 0.01f), byFunction = Matrix(4, 3, 0.01f);
            NetworkTrainer.Distill(byNetwork, teacher, inputs, null, new DistillationOptions { Training = training });
            Assert.True(teacher.Training);

            teacher.Training = false;
            NetworkTrainer.Distill(byFunction, x => teacher.Propagate(x), inputs, null, new DistillationOptions { Training = training });
            foreach (Quad[] x in Points(5, 82)) Assert.Equal(Bits(byFunction.Propagate(x)), Bits(byNetwork.Propagate(x)));
        }

        [Fact]
        public void Validation_IsTheCrossEntropyOfTheLabelsAndKeepsTheBestStudent()
        {
            Quad[][] inputs = Points(60, 83), validation = Points(30, 84);
            Quad[][] validationLabels = validation.Select(x => OneHot(ArgMax(TeacherLogits(x)), 3)).ToArray();
            IMatrixNetwork student = Matrix(8, 4, 0.01f, dropout: 0.3f);
            var measured = new Dictionary<int, (double Loss, double Accuracy)>();

            TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(student, TeacherProbabilities, inputs, null, new DistillationOptions
            {
                Training = new TrainingOptions
                {
                    Epochs = 5, Seed = 2, ValidationInputs = validation, ValidationTargets = validationLabels, Accuracy = true,
                    EpochCompleted = epoch =>
                    {
                        student.Training = false;
                        Quad[][] outputs = validation.Select(x => (Quad[])student.Propagate(x).Clone()).ToArray();
                        student.Training = true;
                        measured[epoch.Epoch] = (outputs.Select((p, i) => -Math.Log((float)p[ArgMax(validationLabels[i])])).Average(),
                                                 outputs.Select((p, i) => ArgMax(p) == ArgMax(validationLabels[i]) ? 1.0 : 0).Average());
                        return true;
                    }
                }
            });

            Assert.All(result.History, x => Assert.Equal(measured[x.Epoch].Loss, (float)x.ValidationLoss, 5));
            Assert.All(result.History, x => Assert.Equal(measured[x.Epoch].Accuracy, (float)x.ValidationAccuracy, 5));
            Assert.Equal(result.History.Min(x => (float)x.ValidationLoss), (float)result.BestLoss);
            Assert.NotNull(result.BestNetwork);
            Assert.True(student.Training);
        }

        [Fact]
        public void Batches_DoNotDependOnTheNumberOfThreadsAndClipTheGradient()
        {
            Quad[][] inputs = Points(40, 85);
            float[] Train(int threads, float clip)
            {
                IMatrixNetwork student = Matrix(6, 5, 0.05f);
                NetworkTrainer.Distill(student, TeacherProbabilities, inputs, null, new DistillationOptions
                {
                    Training = new TrainingOptions
                    {
                        Epochs = 3, BatchSize = 8, Seed = 3, KeepBestNetwork = false,
                        BatchOptions = new BatchOptions { ChunkSize = 2, MaxDegreeOfParallelism = threads, MaxGradientNorm = clip }
                    }
                });
                return Points(5, 86).SelectMany(x => student.Propagate(x).Select(v => (float)v)).ToArray();
            }

            Assert.Equal(Train(1, 0), Train(-1, 0));
            Assert.Equal(Train(1, 0.01f), Train(4, 0.01f));
            Assert.NotEqual(Train(1, 0), Train(1, 0.01f));
        }

        // ---------------------------------------------------------------- refusals

        [Fact]
        public void Refuses_AStudentWhoseSoftMaxDividesByTheSum()
        {
            Quad[][] inputs = Points(4, 90);
            var matrix = Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f, type: SoftMaxType.DivideBySum), TeacherProbabilities, inputs, null));
            Assert.Contains("SoftMaxType.Exponential", matrix.Message);
            Assert.Equal("student", matrix.ParamName);

            INetwork neurons = NetworkFactory.BuildFFN(Settings(2, 3, 1, type: SoftMaxType.DivideBySum), Hidden(3));
            Assert.Contains("Exponential", Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(neurons, TeacherProbabilities, inputs, null)).Message);
        }

        [Fact]
        public void Refuses_TeacherOutputsThatDoNotFitTheStudent()
        {
            Quad[][] inputs = Points(4, 91);
            IMatrixNetwork student = Matrix(4, 1, 0.01f);

            ArgumentException size = Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(student, x => new Quad[] { 0.5f, 0.5f }, inputs, null));
            Assert.Equal("teacher", size.ParamName);
            Assert.Contains("2 outputs", size.Message);
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(student, x => null, inputs, null));
            Assert.Contains("Logits", Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(student, TeacherLogits, inputs, null)).Message);
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(student, x => new Quad[] { float.NaN, 0, 0 }, inputs, null,
                                                                          new DistillationOptions { TeacherOutputs = TeacherOutputType.Logits }));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(student, student, inputs, null));

            ISequenceNetwork transformer = Transformer(1, 0.01f);
            Quad[][][] sequences = TokenSequences(3, 92);
            Assert.Contains("positions", Assert.Throws<ArgumentException>(() => NetworkTrainer.DistillSequences(transformer, x => SequenceTeacher(x).Skip(1).ToArray(), sequences, null)).Message);
            Assert.Throws<ArgumentException>(() => NetworkTrainer.DistillSequences(transformer, x => SequenceTeacher(x).Select(p => p.Take(2).ToArray()).ToArray(), sequences, null));
        }

        [Theory]
        [InlineData(0.5f, 0.5f)]
        [InlineData(float.NaN, 0.5f)]
        [InlineData(float.PositiveInfinity, 0.5f)]
        [InlineData(2f, -0.1f)]
        [InlineData(2f, 1.1f)]
        [InlineData(2f, float.NaN)]
        public void Refuses_InvalidTemperatureOrAlpha(float temperature, float alpha)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f), TeacherProbabilities, Points(4, 93), null,
                                                                                    new DistillationOptions { Temperature = temperature, Alpha = alpha }));
        }

        [Fact]
        public void Refuses_WhatDistillationCannotTrain()
        {
            Quad[][] inputs = Points(6, 94);
            Quad[][] labels = inputs.Select(x => OneHot(0, 3)).ToArray();

            Assert.Throws<ArgumentOutOfRangeException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f), TeacherProbabilities, inputs, null,
                                                                                    new DistillationOptions { TeacherOutputs = (TeacherOutputType)5 }));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f), TeacherProbabilities, inputs, labels.Take(5).ToArray()));
            Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f), TeacherProbabilities, inputs, labels.Select(x => x.Take(2).ToArray()).ToArray()));
            Assert.Contains("label", Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(Matrix(4, 1, 0.01f), TeacherProbabilities, inputs, null,
                                                                                    new DistillationOptions { Training = new TrainingOptions { ValidationSplit = 0.5f } })).Message);

            INetwork neurons = NetworkFactory.BuildFFN(Settings(2, 3, 1), Hidden(3));
            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Distill(neurons, TeacherProbabilities, inputs, null,
                                                                              new DistillationOptions { Training = new TrainingOptions { BatchSize = 2 } }));

            INetwork normalized = NetworkFactory.BuildMatrixFFN(Settings(2, 3, 1, softMax: false, normalize: true), Hidden(3));
            Assert.Contains("ShouldNormalize", Assert.Throws<ArgumentException>(() => NetworkTrainer.Distill(normalized, TeacherProbabilities, inputs, null)).Message);

            Assert.Throws<NotSupportedException>(() => NetworkTrainer.Distill(new NotAStudent(), TeacherProbabilities, inputs, null));
        }

        /// <summary>
        /// A network distillation knows nothing about
        /// </summary>
        private sealed class NotAStudent : INetwork
        {
            public Quad[] Values => new Quad[3];

            public Quad[] Errors => new Quad[3];

            public Quad[] InputGradients => new Quad[2];

            public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

            public Quad[] Propagate(params Quad[] values) => Values;

            public Quad Backpropagate(params Quad[] targets) => 0;

            public void Save(string fullDirPath, string fileName) => throw new NotSupportedException();
        }
    }
}
