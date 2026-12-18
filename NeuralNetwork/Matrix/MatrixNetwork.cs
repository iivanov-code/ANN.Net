using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Neurons;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Matrix
{
    /// <summary>
    /// Fully connected layered network with one weight matrix and one bias vector per layer. It reproduces the
    /// neuron-graph <see cref="Network"/> operation by operation: the same normalization, input activation, sums in the
    /// same order (inputs first, the bias last), divide-by-sum soft-max, loss, gradients computed with the weights
    /// before their update, and the same optimizer rules. Built with the same settings and seed it starts from the same
    /// weights, so both networks give bit-identical results
    /// </summary>
    [Serializable]
    internal sealed partial class MatrixNetwork : ANNetwork, IMatrixNetwork
    {
        /// <summary>
        /// Inputs that were silent in the last propagation; null when every input had a value
        /// </summary>
        private bool[] silentInputs;

        private readonly ILossFunction lossFunction;
        private readonly IActivationFunction inputFunction;
        private Quad[] inputPreActivations;
        private Quad[] inputValues;
        private BatchTrainer<MatrixNetwork> trainer;
        private Convolutional.NetworkMode mode = new Convolutional.NetworkMode();

        /// <summary>
        /// Training mode (the default): the dropout of hidden layers drops values. Set to false for inference
        /// </summary>
        public bool Training
        {
            get => mode.Training;
            set => mode.Training = value;
        }

        internal MatrixNetwork(int inputCount, bool inputBias, ActivationTypes inputActivation, bool shouldNormalize, IReadOnlyList<Tuple<Quad, Quad>> minMax,
                               bool softMax, LossFunctionTypes lossType, LossOptions lossOptions, SoftMaxType softMaxType = SoftMaxType.DivideBySum)
        {
            if (!Enum.IsDefined(softMaxType)) throw new ArgumentException("Invalid value", nameof(softMaxType));
            SoftMaxType = softMaxType;
            InputCount = inputCount;
            InputBias = inputBias;
            InputActivation = inputActivation;
            inputFunction = NetworkUtils.GetActivation(inputActivation);
            ShouldNormalize = shouldNormalize;
            MinMaxValues = minMax;
            OutputApplySoftMax = softMax;
            LossType = lossType;
            LossOptions = lossOptions;
            lossFunction = NetworkUtils.GetLossFunction(lossType, lossOptions);
            Optimizers = new List<LearningRateOptimizer>();
            Layers = new List<MatrixLayer>();
        }

        internal int InputCount { get; }

        internal bool InputBias { get; }

        internal ActivationTypes InputActivation { get; }

        internal bool ShouldNormalize { get; }

        internal bool OutputApplySoftMax { get; }

        internal SoftMaxType SoftMaxType { get; }

        internal LossFunctionTypes LossType { get; }

        internal LossOptions LossOptions { get; }

        internal List<MatrixLayer> Layers { get; }

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues { get; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public long ParameterCount => Layers.Sum(x => (long)x.Weights.Length + (x.Bias?.Length ?? 0));

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors { get; private set; } = Array.Empty<Quad>();

        public Quad[] InputGradients { get; private set; } = Array.Empty<Quad>();

        /// <summary>
        /// Builds the network <c>NetworkFactory.BuildFFN</c> would build, drawing the initial weights in the same order
        /// </summary>
        public static MatrixNetwork Build(NetworkSettings settings, IEnumerable<RecurrentLayerSettings> hiddenSettings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            using IDisposable seed = NetworkUtils.SeedRandom(settings.Seed);

            var network = new MatrixNetwork(settings.InputSettings.NeuronsCount, settings.InputSettings.HasBiasNeuron, settings.InputSettings.ActivationType,
                                            settings.ShouldNormalize, settings.MinMaxValues, settings.OutputApplySoftMax, settings.LossType, settings.LossOptions,
                                            settings.SoftMaxType);

            int previous = settings.InputSettings.NeuronsCount;
            bool previousBias = settings.InputSettings.HasBiasNeuron;

            foreach (RecurrentLayerSettings layer in hiddenSettings ?? Enumerable.Empty<RecurrentLayerSettings>())
            {
                if (layer.CellType != NeuronType.Normal || layer.PrevLayerConnectionType != LayerConnectionType.FullyConnected)
                    throw new NotSupportedException("Matrix networks support fully connected layers of normal neurons only");

                for (int i = 0; i < layer.LayersCount; i++)
                {
                    network.Layers.Add(MatrixLayer.Create(previous, previousBias, true, layer, network.Optimizers));
                    previous = layer.NeuronsCount;
                    previousBias = layer.HasBiasNeuron;
                }
            }

            network.Layers.Add(MatrixLayer.Create(previous, previousBias, !settings.OutputApplySoftMax, settings.OutputSettings, network.Optimizers));
            return network;
        }

        /// <summary>
        /// Copies the weights, optimizer types and learning rates of a fully connected neuron-graph network. The state
        /// of optimizers such as Adam starts afresh
        /// </summary>
        public static MatrixNetwork FromNetwork(Network source)
        {
            ArgumentNullException.ThrowIfNull(source);

            List<INeuron> inputs = source.InputNeurons.Where(x => x is not BiasNeuron).Cast<INeuron>().ToList();
            INeuron inputBias = source.InputNeurons.FirstOrDefault(x => x is BiasNeuron);
            if (inputs.Count == 0 || inputs.Any(x => x.GetType() != typeof(InputNeuron)))
                throw new NotSupportedException("Matrix networks support plain input neurons only");

            ActivationTypes inputActivation = ((Neuron)inputs[0]).GetActivationType();
            if (inputs.Any(x => ((Neuron)x).GetActivationType() != inputActivation))
                throw new NotSupportedException("Matrix networks need the same activation for every input");

            var network = new MatrixNetwork(inputs.Count, inputBias != null, inputActivation, source.ShouldNormalize, source.MinMaxValues,
                                            source.ApplySoftMax, source.LossType, source.LossOptions, source.SoftMaxType);

            List<List<INeuron>> layers = (source.HiddenLayers ?? Enumerable.Empty<ILayer<IHiddenNeuron>>())
                .Select(layer => layer.Cast<INeuron>().ToList())
                .Append(source.OutputNeurons.Cast<INeuron>().ToList())
                .ToList();

            List<INeuron> previous = inputs;
            INeuron previousBias = inputBias;
            for (int l = 0; l < layers.Count; l++)
            {
                List<INeuron> neurons = layers[l].Where(x => x is not BiasNeuron).ToList();
                network.Layers.Add(MatrixLayer.From(previous, previousBias, neurons, l == layers.Count - 1, network.Optimizers));

                previous = neurons;
                previousBias = layers[l].FirstOrDefault(x => x is BiasNeuron);
            }

            return network;
        }

        public Quad[] Propagate(params Quad[] values)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Length != InputCount)
                throw new ArgumentException($"Expected {InputCount} input values but found {values.Length}", nameof(values));

            return PropagateInputs(values, null);
        }

        public Quad[] PropagatePartial(Quad?[] values, IReadOnlyList<Quad> defaults = null)
        {
            (Quad[] resolved, bool[] silent) = PartialInputs.Resolve(values, defaults, InputCount);
            return PropagateInputs(resolved, silent);
        }

        public Quad[] PropagatePartial(IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null)
        {
            return PropagatePartial(PartialInputs.FromIndexes(values, InputCount), defaults);
        }

        /// <summary>
        /// A silent input gives 0 without normalization or activation, so its weights add nothing
        /// </summary>
        private Quad[] PropagateInputs(Quad[] values, bool[] silent)
        {
            silentInputs = silent;
            var pre = new Quad[InputCount];
            var activated = new Quad[InputCount];
            for (int i = 0; i < InputCount; i++)
            {
                if (silent?[i] == true) continue;

                Quad value = ShouldNormalize ? NetworkUtils.Normalize(values[i], MinMaxValues[i].Item1, MinMaxValues[i].Item2) : values[i];
                pre[i] = value;
                activated[i] = inputFunction.Activation(ref value);
            }

            inputPreActivations = pre;
            inputValues = activated;

            Quad[] current = activated;
            foreach (MatrixLayer layer in Layers)
            {
                current = layer.Propagate(current, mode.Training);
            }

            Values = OutputValues(current);
            return Values;
        }

        /// <summary>
        /// The network's soft-max: exponential, or every output divided by the sum of all outputs, summed as the
        /// neuron-graph network does
        /// </summary>
        private Quad[] OutputValues(Quad[] outputs)
        {
            if (!OutputApplySoftMax) return (Quad[])outputs.Clone();
            if (SoftMaxType == SoftMaxType.Exponential)
            {
                var exponential = (Quad[])outputs.Clone();
                Transformers.TransformerUtils.SoftMax(exponential);
                return exponential;
            }

            float sum = outputs.Sum(x => (float)x);
            return outputs.Select(x => x / sum).ToArray();
        }

        public Quad Backpropagate(params Quad[] targets)
        {
            List<ErrorResult> results = Results(targets);
            MatrixLayer last = Layers[^1];

            // the network learns what the loss asks for: its gradient goes back through the soft-max and every layer
            Quad[] gradients = lossFunction.CalculateGradient(results);
            BackpropagateLayers(ThroughSoftMax(gradients, last.Values));
            Errors = gradients;
            return lossFunction.CalculateLoss(results);
        }

        public Quad Loss(params Quad[] targets) => lossFunction.CalculateLoss(Results(targets));

        /// <summary>
        /// The outputs of the last propagation with their targets, normalized as the outputs are
        /// </summary>
        private List<ErrorResult> Results(Quad[] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            if (inputValues == null) throw new InvalidOperationException("Propagate must be called first");

            MatrixLayer last = Layers[^1];
            if (targets.Length != last.Outputs)
                throw new ArgumentException($"Expected {last.Outputs} targets but found {targets.Length}", nameof(targets));

            if (ShouldNormalize)
            {
                targets = targets.Select((x, i) => NetworkUtils.Normalize(x, MinMaxValues[i].Item1, MinMaxValues[i].Item2)).ToArray();
            }

            var results = new List<ErrorResult>(targets.Length);
            for (int i = 0; i < targets.Length; i++)
            {
                results.Add(new ErrorResult { Target = targets[i], Predicted = Values[i] });
            }

            return results;
        }

        /// <summary>
        /// One step of mini-batch gradient descent: the gradients of all samples, computed on several threads with the
        /// weights before the step, are averaged and every weight is updated once. Returns the mean loss. A batch of one
        /// sample trains exactly like Propagate and Backpropagate
        /// </summary>
        public Quad TrainBatch(IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));

            trainer ??= new BatchTrainer<MatrixNetwork>(Replicate);
            return trainer.Train(inputs.Count, options, (replica, i) =>
            {
                replica.Propagate(inputs[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        /// <summary>
        /// One step on a loss of all outputs together; see <see cref="IVectorNetwork.TrainOutputs"/>. Every sample is
        /// computed with the weights before the step, on several threads, and every weight is updated once
        /// </summary>
        public Quad TrainOutputs(IReadOnlyList<Quad[]> inputs, BatchLoss loss, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(loss);

            trainer ??= new BatchTrainer<MatrixNetwork>(Replicate);
            return trainer.TrainOutputs(inputs.Count, options, (replica, i) => replica.Propagate(inputs[i]), loss,
                                        (replica, _, gradient) => replica.BackpropagateGradient(gradient));
        }

        private MatrixNetwork Replicate(ReplicaContext context)
        {
            var replica = new MatrixNetwork(InputCount, InputBias, InputActivation, ShouldNormalize, MinMaxValues, OutputApplySoftMax, LossType, LossOptions, SoftMaxType)
            {
                mode = mode
            };
            replica.Layers.AddRange(Layers.Select((x, l) => context.Named("layers", () => context.Named(l.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                                                                                         () => x.Replicate(context)))));
            return replica;
        }

        public int InputSize => InputCount;

        public int OutputSize => Layers[^1].Outputs;

        /// <summary>
        /// The gradient is taken with respect to the outputs <see cref="Propagate"/> returned, through the division by
        /// their sum of a soft-max network. The returned gradient is with respect to the inputs before normalization
        /// </summary>
        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputSize, nameof(outputGradients));
            if (inputValues == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            Quad[] gradient = ThroughSoftMax(outputGradients, Layers[^1].Values);
            Errors = gradient;
            BackpropagateLayers(gradient);

            if (!ShouldNormalize) return (Quad[])InputGradients.Clone();
            return InputGradients.Select((g, i) => g / (MinMaxValues[i].Item2 - MinMaxValues[i].Item1)).ToArray();
        }

        /// <summary>
        /// The gradient of the weighted sums of the last layer from that of the outputs
        /// </summary>
        private Quad[] ThroughSoftMax(Quad[] gradients, Quad[] sums)
        {
            if (!OutputApplySoftMax) return (Quad[])gradients.Clone();
            return SoftMaxType == SoftMaxType.Exponential ? GradientUtils.ThroughSoftMax(gradients, Values) : GradientUtils.ThroughDivideBySum(gradients, sums);
        }

        private void BackpropagateLayers(Quad[] gradient)
        {
            for (int l = Layers.Count - 1; l >= 0; l--)
            {
                gradient = Layers[l].Backpropagate(gradient, l == 0 ? inputValues : Layers[l - 1].Values);
            }

            // the input neurons report the gradient before their activation
            InputGradients = gradient.Select((g, i) => silentInputs?[i] == true ? 0 : g * inputFunction.Derivative(inputPreActivations[i])).ToArray();
        }
    }
}
