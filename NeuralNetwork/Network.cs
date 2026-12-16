using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Abstractions.Interfaces.Synapses;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Neurons;
using ANN.Net.Utils;

namespace ANN.Net
{
    [Serializable]
    internal sealed partial class Network : ANNetwork, INetwork, IVectorNetwork, IPartialInputNetwork
    {
        /// <summary>
        /// Inputs that were silent in the last propagation; null when every input had a value
        /// </summary>
        private bool[] silentInputs;
        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues { get; }

        private readonly bool shouldNormalize;
        private readonly bool applySoftMax;
        public ILayer<IInputNeuron> InputNeurons;
        public ICollection<ILayer<IHiddenNeuron>> HiddenLayers;
        public ILayer<IOutputNeuron> OutputNeurons;
        public ICollection<LearningRateOptimizer> Optimizers { get; }

        private ILossFunction lossFunction;

        public Network(NetworkSettings settings)
        {
            this.MinMaxValues = settings.MinMaxValues;
            this.shouldNormalize = settings.ShouldNormalize;
            this.Errors = new Quad[settings.OutputSettings.NeuronsCount];
            this.applySoftMax = settings.OutputApplySoftMax;
            if (!Enum.IsDefined(settings.SoftMaxType)) throw new ArgumentException("Invalid value", nameof(settings.SoftMaxType));
            this.SoftMaxType = settings.SoftMaxType;
            this.Optimizers = new List<LearningRateOptimizer>();
            this.lossFunction = NetworkUtils.GetLossFunction(settings.LossType, settings.LossOptions);
            this.LossType = settings.LossType;
            this.LossOptions = settings.LossOptions;
        }

        internal LossFunctionTypes LossType { get; }

        internal LossOptions LossOptions { get; }

        internal bool ShouldNormalize => shouldNormalize;

        internal bool ApplySoftMax => applySoftMax;

        internal SoftMaxType SoftMaxType { get; }

        public Quad[] Values
        {
            get
            {
                if (applySoftMax)
                {
                    Quad[] sums = OutputNeurons.Select(x => x.Value).ToArray();
                    if (SoftMaxType == SoftMaxType.Exponential)
                    {
                        Transformers.TransformerUtils.SoftMax(sums);
                        return sums;
                    }

                    Quad sum = sums.Sum(x => x);
                    return sums.Select(x => x / sum).ToArray();
                }
                else
                {
                    return OutputNeurons.Select(x => x.Value).ToArray();
                }
            }
        }

        public Quad[] Errors { get; }

        /// <summary>
        /// Gradient of the loss with respect to every input value, from the last backpropagation
        /// </summary>
        public Quad[] InputGradients => InputNeurons.OfType<InputNeuron>().Select((n, i) => silentInputs?[i] == true ? 0 : n.Gradient).ToArray();

        public Quad[] Propagate(Quad[] values)
        {
            if (values == null) throw new ArgumentNullException(nameof(values));

            int inputsCount = InputNeurons.Count(n => !(n is BiasNeuron));
            if (values.Length != inputsCount)
                throw new ArgumentException($"Expected {inputsCount} input values but found {values.Length}", nameof(values));

            return PropagateInputs(values, null);
        }

        public Quad[] PropagatePartial(Quad?[] values, IReadOnlyList<Quad> defaults = null)
        {
            (Quad[] resolved, bool[] silent) = PartialInputs.Resolve(values, defaults, InputSize);
            return PropagateInputs(resolved, silent);
        }

        public Quad[] PropagatePartial(IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null)
        {
            return PropagatePartial(PartialInputs.FromIndexes(values, InputSize), defaults);
        }

        /// <summary>
        /// Every input neuron fires, so that every neuron after it hears from all its inputs; a silent one fires 0
        /// without activation, which its synapses turn into 0 for every neuron they reach
        /// </summary>
        private Quad[] PropagateInputs(Quad[] values, bool[] silent)
        {
            silentInputs = silent;
            if (shouldNormalize)
            {
                Quad[] normalizedValues = new Quad[values.Length];
                for (int i = 0; i < values.Length; i++)
                {
                    normalizedValues[i] = silent?[i] == true ? 0 : NetworkUtils.Normalize(values[i], MinMaxValues[i].Item1, MinMaxValues[i].Item2);
                }
                values = normalizedValues;
            }

            int index = 0;
            foreach (IInputNeuron neuron in InputNeurons)
            {
                if (neuron is BiasNeuron) continue;
                bool quiet = silent?[index] == true;
                neuron.Propagate(quiet ? new NeuronPropagateEventArgs(0) { ShouldActivate = false } : new NeuronPropagateEventArgs(values[index]));
                index++;
            }

            // bias neurons have no inputs, so the network fires them itself on every propagation
            foreach (IInputNeuron neuron in InputNeurons)
            {
                if (neuron is BiasNeuron bias) bias.Propagate(new NeuronPropagateEventArgs(1));
            }

            if (HiddenLayers != null)
            {
                foreach (ILayer<IHiddenNeuron> layer in HiddenLayers)
                {
                    foreach (IHiddenNeuron neuron in layer)
                    {
                        if (neuron is BiasNeuron bias) bias.Propagate(new NeuronPropagateEventArgs(1));
                    }
                }
            }

            return Values;
        }

        public Quad Backpropagate(Quad[] targets)
        {
            List<ErrorResult> results = Results(targets);

            // the network learns what the loss asks for: its gradient goes back through the soft-max and every layer
            Quad[] gradients = this.lossFunction.CalculateGradient(results);
            this.BackpropagateGradient(gradients);
            gradients.CopyTo(this.Errors, 0);
            return this.lossFunction.CalculateLoss(results);
        }

        public Quad Loss(params Quad[] targets) => this.lossFunction.CalculateLoss(Results(targets));

        /// <summary>
        /// The outputs of the last propagation with their targets, normalized as the outputs are
        /// </summary>
        private List<ErrorResult> Results(Quad[] targets)
        {
            if (targets == null) throw new ArgumentNullException(nameof(targets));
            if (targets.Length != OutputNeurons.Count)
                throw new ArgumentException($"Expected {OutputNeurons.Count} targets but found {targets.Length}", nameof(targets));

            if (shouldNormalize)
            {
                Quad[] normalizedValues = new Quad[targets.Length];
                for (int i = 0; i < targets.Length; i++)
                {
                    normalizedValues[i] = NetworkUtils.Normalize(targets[i], MinMaxValues[i].Item1, MinMaxValues[i].Item2);
                }
                targets = normalizedValues;
            }

            Quad[] values = Values;
            var results = new List<ErrorResult>(targets.Length);
            for (int i = 0; i < targets.Length; i++)
            {
                results.Add(new ErrorResult { Target = targets[i], Predicted = values[i] });
            }

            return results;
        }

        public int InputSize => InputNeurons.Count(n => n is not BiasNeuron);

        public int OutputSize => OutputNeurons.Count;

        /// <summary>
        /// Synapses with their own weight, and every shared weight once
        /// </summary>
        public long ParameterCount
        {
            get
            {
                IEnumerable<INeuron> neurons = InputNeurons.Cast<INeuron>()
                    .Concat((HiddenLayers ?? Enumerable.Empty<ILayer<IHiddenNeuron>>()).SelectMany(x => x).Cast<INeuron>())
                    .Concat(OutputNeurons.Cast<INeuron>());
                var shared = new HashSet<object>(ReferenceEqualityComparer.Instance);
                long own = 0;
                foreach (ISynapse synapse in neurons.Where(x => x.Inputs != null).SelectMany(x => x.Inputs))
                {
                    if (synapse is Connections.SharedWeightSynapse sharing) shared.Add(sharing.SharedWeight);
                    else if (synapse is Connections.ActiveSynapse) own++;
                }

                return own + shared.Count;
            }
        }

        /// <summary>
        /// The gradient is taken with respect to the outputs <see cref="Propagate"/> returned, through the division by
        /// their sum of a soft-max network. The returned gradient is with respect to the inputs before normalization
        /// </summary>
        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputNeurons.Count, nameof(outputGradients));

            Quad[] gradients = !applySoftMax
                ? outputGradients
                : SoftMaxType == SoftMaxType.Exponential
                    ? GradientUtils.ThroughSoftMax(outputGradients, Values)
                    : GradientUtils.ThroughDivideBySum(outputGradients, OutputNeurons.Select(x => x.Value).ToArray());
            return BackpropagateSums(gradients);
        }

        /// <summary>
        /// Back through every layer from the gradient of the values of the output neurons, the weighted sums before the
        /// soft-max of a soft-max network
        /// </summary>
        private Quad[] BackpropagateSums(Quad[] gradients)
        {
            for (int i = 0; i < gradients.Length; i++)
            {
                this.Errors[i] = gradients[i];
                OutputNeurons[i].Backpropagate(new BackpropagateEventArgs(gradients[i]));
            }

            Quad[] inputGradients = InputGradients;
            if (!shouldNormalize) return inputGradients;
            return inputGradients.Select((g, i) => g / (MinMaxValues[i].Item2 - MinMaxValues[i].Item1)).ToArray();
        }
    }
}
