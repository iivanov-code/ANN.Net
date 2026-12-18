using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Connections;
using ANN.Net.Neurons;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Matrix
{
    /// <summary>
    /// Weights from every input, and from the bias neuron of the previous layer, to every neuron of a layer
    /// </summary>
    [Serializable]
    internal sealed class MatrixLayer : FineTuning.ILoraTarget
    {
        private readonly IActivationFunction function;

        internal MatrixLayer(int inputs, bool bias, int outputs, ActivationTypes activation, bool activate,
                             OptimizerTypes weightOptimizer, OptimizerTypes biasOptimizer, ICollection<LearningRateOptimizer> optimizers)
        {
            Inputs = inputs;
            Outputs = outputs;
            Activation = activation;
            Activate = activate;
            function = NetworkUtils.GetActivation(activation);
            Weights = new Quad[checked(inputs * outputs)];
            Bias = bias ? new Quad[outputs] : null;
            // the weight from input i to neuron j is at i * outputs + j, so every neuron has its own int8 scale
            WeightOptimizer = ArrayOptimizer.Create(weightOptimizer, Weights.Length, optimizers).Quantizable(Weights, outputs);
            BiasOptimizer = bias ? ArrayOptimizer.Create(biasOptimizer, outputs, optimizers) : null;
        }

        /// <summary>
        /// Training replica: the same weights, its own values of the last propagation, and optimizers that only collect
        /// gradients
        /// </summary>
        private MatrixLayer(MatrixLayer master, ReplicaContext context)
        {
            Inputs = master.Inputs;
            Outputs = master.Outputs;
            Activation = master.Activation;
            Activate = master.Activate;
            function = NetworkUtils.GetActivation(master.Activation);
            Weights = master.Weights;
            Bias = master.Bias;
            WeightOptimizer = context.Link(master.WeightOptimizer, master.Weights, "weights");
            BiasOptimizer = master.Bias == null ? null : context.Link(master.BiasOptimizer, master.Bias, "biases");
            Dropout = master.Dropout?.Replicate(context);
            Lora = master.Lora?.Replicate(context);
        }

        /// <summary>
        /// LoRA adapter of the weights, or null
        /// </summary>
        public FineTuning.LoraAdapter Lora { get; set; }

        int FineTuning.ILoraTarget.InputsCount => Inputs;

        int FineTuning.ILoraTarget.OutputsCount => Outputs;

        Span<Quad> FineTuning.ILoraTarget.WeightSpan => Weights;

        public MatrixLayer Replicate(ReplicaContext context) => new MatrixLayer(this, context);

        public int Inputs { get; }

        public int Outputs { get; }

        public ActivationTypes Activation { get; }

        /// <summary>
        /// False for the outputs of a soft-max network, which are not activated
        /// </summary>
        public bool Activate { get; }

        /// <summary>
        /// The weight from input i to neuron j is at i * <see cref="Outputs"/> + j
        /// </summary>
        public Quad[] Weights { get; }

        /// <summary>
        /// Weights from the bias neuron of the previous layer, or null when it has none
        /// </summary>
        public Quad[] Bias { get; }

        public ArrayOptimizer WeightOptimizer { get; }

        public ArrayOptimizer BiasOptimizer { get; }

        /// <summary>
        /// Dropout of the layer's values in training, or null
        /// </summary>
        public Dropout Dropout { get; set; }

        public Quad[] PreActivations { get; private set; }

        public Quad[] Values { get; private set; }

        public static MatrixLayer Create(int inputs, bool bias, bool activate, CommonLayerSettings settings, ICollection<LearningRateOptimizer> optimizers)
        {
            var layer = new MatrixLayer(inputs, bias, settings.NeuronsCount, settings.ActivationType, activate, settings.OptimizerType, settings.OptimizerType, optimizers);
            float dropout = settings is HiddenLayerSettings hidden ? hidden.Dropout : 0;
            if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(settings), dropout, "The dropout rate must be in [0, 1)");

            int fanIn = inputs + (bias ? 1 : 0);
            int outputs = settings.NeuronsCount;

            // the neuron-graph builder draws neuron by neuron, every neuron's inputs in order with the bias last
            for (int j = 0; j < outputs; j++)
            {
                for (int i = 0; i < fanIn; i++)
                {
                    Quad weight = settings.InitializationType switch
                    {
                        WeightInitType.Random => NetworkUtils.RandomWeight(),
                        WeightInitType.Xavier => NetworkUtils.GlorotWeight(fanIn, settings.NeuronsCount),
                        WeightInitType.He => NetworkUtils.HeWeight(fanIn),
                        _ => throw new ArgumentException($"Unknown initialization {settings.InitializationType}", nameof(settings))
                    };

                    if (i < inputs) layer.Weights[(i * outputs) + j] = weight;
                    else layer.Bias[j] = weight;
                }
            }

            // after the weights, so a network without dropout draws the same weights as before
            layer.Dropout = Dropout.Create(dropout);
            return layer;
        }

        public static MatrixLayer From(List<INeuron> previous, INeuron previousBias, List<INeuron> neurons, bool output, ICollection<LearningRateOptimizer> optimizers)
        {
            Type neuronType = output ? typeof(OutputNeuron) : typeof(HiddenNeuron);
            if (neurons.Count == 0 || neurons.Any(x => x.GetType() != neuronType))
                throw new NotSupportedException("Matrix networks support plain hidden and output neurons only");

            ActivationTypes activation = ((Neuron)neurons[0]).GetActivationType();
            bool activate = !output || ((OutputNeuron)neurons[0]).ApplyActivation;
            if (neurons.Any(x => ((Neuron)x).GetActivationType() != activation))
                throw new NotSupportedException("Matrix networks need the same activation for every neuron of a layer");

            List<BaseSynapse> synapses = neurons.SelectMany(x => x.Inputs).Select(x => x as BaseSynapse).ToList();
            if (synapses.Any(x => x?.GetType() != typeof(ActiveSynapse)))
                throw new NotSupportedException("Matrix networks support synapses with their own weight only");

            List<BaseSynapse> weights = synapses.Where(x => !ReferenceEquals(x.Input, previousBias)).ToList();
            List<BaseSynapse> biases = synapses.Where(x => ReferenceEquals(x.Input, previousBias)).ToList();
            (OptimizerTypes weightType, float weightRate, float weightDecay) = CommonOptimizer(weights);
            (OptimizerTypes biasType, float biasRate, float biasDecay) = biases.Count > 0 ? CommonOptimizer(biases) : (weightType, weightRate, weightDecay);

            var layer = new MatrixLayer(previous.Count, previousBias != null, neurons.Count, activation, activate, weightType, biasType, optimizers);
            layer.WeightOptimizer.LearningRate = weightRate;
            layer.WeightOptimizer.WeightDecay = weightDecay;
            CopyLookahead(weights[0].Optimizer, layer.WeightOptimizer);
            if (layer.BiasOptimizer != null)
            {
                layer.BiasOptimizer.LearningRate = biasRate;
                layer.BiasOptimizer.WeightDecay = biasDecay;
                CopyLookahead((biases.Count > 0 ? biases : weights)[0].Optimizer, layer.BiasOptimizer);
            }

            var index = new Dictionary<INeuron, int>(ReferenceEqualityComparer.Instance);
            for (int i = 0; i < previous.Count; i++) index.Add(previous[i], i);

            var filled = new bool[layer.Weights.Length + (layer.Bias?.Length ?? 0)];
            for (int j = 0; j < neurons.Count; j++)
            {
                int expected = 0;
                foreach (BaseSynapse synapse in neurons[j].Inputs.Cast<BaseSynapse>())
                {
                    int position;
                    if (ReferenceEquals(synapse.Input, previousBias)) position = layer.Weights.Length + j;
                    else if (index.TryGetValue(synapse.Input, out int i) && i == expected++) position = (i * neurons.Count) + j;
                    else throw new NotSupportedException("Matrix networks need every neuron connected to all neurons of the previous layer, in order");

                    if (filled[position]) throw new NotSupportedException("Matrix networks support one synapse per pair of neurons");
                    filled[position] = true;

                    if (position < layer.Weights.Length) layer.Weights[position] = synapse.Weight;
                    else layer.Bias[j] = synapse.Weight;

                    // the state of the synapse's own optimizer becomes the state of its entry of the array optimizer
                    if (synapse.Optimizer is IStatefulOptimizer stateful && stateful.SaveState() is OptimizerState state)
                    {
                        if (position < layer.Weights.Length) layer.WeightOptimizer.RestoreAt(position, state);
                        else layer.BiasOptimizer.RestoreAt(j, state);
                    }
                }
            }

            if (Array.IndexOf(filled, false) >= 0)
                throw new NotSupportedException("Matrix networks need fully connected layers");

            return layer;
        }

        private static (OptimizerTypes Type, float LearningRate, float WeightDecay) CommonOptimizer(List<BaseSynapse> synapses)
        {
            OptimizerTypes type = synapses[0].Optimizer.GetOptimizerType();
            float rate = RateOf(synapses[0].Optimizer);
            float decay = DecayOf(synapses[0].Optimizer);
            if (synapses.Any(x => x.Optimizer.GetOptimizerType() != type || !RateOf(x.Optimizer).Equals(rate) || !DecayOf(x.Optimizer).Equals(decay)))
                throw new NotSupportedException("Matrix networks need one optimizer type, learning rate and weight decay for the weights and one for the biases of a layer");
            if (synapses.Any(x => !LookaheadOf(x.Optimizer).Equals(LookaheadOf(synapses[0].Optimizer))))
                throw new NotSupportedException("Matrix networks need the same Lookahead settings for the weights and for the biases of a layer");

            return (type, rate, decay);
        }

        private static void CopyLookahead(IOptimizer from, ArrayOptimizer to)
        {
            (int steps, float alpha) = LookaheadOf(from);
            if (steps == 0) return;

            to.LookaheadSteps = steps;
            to.LookaheadAlpha = alpha;
        }

        private static (int Steps, float Alpha) LookaheadOf(IOptimizer optimizer) =>
            optimizer is LearningRateOptimizer withLookahead && withLookahead.LookaheadSteps > 0 ? (withLookahead.LookaheadSteps, withLookahead.LookaheadAlpha) : (0, 0);

        private static float DecayOf(IOptimizer optimizer) => optimizer is LearningRateOptimizer withDecay ? withDecay.WeightDecay : 0;

        private static float RateOf(IOptimizer optimizer) => optimizer is LearningRateOptimizer withRate ? withRate.LearningRate : 0;

        /// <summary>
        /// Gradients of one weight row, kept between samples
        /// </summary>
        [NonSerialized]
        private Quad[] rowGradientBuffer;

        /// <param name="training">Whether dropout drops values</param>
        public Quad[] Propagate(Quad[] input, bool training = false)
        {
            // row by row: every sum still adds its products in input order, then the bias, as a neuron does
            var pre = new Quad[Outputs];
            var values = new Quad[Outputs];
            for (int i = 0; i < Inputs; i++)
            {
                VectorMath.Axpy(input[i], Weights.AsSpan(i * Outputs, Outputs), pre);
            }

            Lora?.Add(input, pre);
            for (int j = 0; j < Outputs; j++)
            {
                Quad sum = pre[j];
                if (Bias != null) sum += Bias[j];

                pre[j] = sum;
                Quad value = sum;
                values[j] = Activate ? function.Activation(ref value) : sum;
            }

            PreActivations = pre;
            Values = Dropout == null ? values : Dropout.Apply(values, training);
            return Values;
        }

        /// <summary>
        /// Takes the gradient of the loss with respect to the layer's values, updates the weights and returns the
        /// gradient with respect to the inputs, computed with the weights before the update
        /// </summary>
        public Quad[] Backpropagate(Quad[] valueGradient, Quad[] input)
        {
            if (Dropout != null) valueGradient = Dropout.Backpropagate(valueGradient);

            var delta = new Quad[Outputs];
            for (int j = 0; j < Outputs; j++)
            {
                delta[j] = Activate ? valueGradient[j] * function.Derivative(PreActivations[j]) : valueGradient[j];
            }

            var inputGradient = new Quad[Inputs];
            Quad[] rowGradient = rowGradientBuffer ??= new Quad[Outputs];
            // a frozen matrix needs no gradient of its own
            bool trainWeights = !WeightOptimizer.Frozen;
            for (int i = 0; i < Inputs; i++)
            {
                Quad sum = 0;
                int row = i * Outputs;
                for (int j = 0; j < Outputs; j++)
                {
                    sum += delta[j] * Weights[row + j];
                }

                inputGradient[i] = sum;

                // the row's gradients delta[j] · input[i], then one optimizer step over the whole row
                if (!trainWeights) continue;
                VectorMath.Scale(input[i], delta, rowGradient);
                WeightOptimizer.Step(Weights.AsSpan(row, Outputs), rowGradient, row);
            }

            WeightOptimizer.Advance();
            Lora?.Backpropagate(delta, inputGradient);

            if (Bias != null)
            {
                BiasOptimizer.Step(Bias, delta, 0);
                BiasOptimizer.Advance();
            }

            return inputGradient;
        }
    }
}
