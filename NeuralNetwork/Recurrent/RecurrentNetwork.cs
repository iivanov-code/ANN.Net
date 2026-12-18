using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using static ANN.Net.Recurrent.RecurrentMath;

namespace ANN.Net.Recurrent
{
    /// <summary>
    /// Stack of recurrent layers with a linear output at every step: y(t) = W h(t) + b of the last layer, through a
    /// soft-max when <see cref="RecurrentNetworkSettings.OutputApplySoftMax"/> is set. A sequence trains through all of
    /// its steps (backpropagation through time); the gradient of all weights is collected for the whole sequence,
    /// clipped, and applied once. A layer that reads backwards runs on the reversed sequence; in a bidirectional
    /// network every level has a forward and a backward layer, and h(t) is their two hidden vectors of step t, one
    /// after the other
    /// </summary>
    internal sealed partial class RecurrentNetwork : IRecurrentNetwork, IIncrementalDecoder
    {
        /// <summary>
        /// Name of layer <paramref name="index"/>: its level, and with two directions the direction, such as "1.backward"
        /// </summary>
        private static string LayerName(int index, int directions, bool backward)
        {
            string level = (index / directions).ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (directions == 1) return backward ? level + ".backward" : level;
            return level + (index % directions == 0 ? ".forward" : ".backward");
        }

        /// <summary>
        /// Every trainable tensor: "layers.i" (with ".forward" and ".backward" for the two directions of a level),
        /// "attention" and "head.weights", "head.biases"
        /// </summary>
        IReadOnlyList<INetworkTensor> IFreezableNetwork.Tensors => FineTuning.NetworkTensor.From(EnumerateTensors());

        private const double LogEpsilon = 1e-7;

        private readonly RecurrentNetworkSettings settings;
        private readonly RecurrentLayer[] layers;
        private readonly bool forward;
        private readonly bool backward;
        private readonly int directions;
        private readonly RecurrentAttention attention;
        private readonly RecurrentTensor outputWeights;
        private readonly RecurrentTensor outputBiases;
        private readonly RecurrentTensor[] tensors;
        private float[] topHidden = Array.Empty<float>();
        private int steps;
        private float[][] state;
        private RecurrentAttention.History history;
        private BatchTrainer<RecurrentNetwork> trainer;

        public RecurrentNetwork(RecurrentNetworkSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            Validate(settings);

            this.settings = settings;
            (forward, backward, directions) = Directions(settings);
            Optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);

            // the layers of every level: the forward one, then the backward one
            layers = new RecurrentLayer[settings.LayersCount * directions];
            for (int l = 0; l < layers.Length; l++)
            {
                int inputs = l < directions ? settings.InputDimension : Width;
                layers[l] = CreateLayer(settings, inputs, Optimizers);
                layers[l].Initialize(settings.InitializationType);
            }

            if (settings.Attention != RecurrentAttentionType.None)
            {
                attention = new RecurrentAttention(settings.Attention, Width, settings.AttentionDimension == 0 ? Width : settings.AttentionDimension, causal: !backward,
                                                   settings.OptimizerType, settings.InitializationType, Optimizers);
            }

            outputWeights = new RecurrentTensor(Width * settings.OutputDimension, settings.OptimizerType, Optimizers, quantizationChannels: settings.OutputDimension);
            outputBiases = new RecurrentTensor(settings.OutputDimension, settings.OptimizerType, Optimizers);
            Span<float> weights = outputWeights.Weights;
            for (int i = 0; i < weights.Length; i++)
            {
                weights[i] = TransformerUtils.InitialWeight(settings.InitializationType, Width, settings.OutputDimension);
            }

            tensors = Collect();
        }

        private RecurrentNetwork(RecurrentNetwork master, ReplicaContext context)
        {
            settings = master.settings;
            (forward, backward, directions) = (master.forward, master.backward, master.directions);
            Optimizers = new List<LearningRateOptimizer>();
            layers = context.Named("layers", () => master.layers.Select((x, l) => context.Named(LayerName(l, master.directions, master.backward),
                                                                                                          () => x.Replicate(context))).ToArray());
            attention = context.Named("attention", () => master.attention?.Replicate(context));
            outputWeights = context.Named("head", () => master.outputWeights.Replicate(context, "weights"));
            outputBiases = context.Named("head", () => master.outputBiases.Replicate(context, "biases"));
            tensors = Collect();
        }

        public NeuronType CellType => settings.CellType;

        /// <summary>
        /// Whether the GRU layers apply the reset gate after the recurrent weights; see <see cref="RecurrentNetworkSettings.GruResetAfter"/>
        /// </summary>
        internal bool GruResetAfter => settings.GruResetAfter;

        public int HiddenDimension => settings.HiddenDimension;

        public int LayersCount => settings.LayersCount;

        public RecurrentDirection Direction => settings.Direction;

        /// <summary>
        /// Values per step that a level passes on: the hidden vectors of its directions
        /// </summary>
        private int Width => settings.HiddenDimension * directions;

        public long ParameterCount => tensors.Sum(x => (long)x.Length);

        public Quad[][] Values { get; private set; }

        public Quad[][] Errors { get; private set; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public int InputDimension => settings.InputDimension;

        public int OutputDimension => settings.OutputDimension;

        /// <summary>
        /// A recurrent network takes sequences of any length
        /// </summary>
        public int MaxSequenceLength => int.MaxValue;

        public bool OutputApplySoftMax => settings.OutputApplySoftMax;

        internal IReadOnlyList<RecurrentLayer> Layers => layers;

        internal RecurrentTensor OutputWeights => outputWeights;

        internal RecurrentAttention Attention => attention;

        internal RecurrentTensor OutputBiases => outputBiases;

        internal IReadOnlyList<RecurrentTensor> Tensors => tensors;

        internal RecurrentNetworkSettings Settings => settings;

        /// <summary>
        /// Every trainable tensor, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new RecurrentNetwork(this, context);
            return context;
        }

        public Quad[][] Propagate(Quad[][] sequence)
        {
            ArgumentNullException.ThrowIfNull(sequence);
            if (sequence.Length < 1) throw new ArgumentException("Sequence must not be empty", nameof(sequence));

            int inputs = settings.InputDimension;
            var flat = new float[sequence.Length * inputs];
            for (int t = 0; t < sequence.Length; t++)
            {
                Quad[] vector = sequence[t] ?? throw new ArgumentException($"Step {t} of the sequence is null", nameof(sequence));
                if (vector.Length != inputs) throw new ArgumentException($"Expected vectors of size {inputs} but found {vector.Length}", nameof(sequence));
                for (int i = 0; i < inputs; i++) flat[(t * inputs) + i] = vector[i];
            }

            steps = sequence.Length;
            ReadOnlySpan<float> hidden = flat;
            for (int level = 0; level < settings.LayersCount; level++) hidden = PropagateLevel(level, hidden, level == 0 ? inputs : Width);

            if (attention != null) hidden = attention.Propagate(hidden, steps);
            if (topHidden.Length < hidden.Length) topHidden = new float[hidden.Length];
            hidden.CopyTo(topHidden);

            var outputs = new Quad[steps][];
            for (int t = 0; t < steps; t++)
            {
                outputs[t] = Output(hidden.Slice(t * Width, Width));
            }

            Values = outputs;
            return outputs;
        }

        public Quad Backpropagate(Quad[][] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            if (Values == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (targets.Length != Values.Length)
                throw new ArgumentException("Targets sequence length differs from the propagated sequence length", nameof(targets));

            Quad total = 0;
            var errors = new Quad[steps][];
            for (int t = 0; t < steps; t++)
            {
                errors[t] = new Quad[settings.OutputDimension];
                if (targets[t] == null) continue;
                if (targets[t].Length != settings.OutputDimension)
                    throw new ArgumentException($"Expected targets of size {settings.OutputDimension} but found {targets[t].Length}", nameof(targets));

                for (int i = 0; i < settings.OutputDimension; i++)
                {
                    Quad predicted = Values[t][i], target = targets[t][i];

                    // (predicted - target) is the gradient of both the squared error of a linear output and the cross
                    // entropy of a soft-max output
                    errors[t][i] = predicted - target;
                    total += Loss(target, predicted);
                }
            }

            Errors = errors;
            Train(errors);
            return total;
        }

        /// <summary>
        /// One step of mini-batch gradient descent on several threads; see <see cref="ISequenceNetwork.TrainBatch"/>.
        /// Every sequence is clipped on its own before the gradients are averaged
        /// </summary>
        public Quad TrainBatch(IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(sequences);
            ArgumentNullException.ThrowIfNull(targets);
            if (sequences.Count != targets.Count) throw new ArgumentException("Every sequence needs targets", nameof(targets));

            trainer ??= new BatchTrainer<RecurrentNetwork>(context => new RecurrentNetwork(this, context));
            return trainer.Train(sequences.Count, options, (replica, i) =>
            {
                replica.Propagate(sequences[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        public Quad[] Step(Quad[] input)
        {
            ArgumentNullException.ThrowIfNull(input);
            if (backward) throw new NotSupportedException("A network that reads sequences backwards needs the whole sequence; use Propagate");
            if (input.Length != settings.InputDimension)
                throw new ArgumentException($"Expected {settings.InputDimension} inputs but found {input.Length}", nameof(input));

            state ??= NewState();
            history ??= new RecurrentAttention.History();
            return Step(input, state, history);
        }

        /// <summary>
        /// True when the network reads forward; see <see cref="IIncrementalDecoder"/>
        /// </summary>
        public bool CanDecodeIncrementally => !backward;

        /// <summary>
        /// Decodes one position at a time with a state of its own, which <see cref="Step(Quad[])"/> does not share
        /// </summary>
        public IDecodingSession BeginDecoding()
        {
            if (backward) throw new InvalidOperationException("A network that reads sequences backwards cannot decode one position at a time");

            float[][] states = NewState();
            var seen = new RecurrentAttention.History();
            return new Transformers.DecodingSession(MaxSequenceLength, settings.InputDimension, (input, _) => Step(input, states, seen));
        }

        private float[][] NewState() => layers.Select(x => new float[x.StateSize]).ToArray();

        /// <summary>
        /// One step from <paramref name="states"/>, which it replaces with the next ones
        /// </summary>
        private Quad[] Step(Quad[] input, float[][] states, RecurrentAttention.History seen)
        {
            ReadOnlySpan<float> x = input.Select(v => (float)v).ToArray();
            for (int l = 0; l < layers.Length; l++)
            {
                RecurrentLayer layer = layers[l];
                var next = new float[layer.StateSize];
                layer.Step(x, states[l], next, new float[layer.ScratchSize]);
                states[l] = next;
                x = next.AsSpan(0, layer.HiddenSize);
            }

            if (attention != null) x = attention.Step(x, seen);
            return Output(x);
        }

        public void ResetState()
        {
            state = null;
            history = null;
        }

        private Quad[] Output(ReadOnlySpan<float> hidden)
        {
            Quad[] output = Logits(hidden);
            if (settings.OutputApplySoftMax) TransformerUtils.SoftMax(output);
            return output;
        }

        /// <summary>
        /// The output of one step before the soft-max: W h + b
        /// </summary>
        private Quad[] Logits(ReadOnlySpan<float> hidden)
        {
            int outputs = settings.OutputDimension;
            var sums = new float[outputs];
            outputBiases.Weights.CopyTo(sums);
            Affine(hidden, outputWeights.Weights, 0, outputs, 0, sums);

            var output = new Quad[outputs];
            for (int i = 0; i < outputs; i++) output[i] = sums[i];
            return output;
        }

        /// <summary>
        /// Back through the output and every layer with the gradient of every output vector; then the collected
        /// gradient is clipped and applied
        /// </summary>
        private void Train(Quad[][] errors)
        {
            int hiddenSize = Width, outputs = settings.OutputDimension;
            var hiddenGradients = new float[steps * hiddenSize];
            var deltas = new float[outputs];
            for (int t = 0; t < steps; t++)
            {
                for (int i = 0; i < outputs; i++) deltas[i] = errors[t][i];
                Axpy(1, deltas, outputBiases.Gradients);
                AffineBackward(topHidden.AsSpan(t * hiddenSize, hiddenSize), outputWeights.Weights, outputWeights.Gradients, 0, outputs, 0,
                               deltas, hiddenGradients.AsSpan(t * hiddenSize, hiddenSize));
            }

            float[] gradients = attention == null ? hiddenGradients : attention.Backpropagate(hiddenGradients);
            for (int level = settings.LayersCount - 1; level >= 0; level--)
            {
                gradients = BackpropagateLevel(level, gradients, level == 0 ? settings.InputDimension : Width);
            }

            if (settings.GradientClipping > 0)
            {
                double norm = Math.Sqrt(tensors.Sum(x => x.SquaredGradientNorm()));
                if (norm > settings.GradientClipping)
                {
                    float factor = (float)(settings.GradientClipping / norm);
                    foreach (RecurrentTensor tensor in tensors) tensor.ScaleGradients(factor);
                }
            }

            foreach (RecurrentTensor tensor in tensors) tensor.Apply();
        }

        /// <summary>
        /// The hidden vectors of all steps of one level: those of a single forward layer as it gives them, otherwise
        /// the forward and the backward vector of every step one after the other
        /// </summary>
        private ReadOnlySpan<float> PropagateLevel(int level, ReadOnlySpan<float> input, int inputWidth)
        {
            if (!backward) return layers[level].Propagate(input, steps);

            int hidden = settings.HiddenDimension, width = Width, direction = 0;
            var output = new float[steps * width];
            if (forward)
            {
                ReadOnlySpan<float> states = layers[level * directions].Propagate(input, steps);
                for (int t = 0; t < steps; t++) states.Slice(t * hidden, hidden).CopyTo(output.AsSpan(t * width, hidden));
                direction = 1;
            }

            ReadOnlySpan<float> reversed = layers[(level * directions) + direction].Propagate(Reverse(input, inputWidth), steps);
            for (int t = 0; t < steps; t++)
            {
                reversed.Slice((steps - 1 - t) * hidden, hidden).CopyTo(output.AsSpan((t * width) + (direction * hidden), hidden));
            }

            return output;
        }

        /// <summary>
        /// Back through one level with the gradient of its hidden vectors; returns the gradient of its inputs
        /// </summary>
        private float[] BackpropagateLevel(int level, float[] gradients, int inputWidth)
        {
            if (!backward) return layers[level].Backpropagate(gradients);

            int hidden = settings.HiddenDimension, width = Width, direction = 0;
            var inputGradients = new float[steps * inputWidth];
            var part = new float[steps * hidden];
            if (forward)
            {
                for (int t = 0; t < steps; t++) gradients.AsSpan(t * width, hidden).CopyTo(part.AsSpan(t * hidden, hidden));
                layers[level * directions].Backpropagate(part).CopyTo(inputGradients, 0);
                direction = 1;
            }

            // the backward layer saw step t at position steps - 1 - t
            for (int t = 0; t < steps; t++)
            {
                gradients.AsSpan((t * width) + (direction * hidden), hidden).CopyTo(part.AsSpan((steps - 1 - t) * hidden, hidden));
            }

            float[] reversed = layers[(level * directions) + direction].Backpropagate(part);
            for (int t = 0; t < steps; t++)
            {
                Axpy(1, reversed.AsSpan((steps - 1 - t) * inputWidth, inputWidth), inputGradients.AsSpan(t * inputWidth, inputWidth));
            }

            return inputGradients;
        }

        private float[] Reverse(ReadOnlySpan<float> sequence, int width)
        {
            var reversed = new float[steps * width];
            for (int t = 0; t < steps; t++) sequence.Slice(t * width, width).CopyTo(reversed.AsSpan((steps - 1 - t) * width, width));
            return reversed;
        }

        private static (bool Forward, bool Backward, int Directions) Directions(RecurrentNetworkSettings settings)
        {
            bool forward = (settings.Direction & RecurrentDirection.Forward) != 0, backward = (settings.Direction & RecurrentDirection.Backward) != 0;
            return (forward, backward, (forward ? 1 : 0) + (backward ? 1 : 0));
        }

        private Quad Loss(Quad target, Quad predicted)
        {
            if (settings.OutputApplySoftMax) return (Quad)(-target * Math.Log(Math.Max(predicted, LogEpsilon)));

            Quad difference = predicted - target;
            return difference * difference / 2;
        }

        private RecurrentTensor[] Collect() =>
            layers.SelectMany(x => x.Tensors).Concat(attention?.Tensors ?? Enumerable.Empty<RecurrentTensor>()).Append(outputWeights).Append(outputBiases).ToArray();

        private static RecurrentLayer CreateLayer(RecurrentNetworkSettings settings, int inputs, ICollection<LearningRateOptimizer> optimizers)
        {
            return settings.CellType switch
            {
                NeuronType.LSTM => new LstmLayer(inputs, settings.HiddenDimension, false, settings.ForgetGateBias, settings.OptimizerType, optimizers),
                NeuronType.LSTMPeepHole => new LstmLayer(inputs, settings.HiddenDimension, true, settings.ForgetGateBias, settings.OptimizerType, optimizers),
                NeuronType.GRU => new GruLayer(inputs, settings.HiddenDimension, settings.ForgetGateBias, settings.GruResetAfter, settings.OptimizerType, optimizers),
                NeuronType.RNN => new SimpleRecurrentLayer(inputs, settings.HiddenDimension, settings.OptimizerType, optimizers),
                _ => throw new ArgumentException($"{settings.CellType} is not a recurrent cell", nameof(settings)),
            };
        }

        private static void Validate(RecurrentNetworkSettings settings)
        {
            if (settings.InputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.InputDimension));
            if (settings.HiddenDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.HiddenDimension));
            if (settings.OutputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.OutputDimension));
            if (settings.LayersCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.LayersCount));
            if (!(settings.GradientClipping >= 0) || float.IsInfinity(settings.GradientClipping))
                throw new ArgumentException("Must be 0 or a positive number", nameof(settings.GradientClipping));
            if (!float.IsFinite(settings.ForgetGateBias)) throw new ArgumentException("Must be a finite number", nameof(settings.ForgetGateBias));
            if (!Enum.IsDefined(settings.Attention)) throw new ArgumentException("Invalid value", nameof(settings.Attention));
            if (settings.GruResetAfter && settings.CellType != NeuronType.GRU)
                throw new ArgumentException($"Only GRU cells apply the reset gate after the recurrent weights, not {settings.CellType}", nameof(settings.GruResetAfter));
            if (settings.Direction is not (RecurrentDirection.Forward or RecurrentDirection.Backward or RecurrentDirection.Both))
                throw new ArgumentException("Must be Forward, Backward or Both", nameof(settings.Direction));
        }
    }
}
