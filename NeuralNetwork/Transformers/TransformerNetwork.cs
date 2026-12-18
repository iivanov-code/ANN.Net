using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using System.Linq;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Encoder-only transformer: input projection + positional encoding,
    /// a stack of <see cref="TransformerEncoderBlock"/>s, a final normalization and an output projection
    /// </summary>
    [Serializable]
    internal sealed partial class TransformerNetwork : IMaskedSequenceNetwork, ITrainingMode, IIncrementalDecoder
    {
        private const double LOG_EPSILON = 1e-7;

        private readonly TransformerSettings settings;
        private readonly LinearProjection inputProjection;
        private readonly Quad[][] positionalEncodings;
        private readonly List<TransformerEncoderBlock> blocks;
        private readonly INormalization outputNormalization;
        private readonly LinearProjection outputProjection;
        private readonly Convolutional.NetworkMode mode;

        public TransformerNetwork(TransformerSettings settings)
        {
            if (settings == null) throw new ArgumentNullException(nameof(settings));
            Validate(settings);

            this.settings = settings;
            this.mode = new Convolutional.NetworkMode();
            this.Optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);

            this.inputProjection = new LinearProjection(settings.InputDimension,
                                                        settings.ModelDimension,
                                                        settings.OptimizerType,
                                                        settings.InitializationType,
                                                        this.Optimizers);

            this.positionalEncodings = PositionalEncoding.Build(settings.MaxSequenceLength, settings.ModelDimension);

            this.blocks = new List<TransformerEncoderBlock>(settings.LayersCount);
            for (int i = 0; i < settings.LayersCount; i++)
            {
                this.blocks.Add(new TransformerEncoderBlock(settings.ModelDimension,
                                                            settings.HeadsCount,
                                                            settings.FeedForwardDimension,
                                                            settings.UseCausalMask,
                                                            settings.FeedForwardActivationType,
                                                            settings.FeedForwardType,
                                                            settings.OptimizerType,
                                                            settings.InitializationType,
                                                            this.Optimizers,
                                                            settings.ExpertsCount,
                                                            settings.ExpertsPerToken,
                                                            settings.LoadBalancingWeight,
                                                            settings.Dropout,
                                                            this.mode,
                                                            settings.Attention,
                                                            settings.Normalization,
                                                            i));
            }

            this.outputNormalization = Normalization.Create(settings.Normalization, settings.ModelDimension, settings.OptimizerType, this.Optimizers);

            this.outputProjection = new LinearProjection(settings.ModelDimension,
                                                         settings.OutputDimension,
                                                         settings.OptimizerType,
                                                         settings.InitializationType,
                                                         this.Optimizers);
        }

        private TransformerNetwork(TransformerNetwork master, ReplicaContext context)
        {
            this.settings = master.settings;
            this.mode = master.mode;
            this.Optimizers = new List<LearningRateOptimizer>();
            this.inputProjection = context.Named("embedding", () => master.inputProjection.Replicate(context));
            this.positionalEncodings = master.positionalEncodings;
            this.blocks = context.Named("blocks", () => master.blocks.Select((x, i) => context.Named(i.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                                                                                    () => x.Replicate(context))).ToList());
            this.outputNormalization = context.Named("finalNorm", () => master.outputNormalization.Replicate(context));
            this.outputProjection = context.Named("head", () => master.outputProjection.Replicate(context));
        }

        private BatchTrainer<TransformerNetwork> trainer;

        /// <summary>
        /// One step of mini-batch gradient descent on several threads; see <see cref="ISequenceNetwork.TrainBatch"/>
        /// </summary>
        public Quad TrainBatch(IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets, BatchOptions options = null)
        {
            if (sequences == null) throw new ArgumentNullException(nameof(sequences));
            if (targets == null) throw new ArgumentNullException(nameof(targets));
            if (sequences.Count != targets.Count) throw new ArgumentException("Every sequence needs targets", nameof(targets));

            this.trainer ??= new BatchTrainer<TransformerNetwork>(context => new TransformerNetwork(this, context));
            return this.trainer.Train(sequences.Count, options, (replica, i) =>
            {
                replica.Propagate(sequences[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        /// <summary>
        /// <see cref="TrainBatch(IReadOnlyList{Quad[][]}, IReadOnlyList{Quad[][]}, BatchOptions)"/> with a mask per sequence,
        /// such as the padding or prefix of each; a null mask uses the settings
        /// </summary>
        public Quad TrainBatch(IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets, IReadOnlyList<AttentionMask> masks, BatchOptions options = null)
        {
            if (sequences == null) throw new ArgumentNullException(nameof(sequences));
            if (targets == null) throw new ArgumentNullException(nameof(targets));
            if (masks == null) throw new ArgumentNullException(nameof(masks));
            if (sequences.Count != targets.Count || sequences.Count != masks.Count) throw new ArgumentException("Every sequence needs targets and a mask", nameof(masks));

            this.trainer ??= new BatchTrainer<TransformerNetwork>(context => new TransformerNetwork(this, context));
            return this.trainer.Train(sequences.Count, options, (replica, i) =>
            {
                replica.Propagate(sequences[i], masks[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        internal TransformerSettings Settings => this.settings;

        /// <summary>
        /// Every trainable tensor and dropout, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new TransformerNetwork(this, context);
            return context;
        }

        /// <summary>
        /// Training mode (the default): dropout drops values. Set to false for inference
        /// </summary>
        public bool Training
        {
            get => this.mode.Training;
            set => this.mode.Training = value;
        }

        internal LinearProjection InputProjection => this.inputProjection;

        internal IReadOnlyList<TransformerEncoderBlock> Blocks => this.blocks;

        internal INormalization OutputNormalization => this.outputNormalization;

        internal LinearProjection OutputProjection => this.outputProjection;

        public Quad[][] Values { get; private set; }

        public Quad[][] Errors { get; private set; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public int InputDimension => this.settings.InputDimension;

        public int OutputDimension => this.settings.OutputDimension;

        public int MaxSequenceLength => this.settings.MaxSequenceLength;

        public bool OutputApplySoftMax => this.settings.OutputApplySoftMax;

        public Quad[][] Propagate(Quad[][] sequence) => this.Propagate(sequence, null);

        /// <summary>
        /// Propagation in which <paramref name="mask"/>, when given, replaces the causal setting in every block
        /// </summary>
        public Quad[][] Propagate(Quad[][] sequence, AttentionMask mask)
        {
            if (sequence == null) throw new ArgumentNullException(nameof(sequence));
            if (sequence.Length < 1) throw new ArgumentException("Sequence must not be empty", nameof(sequence));
            if (sequence.Length > this.settings.MaxSequenceLength)
                throw new ArgumentException($"Sequence is longer than the maximum of {this.settings.MaxSequenceLength}", nameof(sequence));

            Quad[][] hidden = this.Embed(sequence, 0);
            foreach (TransformerEncoderBlock block in this.blocks)
            {
                hidden = block.Propagate(hidden, mask);
            }

            Quad[][] outputs = this.Output(hidden);
            this.Values = outputs;
            return outputs;
        }

        /// <summary>
        /// True with a causal mask; see <see cref="IIncrementalDecoder"/>
        /// </summary>
        public bool CanDecodeIncrementally => this.settings.UseCausalMask;

        /// <summary>
        /// Decodes one position at a time with a key-value cache in every block
        /// </summary>
        public IDecodingSession BeginDecoding()
        {
            if (!this.CanDecodeIncrementally)
                throw new InvalidOperationException("Only a transformer with a causal mask can decode one position at a time");

            AttentionCache[] caches = this.blocks.Select(_ => new AttentionCache()).ToArray();
            return new DecodingSession(this.settings.MaxSequenceLength, this.settings.InputDimension, (input, position) =>
            {
                Quad[] hidden = this.Embed(new[] { input }, position)[0];
                for (int b = 0; b < this.blocks.Count; b++)
                {
                    hidden = this.blocks[b].Step(hidden, caches[b]);
                }

                return this.Output(new[] { hidden })[0];
            });
        }

        /// <summary>
        /// Propagates <paramref name="prompt"/> at once under <paramref name="promptMask"/> (such as a prefix the prompt
        /// sees in both directions) and goes on one position at a time from there; the generated positions attend to
        /// every earlier one, within the window and sparse pattern of the settings
        /// </summary>
        public IDecodingSession BeginDecoding(Quad[][] prompt, AttentionMask promptMask, out Quad[][] promptOutputs)
        {
            if (prompt == null) throw new ArgumentNullException(nameof(prompt));

            bool training = this.mode.Training;
            this.mode.Training = false;
            try
            {
                promptOutputs = this.Propagate(prompt, promptMask);
            }
            finally
            {
                this.mode.Training = training;
            }

            AttentionCache[] caches = this.blocks.Select(x => x.Attention.CacheFromLast()).ToArray();
            return new DecodingSession(this.settings.MaxSequenceLength, this.settings.InputDimension, (input, position) =>
            {
                Quad[] hidden = this.Embed(new[] { input }, position)[0];
                for (int b = 0; b < this.blocks.Count; b++)
                {
                    hidden = this.blocks[b].Step(hidden, caches[b]);
                }

                return this.Output(new[] { hidden })[0];
            }, prompt.Length);
        }

        /// <summary>
        /// Input projection plus the positional encodings from <paramref name="start"/> on
        /// </summary>
        private Quad[][] Embed(Quad[][] sequence, int start)
        {
            Quad[][] hidden = this.inputProjection.Propagate(sequence);
            if (!UsesSinusoidalPositions(this.settings.Attention)) return hidden;

            for (int t = 0; t < hidden.Length; t++)
            {
                for (int i = 0; i < hidden[t].Length; i++)
                {
                    hidden[t][i] += this.positionalEncodings[start + t][i];
                }
            }

            return hidden;
        }

        private Quad[][] Output(Quad[][] hidden)
        {
            Quad[][] outputs = this.outputProjection.Propagate(this.outputNormalization.Propagate(hidden));
            if (this.keepLogits) this.logits = outputs.Select(x => (Quad[])x.Clone()).ToArray();
            if (this.settings.OutputApplySoftMax)
            {
                for (int t = 0; t < outputs.Length; t++)
                {
                    TransformerUtils.SoftMax(outputs[t]);
                }
            }

            return outputs;
        }

        public Quad Backpropagate(Quad[][] targets)
        {
            if (targets == null) throw new ArgumentNullException(nameof(targets));
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (targets.Length != this.Values.Length)
                throw new ArgumentException("Targets sequence length differs from the propagated sequence length", nameof(targets));

            Quad totalError = 0;
            Quad[][] errors = new Quad[targets.Length][];

            for (int t = 0; t < targets.Length; t++)
            {
                if (targets[t].Length != this.settings.OutputDimension)
                    throw new ArgumentException($"Expected targets of size {this.settings.OutputDimension} but found {targets[t].Length}", nameof(targets));
            }

            targets = SmoothLabels(targets, this.settings.LabelSmoothing, this.settings.OutputApplySoftMax);
            for (int t = 0; t < targets.Length; t++)
            {
                errors[t] = new Quad[targets[t].Length];
                for (int i = 0; i < targets[t].Length; i++)
                {
                    Quad predicted = this.Values[t][i];
                    Quad target = targets[t][i];

                    // (predicted - target) is the gradient of both the squared error
                    // on a linear output and the cross entropy on a soft-max output
                    errors[t][i] = predicted - target;
                    totalError += this.CalculateLoss(target, predicted);
                }
            }

            this.Errors = errors;
            this.BackpropagateLayers(errors);
            return totalError;
        }

        /// <summary>
        /// Takes the gradient of the loss with respect to the outputs of the last propagation (through the soft-max of a
        /// soft-max network), updates the weights and returns the gradient with respect to the input vectors
        /// </summary>
        internal Quad[][] BackpropagateGradient(Quad[][] outputGradients)
        {
            if (outputGradients == null) throw new ArgumentNullException(nameof(outputGradients));
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");
            if (outputGradients.Length != this.Values.Length)
                throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(outputGradients));

            Quad[][] errors = new Quad[outputGradients.Length][];
            for (int t = 0; t < errors.Length; t++)
            {
                Utils.GradientUtils.CheckLength(outputGradients[t], this.settings.OutputDimension, nameof(outputGradients));
                errors[t] = this.settings.OutputApplySoftMax
                    ? Utils.GradientUtils.ThroughSoftMax(outputGradients[t], this.Values[t])
                    : (Quad[])outputGradients[t].Clone();
            }

            this.Errors = errors;
            return this.BackpropagateLayers(errors);
        }

        private Quad[][] BackpropagateLayers(Quad[][] errors)
        {
            Quad[][] gradients = this.outputProjection.Backpropagate(errors);
            gradients = this.outputNormalization.Backpropagate(gradients);

            for (int i = this.blocks.Count - 1; i >= 0; i--)
            {
                gradients = this.blocks[i].Backpropagate(gradients);
            }

            // positional encodings are fixed and add their gradient unchanged; only the input projection learns
            return this.inputProjection.Backpropagate(gradients);
        }

        private Quad CalculateLoss(Quad target, Quad predicted)
        {
            if (this.settings.OutputApplySoftMax)
            {
                return (Quad)(-target * Math.Log(Math.Max(predicted, LOG_EPSILON)));
            }

            Quad difference = predicted - target;
            return difference * difference / 2;
        }

        /// <summary>
        /// Whether sinusoidal encodings are added to the inputs; the other position methods work inside the attention
        /// </summary>
        internal static bool UsesSinusoidalPositions(AttentionSettings attention) =>
            attention == null || attention.PositionEncoding == Abstractions.Enums.PositionEncodingType.Sinusoidal;

        /// <summary>
        /// Soft-max targets moved towards the uniform distribution: (1 - ε) t + ε / K. Other outputs stay
        /// </summary>
        internal static Quad[][] SmoothLabels(Quad[][] targets, float smoothing, bool softMax)
        {
            if (smoothing == 0 || !softMax) return targets;

            var smoothed = new Quad[targets.Length][];
            for (int t = 0; t < targets.Length; t++)
            {
                smoothed[t] = new Quad[targets[t].Length];
                for (int i = 0; i < targets[t].Length; i++)
                {
                    smoothed[t][i] = ((1 - smoothing) * targets[t][i]) + (smoothing / targets[t].Length);
                }
            }

            return smoothed;
        }

        internal static void ValidateModern(int modelDimension, int headsCount, AttentionSettings attention, Abstractions.Enums.NormalizationType normalization,
                                            float labelSmoothing, Abstractions.Enums.FeedForwardType feedForwardType)
        {
            AttentionLayout.Validate(modelDimension, headsCount, attention);
            if (!Enum.IsDefined(normalization)) throw new ArgumentException("Invalid value", nameof(normalization));
            if (!Enum.IsDefined(feedForwardType)) throw new ArgumentException("Invalid value", nameof(feedForwardType));
            if (!(labelSmoothing >= 0 && labelSmoothing < 1)) throw new ArgumentException("Must be in [0, 1)", nameof(labelSmoothing));
        }

        private static void Validate(TransformerSettings settings)
        {
            if (settings.InputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.InputDimension));
            if (settings.ModelDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.ModelDimension));
            if (settings.HeadsCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.HeadsCount));
            if (settings.FeedForwardDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.FeedForwardDimension));
            if (settings.LayersCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.LayersCount));
            if (settings.OutputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.OutputDimension));
            if (settings.MaxSequenceLength < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.MaxSequenceLength));
            if (!(settings.Dropout >= 0 && settings.Dropout < 1)) throw new ArgumentException("Must be in [0, 1)", nameof(settings.Dropout));
            if (settings.ModelDimension % settings.HeadsCount != 0)
                throw new ArgumentException("Model dimension must be divisible by the heads count", nameof(settings.HeadsCount));
            ValidateModern(settings.ModelDimension, settings.HeadsCount, settings.Attention, settings.Normalization, settings.LabelSmoothing, settings.FeedForwardType);
            if (settings.FeedForwardType == Abstractions.Enums.FeedForwardType.MixtureOfExperts)
            {
                if (settings.ExpertsCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.ExpertsCount));
                if (settings.ExpertsPerToken < 1 || settings.ExpertsPerToken > settings.ExpertsCount)
                    throw new ArgumentException($"Must be between 1 and {settings.ExpertsCount}", nameof(settings.ExpertsPerToken));
                if (!float.IsFinite(settings.LoadBalancingWeight) || settings.LoadBalancingWeight < 0)
                    throw new ArgumentException("Must be finite and not negative", nameof(settings.LoadBalancingWeight));
            }
        }
    }
}
