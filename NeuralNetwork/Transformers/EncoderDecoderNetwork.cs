using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Encoder-decoder transformer: the source goes through an input projection, positional encodings, a stack of
    /// <see cref="TransformerEncoderBlock"/>s and a normalization (the memory); the decoder inputs through their own
    /// projection, positional encodings, a stack of <see cref="TransformerDecoderBlock"/>s that attend to the memory,
    /// a final normalization and an output projection
    /// </summary>
    [Serializable]
    internal sealed partial class EncoderDecoderNetwork : IEncoderDecoderNetwork, ITrainingMode
    {
        private const double LOG_EPSILON = 1e-7;

        private readonly EncoderDecoderSettings settings;
        private readonly LinearProjection sourceProjection;
        private readonly LinearProjection decoderInputProjection;
        private readonly Quad[][] positionalEncodings;
        private readonly List<TransformerEncoderBlock> encoderBlocks;
        private readonly INormalization memoryNormalization;
        private readonly List<TransformerDecoderBlock> decoderBlocks;
        private readonly INormalization outputNormalization;
        private readonly LinearProjection outputProjection;
        private readonly Convolutional.NetworkMode mode;

        private BatchTrainer<EncoderDecoderNetwork> trainer;

        public EncoderDecoderNetwork(EncoderDecoderSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            Validate(settings);

            this.settings = settings;
            this.mode = new Convolutional.NetworkMode();
            this.Optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);

            this.sourceProjection = new LinearProjection(settings.SourceDimension, settings.ModelDimension, settings.OptimizerType,
                                                         settings.InitializationType, this.Optimizers);
            this.decoderInputProjection = new LinearProjection(settings.DecoderInputDimension, settings.ModelDimension, settings.OptimizerType,
                                                               settings.InitializationType, this.Optimizers);
            this.positionalEncodings = PositionalEncoding.Build(Math.Max(settings.MaxSourceLength, settings.MaxTargetLength), settings.ModelDimension);

            this.encoderBlocks = new List<TransformerEncoderBlock>(settings.EncoderLayersCount);
            for (int i = 0; i < settings.EncoderLayersCount; i++)
            {
                this.encoderBlocks.Add(new TransformerEncoderBlock(settings.ModelDimension, settings.HeadsCount, settings.FeedForwardDimension, false,
                                                                   settings.FeedForwardActivationType, settings.FeedForwardType, settings.OptimizerType,
                                                                   settings.InitializationType, this.Optimizers, settings.ExpertsCount,
                                                                   settings.ExpertsPerToken, settings.LoadBalancingWeight, settings.Dropout, this.mode,
                                                                   settings.Attention, settings.Normalization, i));
            }

            this.memoryNormalization = Normalization.Create(settings.Normalization, settings.ModelDimension, settings.OptimizerType, this.Optimizers);

            this.decoderBlocks = new List<TransformerDecoderBlock>(settings.DecoderLayersCount);
            for (int i = 0; i < settings.DecoderLayersCount; i++)
            {
                this.decoderBlocks.Add(new TransformerDecoderBlock(settings.ModelDimension, settings.HeadsCount, settings.FeedForwardDimension,
                                                                   settings.FeedForwardActivationType, settings.FeedForwardType, settings.OptimizerType,
                                                                   settings.InitializationType, this.Optimizers, settings.ExpertsCount,
                                                                   settings.ExpertsPerToken, settings.LoadBalancingWeight, settings.Dropout, this.mode,
                                                                   settings.Attention, settings.Normalization, settings.EncoderLayersCount + i));
            }

            this.outputNormalization = Normalization.Create(settings.Normalization, settings.ModelDimension, settings.OptimizerType, this.Optimizers);
            this.outputProjection = new LinearProjection(settings.ModelDimension, settings.OutputDimension, settings.OptimizerType,
                                                         settings.InitializationType, this.Optimizers);
        }

        private EncoderDecoderNetwork(EncoderDecoderNetwork master, ReplicaContext context)
        {
            this.settings = master.settings;
            this.mode = master.mode;
            this.Optimizers = new List<LearningRateOptimizer>();
            this.sourceProjection = context.Named("encoder", () => context.Named("embedding", () => master.sourceProjection.Replicate(context)));
            this.decoderInputProjection = context.Named("decoder", () => context.Named("embedding", () => master.decoderInputProjection.Replicate(context)));
            this.positionalEncodings = master.positionalEncodings;
            this.encoderBlocks = context.Named("encoder", () => context.Named("blocks", () => master.encoderBlocks.Select((x, i) =>
                context.Named(i.ToString(System.Globalization.CultureInfo.InvariantCulture), () => x.Replicate(context))).ToList()));
            this.memoryNormalization = context.Named("encoder", () => context.Named("finalNorm", () => master.memoryNormalization.Replicate(context)));
            this.decoderBlocks = context.Named("decoder", () => context.Named("blocks", () => master.decoderBlocks.Select((x, i) =>
                context.Named(i.ToString(System.Globalization.CultureInfo.InvariantCulture), () => x.Replicate(context))).ToList()));
            this.outputNormalization = context.Named("finalNorm", () => master.outputNormalization.Replicate(context));
            this.outputProjection = context.Named("head", () => master.outputProjection.Replicate(context));
        }

        internal EncoderDecoderSettings Settings => this.settings;

        internal IReadOnlyList<TransformerDecoderBlock> DecoderBlocks => this.decoderBlocks;

        internal LinearProjection SourceProjection => this.sourceProjection;

        internal LinearProjection DecoderInputProjection => this.decoderInputProjection;

        internal IReadOnlyList<TransformerEncoderBlock> EncoderBlocks => this.encoderBlocks;

        internal INormalization MemoryNormalization => this.memoryNormalization;

        internal INormalization OutputNormalization => this.outputNormalization;

        internal LinearProjection OutputProjection => this.outputProjection;

        /// <summary>
        /// Every trainable tensor and dropout, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new EncoderDecoderNetwork(this, context);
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

        public Quad[][] Values { get; private set; }

        public Quad[][] Errors { get; private set; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public int SourceDimension => this.settings.SourceDimension;

        public int DecoderInputDimension => this.settings.DecoderInputDimension;

        public int OutputDimension => this.settings.OutputDimension;

        public int MaxSourceLength => this.settings.MaxSourceLength;

        public int MaxTargetLength => this.settings.MaxTargetLength;

        public bool OutputApplySoftMax => this.settings.OutputApplySoftMax;

        public Quad[][] Propagate(Quad[][] source, Quad[][] decoderInputs)
        {
            Quad[][] memory = this.Encode(source);

            CheckSequence(decoderInputs, this.settings.MaxTargetLength, nameof(decoderInputs));
            Quad[][] hidden = this.Embed(this.decoderInputProjection, decoderInputs, 0);
            foreach (TransformerDecoderBlock block in this.decoderBlocks)
            {
                hidden = block.Propagate(hidden, memory);
            }

            Quad[][] outputs = this.Output(hidden);
            this.Values = outputs;
            return outputs;
        }

        public Quad Backpropagate(Quad[][] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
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

            targets = TransformerNetwork.SmoothLabels(targets, this.settings.LabelSmoothing, this.settings.OutputApplySoftMax);
            for (int t = 0; t < targets.Length; t++)
            {
                errors[t] = new Quad[targets[t].Length];
                for (int i = 0; i < targets[t].Length; i++)
                {
                    Quad predicted = this.Values[t][i];
                    Quad target = targets[t][i];

                    // the gradient of both the squared error on a linear output and the cross entropy on a soft-max output
                    errors[t][i] = predicted - target;
                    totalError += this.settings.OutputApplySoftMax
                        ? (Quad)(-target * Math.Log(Math.Max(predicted, LOG_EPSILON)))
                        : (predicted - target) * (predicted - target) / 2;
                }
            }

            this.Errors = errors;
            this.BackpropagateLayers(errors, out _);
            return totalError;
        }

        /// <summary>
        /// Takes the gradient of the loss with respect to the outputs (before a soft-max), updates the weights and
        /// returns the gradient with respect to the decoder inputs, and <paramref name="sourceGradients"/> with respect to
        /// the source
        /// </summary>
        internal Quad[][] BackpropagateGradient(Quad[][] outputGradients, out Quad[][] sourceGradients)
        {
            ArgumentNullException.ThrowIfNull(outputGradients);
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            this.Errors = outputGradients;
            return this.BackpropagateLayers(outputGradients, out sourceGradients);
        }

        public Quad TrainBatch(IReadOnlyList<Quad[][]> sources,
                               IReadOnlyList<Quad[][]> decoderInputs,
                               IReadOnlyList<Quad[][]> targets,
                               BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(sources);
            ArgumentNullException.ThrowIfNull(decoderInputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (sources.Count != decoderInputs.Count || sources.Count != targets.Count)
                throw new ArgumentException("Every source needs decoder inputs and targets", nameof(targets));

            this.trainer ??= new BatchTrainer<EncoderDecoderNetwork>(context => new EncoderDecoderNetwork(this, context));
            return this.trainer.Train(sources.Count, options, (replica, i) =>
            {
                replica.Propagate(sources[i], decoderInputs[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        public IDecodingSession BeginDecoding(Quad[][] source)
        {
            Quad[][] memory;
            bool training = this.mode.Training;
            this.mode.Training = false;
            try
            {
                memory = this.Encode(source);
            }
            finally
            {
                this.mode.Training = training;
            }

            AttentionCache[] selfCaches = this.decoderBlocks.Select(_ => new AttentionCache()).ToArray();
            AttentionCache[] memoryCaches = this.decoderBlocks.Select(x => x.CrossAttention.Cache(memory)).ToArray();
            return new DecodingSession(this.settings.MaxTargetLength, this.settings.DecoderInputDimension, (input, position) =>
            {
                Quad[] hidden = this.Embed(this.decoderInputProjection, new[] { input }, position)[0];
                for (int b = 0; b < this.decoderBlocks.Count; b++)
                {
                    hidden = this.decoderBlocks[b].Step(hidden, selfCaches[b], memoryCaches[b]);
                }

                return this.Output(new[] { hidden })[0];
            });
        }

        private Quad[][] Encode(Quad[][] source)
        {
            CheckSequence(source, this.settings.MaxSourceLength, nameof(source));

            Quad[][] hidden = this.Embed(this.sourceProjection, source, 0);
            foreach (TransformerEncoderBlock block in this.encoderBlocks)
            {
                hidden = block.Propagate(hidden);
            }

            return this.memoryNormalization.Propagate(hidden);
        }

        private Quad[][] BackpropagateLayers(Quad[][] errors, out Quad[][] sourceGradients)
        {
            Quad[][] gradients = this.outputNormalization.Backpropagate(this.outputProjection.Backpropagate(errors));

            // every decoder block reads the same memory, so their gradients add up
            Quad[][] memoryGradients = null;
            for (int i = this.decoderBlocks.Count - 1; i >= 0; i--)
            {
                gradients = this.decoderBlocks[i].Backpropagate(gradients, out Quad[][] blockMemoryGradients);
                memoryGradients = memoryGradients == null ? blockMemoryGradients : TransformerUtils.SequenceSum(memoryGradients, blockMemoryGradients);
            }

            Quad[][] decoderInputGradients = this.decoderInputProjection.Backpropagate(gradients);

            memoryGradients = this.memoryNormalization.Backpropagate(memoryGradients);
            for (int i = this.encoderBlocks.Count - 1; i >= 0; i--)
            {
                memoryGradients = this.encoderBlocks[i].Backpropagate(memoryGradients);
            }

            sourceGradients = this.sourceProjection.Backpropagate(memoryGradients);
            return decoderInputGradients;
        }

        private Quad[][] Embed(LinearProjection projection, Quad[][] sequence, int start)
        {
            Quad[][] hidden = projection.Propagate(sequence);
            if (!TransformerNetwork.UsesSinusoidalPositions(this.settings.Attention)) return hidden;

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
            if (this.settings.OutputApplySoftMax)
            {
                foreach (Quad[] output in outputs) TransformerUtils.SoftMax(output);
            }

            return outputs;
        }

        private static void CheckSequence(Quad[][] sequence, int maxLength, string name)
        {
            if (sequence == null) throw new ArgumentNullException(name);
            if (sequence.Length < 1) throw new ArgumentException("Sequence must not be empty", name);
            if (sequence.Length > maxLength) throw new ArgumentException($"Sequence is longer than the maximum of {maxLength}", name);
        }

        private static void Validate(EncoderDecoderSettings settings)
        {
            if (settings.SourceDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.SourceDimension));
            if (settings.DecoderInputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.DecoderInputDimension));
            if (settings.ModelDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.ModelDimension));
            if (settings.HeadsCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.HeadsCount));
            if (settings.FeedForwardDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.FeedForwardDimension));
            if (settings.EncoderLayersCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.EncoderLayersCount));
            if (settings.DecoderLayersCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.DecoderLayersCount));
            if (settings.OutputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.OutputDimension));
            if (settings.MaxSourceLength < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.MaxSourceLength));
            if (settings.MaxTargetLength < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.MaxTargetLength));
            if (!(settings.Dropout >= 0 && settings.Dropout < 1)) throw new ArgumentException("Must be in [0, 1)", nameof(settings.Dropout));
            if (settings.ModelDimension % settings.HeadsCount != 0)
                throw new ArgumentException("Model dimension must be divisible by the heads count", nameof(settings.HeadsCount));
            TransformerNetwork.ValidateModern(settings.ModelDimension, settings.HeadsCount, settings.Attention, settings.Normalization, settings.LabelSmoothing,
                                              settings.FeedForwardType);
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
