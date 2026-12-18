using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using ANN.Net.Utils;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// Bottleneck adapter (Houlsby et al.) on the output h of a sub-layer: h + f(h W_down + b_down) W_up + b_up. The
    /// up-projection starts at zero, so the adapter starts out passing h unchanged
    /// </summary>
    [Serializable]
    internal sealed class BottleneckAdapter
    {
        private readonly LinearProjection down;
        private readonly LinearProjection up;
        private readonly IActivationFunction activation;
        private Quad[][] lastHidden;

        public BottleneckAdapter(int dimension, AdapterSettings settings, OptimizerTypes optimizerType, float learningRate, ICollection<LearningRateOptimizer> optimizers)
        {
            ArgumentNullException.ThrowIfNull(settings);

            var created = new List<LearningRateOptimizer>();
            down = new LinearProjection(dimension, settings.BottleneckDimension, optimizerType, WeightInitType.He, created);
            up = new LinearProjection(settings.BottleneckDimension, dimension, optimizerType, WeightInitType.He, created);
            up.WeightSpan.Clear();
            foreach (LearningRateOptimizer optimizer in created)
            {
                optimizer.LearningRate = learningRate;
                optimizers.Add(optimizer);
            }

            Optimizers = created;
            ActivationType = settings.ActivationType;
            activation = NetworkUtils.GetActivation(settings.ActivationType);
        }

        private BottleneckAdapter(BottleneckAdapter master, ReplicaContext context)
        {
            down = context.Named("down", () => master.down.Replicate(context));
            up = context.Named("up", () => master.up.Replicate(context));
            ActivationType = master.ActivationType;
            activation = NetworkUtils.GetActivation(master.ActivationType);
            Optimizers = Array.Empty<LearningRateOptimizer>();
        }

        public BottleneckAdapter Replicate(ReplicaContext context) => new BottleneckAdapter(this, context);

        public ActivationTypes ActivationType { get; }

        /// <summary>
        /// The optimizers of the adapter's four tensors
        /// </summary>
        public IReadOnlyList<LearningRateOptimizer> Optimizers { get; }

        internal LinearProjection Down => down;

        internal LinearProjection Up => up;

        public Quad[][] Propagate(Quad[][] inputs)
        {
            Quad[][] hidden = down.Propagate(inputs);
            var activated = new Quad[hidden.Length][];
            for (int t = 0; t < hidden.Length; t++)
            {
                activated[t] = new Quad[hidden[t].Length];
                for (int i = 0; i < hidden[t].Length; i++)
                {
                    Quad value = hidden[t][i];
                    activated[t][i] = activation.Activation(ref value);
                }
            }

            lastHidden = hidden;
            return TransformerUtils.SequenceSum(inputs, up.Propagate(activated));
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (lastHidden == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[][] activatedGradients = up.Backpropagate(outputGradients);
            for (int t = 0; t < activatedGradients.Length; t++)
            {
                for (int i = 0; i < activatedGradients[t].Length; i++)
                {
                    activatedGradients[t][i] *= activation.Derivative(lastHidden[t][i]);
                }
            }

            return TransformerUtils.SequenceSum(outputGradients, down.Backpropagate(activatedGradients));
        }

        /// <summary>
        /// The adapter of a sub-layer's output, or null when the settings put none there
        /// </summary>
        public static BottleneckAdapter Create(bool wanted, int dimension, AdapterSettings settings, OptimizerTypes optimizerType, float learningRate,
                                               ICollection<LearningRateOptimizer> optimizers) =>
            wanted ? new BottleneckAdapter(dimension, settings, optimizerType, learningRate, optimizers) : null;

        public static void Validate(AdapterSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.BottleneckDimension < 1) throw new ArgumentOutOfRangeException(nameof(settings), settings.BottleneckDimension, "The bottleneck needs at least one dimension");
            if (!Enum.IsDefined(settings.ActivationType) || settings.ActivationType == ActivationTypes.SoftMax)
                throw new ArgumentOutOfRangeException(nameof(settings), settings.ActivationType, "Choose an element-wise activation");
            if (!settings.AfterAttention && !settings.AfterFeedForward) throw new ArgumentException("Put the adapters after the attention, the feed-forward sub-layers or both", nameof(settings));
            if (settings.LearningRate is float rate && !(rate >= 0 && float.IsFinite(rate)))
                throw new ArgumentOutOfRangeException(nameof(settings), rate, "The learning rate must be finite and not negative");
        }
    }
}
