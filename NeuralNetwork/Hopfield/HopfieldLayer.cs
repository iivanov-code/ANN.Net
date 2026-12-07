using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Hopfield
{
    /// <summary>
    /// Trainable Hopfield layer: a = β X ξ, p = softmax(a), y = Vᵀ p, with V = X when the layer has no values of its own.
    /// Backward: ∂L/∂p = V ∂L/∂y, ∂L/∂a = p ⊙ (∂L/∂p - pᵀ ∂L/∂p), ∂L/∂V = p (∂L/∂y)ᵀ, ∂L/∂X = β (∂L/∂a) ξᵀ, ∂L/∂ξ = β Xᵀ ∂L/∂a
    /// </summary>
    internal sealed class HopfieldLayer : ANNetwork, IHopfieldLayer
    {
        private readonly Quad[] keys;
        private readonly Quad[] values;
        private readonly ArrayOptimizer keyOptimizer, valueOptimizer;
        private readonly List<LearningRateOptimizer> optimizers = new List<LearningRateOptimizer>();
        private readonly ILossFunction lossFunction;
        private double[] lastInput, lastAttention;

        private HopfieldLayer(HopfieldLayerSettings settings)
        {
            InputSize = settings.InputSize;
            MemorySize = settings.MemorySize;
            OutputSize = settings.OutputSize == 0 ? settings.InputSize : settings.OutputSize;
            Tied = settings.OutputSize == 0;
            Beta = settings.Beta;
            LossType = settings.LossType;
            LossOptions = settings.LossOptions;
            lossFunction = NetworkUtils.GetLossFunction(settings.LossType, settings.LossOptions);

            var random = settings.Seed.HasValue ? new Random(settings.Seed.Value) : new Random(NetworkUtils.Rand.Next());
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            keys = Enumerable.Range(0, MemorySize * InputSize).Select(_ => (Quad)(settings.InitialScale * Normal())).ToArray();
            keyOptimizer = ArrayOptimizer.Create(settings.OptimizerType, keys.Length, optimizers);
            if (!Tied)
            {
                values = Enumerable.Range(0, MemorySize * OutputSize).Select(_ => (Quad)(settings.InitialScale * Normal())).ToArray();
                valueOptimizer = ArrayOptimizer.Create(settings.OptimizerType, values.Length, optimizers);
            }

            Errors = new Quad[OutputSize];
        }

        public static HopfieldLayer Build(HopfieldLayerSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.InputSize < 1 || settings.MemorySize < 1) throw new ArgumentException("The layer needs inputs and stored patterns", nameof(settings));
            if (settings.OutputSize < 0) throw new ArgumentException("The output size must not be negative", nameof(settings));
            if (!float.IsFinite(settings.Beta) || settings.Beta <= 0) throw new ArgumentException("β must be positive", nameof(settings));
            if (!float.IsFinite(settings.InitialScale) || settings.InitialScale < 0) throw new ArgumentException("The starting scale must not be negative", nameof(settings));
            return new HopfieldLayer(settings);
        }

        internal Quad[] Keys => keys;

        internal Quad[] ValueArray => values;

        internal bool Tied { get; }

        internal LossFunctionTypes LossType { get; }

        internal LossOptions LossOptions { get; }

        internal OptimizerTypes OptimizerType => keyOptimizer.Type;

        internal float LearningRate => keyOptimizer.LearningRate;

        public int InputSize { get; }

        public int OutputSize { get; }

        public int MemorySize { get; }

        public float Beta { get; }

        public long ParameterCount => keys.Length + (values?.Length ?? 0);

        public ICollection<LearningRateOptimizer> Optimizers => optimizers;

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors { get; }

        public Quad[] InputGradients { get; private set; } = Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        public IReadOnlyList<Quad> LastAttention => lastAttention?.Select(x => (Quad)x).ToArray() ?? Array.Empty<Quad>();

        public Quad[] Pattern(int index)
        {
            if (index < 0 || index >= MemorySize) throw new ArgumentOutOfRangeException(nameof(index));
            return keys.AsSpan(index * InputSize, InputSize).ToArray();
        }

        private double[] Doubles(Quad[] array) => array.Select(x => (double)x).ToArray();

        public Quad[] Propagate(params Quad[] input)
        {
            GradientUtils.CheckLength(input, InputSize, nameof(input));
            lastInput = Doubles(input);
            double[] keyValues = Doubles(keys);
            lastAttention = HopfieldMath.Attention(keyValues, MemorySize, InputSize, lastInput, Beta);
            double[] output = HopfieldMath.Mix(Tied ? keyValues : Doubles(values), MemorySize, OutputSize, lastAttention);
            Values = output.Select(x => (Quad)x).ToArray();
            return (Quad[])Values.Clone();
        }

        public Quad Backpropagate(params Quad[] targets)
        {
            GradientUtils.CheckLength(targets, OutputSize, nameof(targets));
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            var results = new List<ErrorResult>(OutputSize);
            for (int i = 0; i < OutputSize; i++) results.Add(new ErrorResult { Target = targets[i], Predicted = Values[i] });
            BackpropagateGradient(lossFunction.CalculateGradient(results));
            return lossFunction.CalculateLoss(results);
        }

        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputSize, nameof(outputGradients));
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            outputGradients.CopyTo(Errors, 0);
            Quad[] valueArray = Tied ? keys : values;
            double[] p = lastAttention;

            var attentionGradient = new double[MemorySize];
            for (int m = 0; m < MemorySize; m++)
            {
                for (int i = 0; i < OutputSize; i++) attentionGradient[m] += (double)valueArray[(m * OutputSize) + i] * outputGradients[i];
            }

            double expected = 0;
            for (int m = 0; m < MemorySize; m++) expected += p[m] * attentionGradient[m];
            var scoreGradient = new double[MemorySize];
            for (int m = 0; m < MemorySize; m++) scoreGradient[m] = p[m] * (attentionGradient[m] - expected);

            var inputGradients = new double[InputSize];
            var keyGradients = new Quad[keys.Length];
            for (int m = 0; m < MemorySize; m++)
            {
                for (int i = 0; i < InputSize; i++)
                {
                    inputGradients[i] += Beta * (double)keys[(m * InputSize) + i] * scoreGradient[m];
                    keyGradients[(m * InputSize) + i] = (Quad)(Beta * scoreGradient[m] * lastInput[i]);
                }
            }

            var mixGradients = new Quad[MemorySize * OutputSize];
            for (int m = 0; m < MemorySize; m++)
            {
                for (int i = 0; i < OutputSize; i++) mixGradients[(m * OutputSize) + i] = (Quad)(p[m] * outputGradients[i]);
            }

            if (Tied)
            {
                for (int k = 0; k < keyGradients.Length; k++) keyGradients[k] += mixGradients[k];
                keyOptimizer.Update(keys, keyGradients);
            }
            else
            {
                keyOptimizer.Update(keys, keyGradients);
                valueOptimizer.Update(values, mixGradients);
            }

            InputGradients = inputGradients.Select(x => (Quad)x).ToArray();
            return (Quad[])InputGradients.Clone();
        }

        internal void Restore(float[] savedKeys, float[] savedValues, float? learningRate)
        {
            if (savedKeys?.Length != keys.Length || (values != null && savedValues?.Length != values.Length))
                throw new ArgumentException("The saved patterns do not fit the layer", nameof(savedKeys));
            for (int i = 0; i < keys.Length; i++) keys[i] = savedKeys[i];
            if (values != null)
            {
                for (int i = 0; i < values.Length; i++) values[i] = savedValues[i];
            }

            if (learningRate.HasValue)
            {
                foreach (LearningRateOptimizer optimizer in optimizers) optimizer.LearningRate = learningRate.Value;
            }
        }
    }
}
