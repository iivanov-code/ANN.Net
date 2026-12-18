using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Normalization of every vector of a sequence
    /// </summary>
    internal interface INormalization
    {
        int Dimension { get; }

        Quad[][] Propagate(Quad[][] inputs);

        /// <summary>
        /// Propagates the gradient of the outputs back to the inputs and updates the trainable values
        /// </summary>
        Quad[][] Backpropagate(Quad[][] outputGradients);

        INormalization Replicate(ReplicaContext context);
    }

    internal static class Normalization
    {
        public static INormalization Create(NormalizationType type, int dimension, OptimizerTypes optimizerType, ICollection<LearningRateOptimizer> optimizers)
        {
            return type switch
            {
                NormalizationType.LayerNorm => new LayerNormalization(dimension, optimizerType, optimizers),
                NormalizationType.RMSNorm => new RMSNormalization(dimension, optimizerType, optimizers),
                _ => throw new ArgumentException("Invalid value", nameof(type))
            };
        }
    }

    /// <summary>
    /// Root mean square normalization (Zhang and Sennrich): every vector is divided by the root of its mean square and
    /// scaled by a trainable gain per dimension. Unlike <see cref="LayerNormalization"/> it neither centres nor shifts
    /// </summary>
    [Serializable]
    internal sealed class RMSNormalization : INormalization
    {
        internal const float EPSILON = 1e-6f;

        private readonly Quad[] gains;
        private readonly ArrayOptimizer gainOptimizer;
        private Quad[][] lastNormalized;
        private Quad[] lastInverseRoots;

        public RMSNormalization(int dimension, OptimizerTypes optimizerType, ICollection<LearningRateOptimizer> optimizers)
        {
            if (dimension < 1) throw new ArgumentOutOfRangeException(nameof(dimension), "Must be greater than 0");
            if (optimizers == null) throw new ArgumentNullException(nameof(optimizers));

            this.gains = new Quad[dimension];
            Array.Fill(this.gains, 1);
            this.gainOptimizer = ArrayOptimizer.Create(optimizerType, dimension, optimizers);
        }

        private RMSNormalization(RMSNormalization master, ReplicaContext context)
        {
            this.gains = master.gains;
            this.gainOptimizer = context.Link(master.gainOptimizer, master.gains, "gains");
        }

        public INormalization Replicate(ReplicaContext context) => new RMSNormalization(this, context);

        public int Dimension => this.gains.Length;

        public Quad[] Gains => this.gains;

        public Quad[][] Propagate(Quad[][] inputs)
        {
            if (inputs == null) throw new ArgumentNullException(nameof(inputs));

            int dimension = this.Dimension;
            var outputs = new Quad[inputs.Length][];
            var normalized = new Quad[inputs.Length][];
            var inverseRoots = new Quad[inputs.Length];
            for (int t = 0; t < inputs.Length; t++)
            {
                Quad[] input = inputs[t];
                if (input.Length != dimension)
                    throw new ArgumentException($"Expected vectors of size {dimension} but found {input.Length}", nameof(inputs));

                Quad meanSquare = 0;
                for (int i = 0; i < dimension; i++) meanSquare += input[i] * input[i];
                meanSquare /= dimension;

                Quad inverseRoot = (Quad)(1 / Math.Sqrt(meanSquare + EPSILON));
                inverseRoots[t] = inverseRoot;
                normalized[t] = new Quad[dimension];
                outputs[t] = new Quad[dimension];
                for (int i = 0; i < dimension; i++)
                {
                    normalized[t][i] = input[i] * inverseRoot;
                    outputs[t][i] = normalized[t][i] * this.gains[i];
                }
            }

            this.lastNormalized = normalized;
            this.lastInverseRoots = inverseRoots;
            return outputs;
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (outputGradients == null) throw new ArgumentNullException(nameof(outputGradients));
            if (this.lastNormalized == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (outputGradients.Length != this.lastNormalized.Length)
                throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(outputGradients));

            int dimension = this.Dimension;
            var gainGradients = new Quad[dimension];
            var inputGradients = new Quad[outputGradients.Length][];
            for (int t = 0; t < outputGradients.Length; t++)
            {
                Quad[] outputGradient = outputGradients[t];
                if (outputGradient.Length != dimension)
                    throw new ArgumentException($"Expected gradients of size {dimension} but found {outputGradient.Length}", nameof(outputGradients));

                Quad[] normalized = this.lastNormalized[t];
                var normalizedGradient = new Quad[dimension];
                Quad weightedGradientMean = 0;
                for (int i = 0; i < dimension; i++)
                {
                    gainGradients[i] += outputGradient[i] * normalized[i];
                    normalizedGradient[i] = outputGradient[i] * this.gains[i];
                    weightedGradientMean += normalizedGradient[i] * normalized[i];
                }

                weightedGradientMean /= dimension;
                inputGradients[t] = new Quad[dimension];
                for (int i = 0; i < dimension; i++)
                {
                    inputGradients[t][i] = this.lastInverseRoots[t] * (normalizedGradient[i] - (normalized[i] * weightedGradientMean));
                }
            }

            this.gainOptimizer.Update(this.gains, gainGradients);
            return inputGradients;
        }
    }
}
