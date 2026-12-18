using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Trainable values of a layer with one optimizer for all of them, whose state is kept in arrays
    /// </summary>
    [Serializable]
    internal sealed class Parameters
    {
        /// <param name="quantizationChannels">For weights that quantization-aware training rounds, the number of int8
        /// scales, each for the elements k with (k / <paramref name="quantizationStride"/>) % channels equal to it; 0
        /// for values that stay in full precision</param>
        public Parameters(int count, OptimizerTypes optimizerType, ICollection<LearningRateOptimizer> optimizers, Func<Quad> initialValue,
                          int quantizationChannels = 0, int quantizationStride = 1)
        {
            Values = new Quad[count];
            for (int i = 0; i < count; i++)
            {
                Values[i] = initialValue();
            }

            Optimizer = ArrayOptimizer.Create(optimizerType, count, optimizers);
            if (quantizationChannels > 0) Optimizer.Quantizable(Values, quantizationChannels, quantizationStride);
        }

        /// <summary>
        /// The values of <paramref name="master"/> with a collector in place of its optimizer
        /// </summary>
        /// <param name="name">Name of the tensor within its layer; unnamed tensors are numbered</param>
        public Parameters(Parameters master, ReplicaContext context, string name = null)
        {
            Values = master.Values;
            Optimizer = context.Link(master.Optimizer, master.Values, name);
        }

        public Quad[] Values { get; }

        public OptimizerTypes OptimizerType => Optimizer.Type;

        public ArrayOptimizer Optimizer { get; }

        public float LearningRate
        {
            get => Optimizer.LearningRate;
            set => Optimizer.LearningRate = value;
        }

        /// <summary>
        /// Applies one optimizer step to every value
        /// </summary>
        public void Update(Quad[] gradients)
        {
            Optimizer.Update(Values, gradients);
        }
    }
}
