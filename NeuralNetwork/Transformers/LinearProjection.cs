using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// Dense projection y = x * W + b applied to every vector of a sequence.
    /// It is the vectorised counterpart of a fully connected layer of <see cref="Connections.ActiveSynapse"/>:
    /// every weight owns its optimizer and is updated as soon as its gradient is known
    /// </summary>
    [Serializable]
    internal class LinearProjection : FineTuning.ILoraTarget
    {
        private readonly Quad[,] weights;
        private readonly Quad[] biases;
        private readonly ArrayOptimizer weightOptimizer;
        private readonly ArrayOptimizer biasOptimizer;
        private Quad[][] lastInputs;
        private FineTuning.LoraAdapter lora;

        [NonSerialized]
        private Quad[] weightGradientBuffer;

        public LinearProjection(int inputsCount,
                                int outputsCount,
                                OptimizerTypes optimizerType,
                                WeightInitType initializationType,
                                ICollection<LearningRateOptimizer> optimizers)
        {
            if (inputsCount < 1) throw new ArgumentOutOfRangeException(nameof(inputsCount), "Must be greater than 0");
            if (outputsCount < 1) throw new ArgumentOutOfRangeException(nameof(outputsCount), "Must be greater than 0");
            if (optimizers == null) throw new ArgumentNullException(nameof(optimizers));

            this.weights = new Quad[inputsCount, outputsCount];
            this.weightOptimizer = ArrayOptimizer.Create(optimizerType, inputsCount * outputsCount, optimizers).Quantizable(this.weights, outputsCount);
            this.biases = new Quad[outputsCount];
            this.biasOptimizer = ArrayOptimizer.Create(optimizerType, outputsCount, optimizers);

            for (int i = 0; i < inputsCount; i++)
            {
                for (int j = 0; j < outputsCount; j++)
                {
                    this.weights[i, j] = TransformerUtils.InitialWeight(initializationType, inputsCount, outputsCount);
                }
            }

            for (int j = 0; j < outputsCount; j++)
            {
                this.biases[j] = 0;
            }
        }

        private LinearProjection(LinearProjection master, ReplicaContext context)
        {
            this.weights = master.weights;
            this.biases = master.biases;
            this.weightOptimizer = context.Link(master.weightOptimizer, master.weights, "weights");
            this.biasOptimizer = context.Link(master.biasOptimizer, master.biases, "biases");
            this.lora = master.lora?.Replicate(context);
        }

        public LinearProjection Replicate(ReplicaContext context) => new LinearProjection(this, context);

        public int InputsCount => this.weights.GetLength(0);

        public int OutputsCount => this.weights.GetLength(1);

        public Quad[,] Weights => this.weights;

        public Quad[] Biases => this.biases;

        public ArrayOptimizer WeightOptimizer => this.weightOptimizer;

        internal ArrayOptimizer BiasOptimizer => this.biasOptimizer;

        /// <summary>
        /// The LoRA adapter of the weights, or null
        /// </summary>
        public FineTuning.LoraAdapter Lora
        {
            get => this.lora;
            set => this.lora = value;
        }

        /// <summary>
        /// The weights the projection computes with: with a LoRA adapter a copy with its update added
        /// </summary>
        public Quad[,] EffectiveWeights
        {
            get
            {
                if (this.lora == null) return this.weights;

                var merged = (Quad[,])this.weights.Clone();
                this.lora.MergeInto(System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref merged[0, 0], merged.Length));
                return merged;
            }
        }

        Span<Quad> FineTuning.ILoraTarget.WeightSpan => this.WeightSpan;

        /// <summary>
        /// The weights as one row-major span: row i holds the weights from input i
        /// </summary>
        internal Span<Quad> WeightSpan => System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref this.weights[0, 0], this.weights.Length);

        public Quad[][] Propagate(Quad[][] inputs)
        {
            if (inputs == null) throw new ArgumentNullException(nameof(inputs));

            int inputsCount = this.InputsCount;
            int outputsCount = this.OutputsCount;

            Quad[][] outputs = new Quad[inputs.Length][];
            for (int t = 0; t < inputs.Length; t++)
            {
                Quad[] input = inputs[t];
                if (input.Length != inputsCount)
                    throw new ArgumentException($"Expected vectors of size {inputsCount} but found {input.Length}", nameof(inputs));

                // row by row: every sum still starts with its bias and adds its products in input order
                Quad[] output = (Quad[])this.biases.Clone();
                Span<Quad> weights = this.WeightSpan;
                for (int i = 0; i < inputsCount; i++)
                {
                    VectorMath.Axpy(input[i], weights.Slice(i * outputsCount, outputsCount), output);
                }

                outputs[t] = output;
            }

            this.lora?.Add(inputs, outputs);
            this.lastInputs = inputs;
            return outputs;
        }

        /// <summary>
        /// Propagates the gradient of the outputs back to the inputs and updates the weights
        /// </summary>
        /// <returns>Gradient with respect to the inputs of the last propagation</returns>
        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (outputGradients == null) throw new ArgumentNullException(nameof(outputGradients));
            if (this.lastInputs == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (outputGradients.Length != this.lastInputs.Length)
                throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(outputGradients));

            int inputsCount = this.InputsCount;
            int outputsCount = this.OutputsCount;

            Span<Quad> weights = this.WeightSpan;
            // a frozen matrix needs no gradient of its own, only the gradient of its inputs
            bool trainWeights = !this.weightOptimizer.Frozen;
            // kept between calls; the gradients of all positions are added up in it
            Quad[] weightGradients = this.weightGradientBuffer ??= new Quad[inputsCount * outputsCount];
            if (trainWeights) Array.Clear(weightGradients);
            Quad[] biasGradients = new Quad[outputsCount];
            Quad[][] inputGradients = TransformerUtils.CreateSequence(this.lastInputs.Length, inputsCount);

            for (int t = 0; t < outputGradients.Length; t++)
            {
                Quad[] outputGradient = outputGradients[t];
                if (outputGradient.Length != outputsCount)
                    throw new ArgumentException($"Expected gradients of size {outputsCount} but found {outputGradient.Length}", nameof(outputGradients));

                Quad[] input = this.lastInputs[t];
                Quad[] inputGradient = inputGradients[t];

                for (int j = 0; j < outputsCount; j++) biasGradients[j] += outputGradient[j];

                // row by row; every input gradient still adds its products in output order
                for (int i = 0; i < inputsCount; i++)
                {
                    ReadOnlySpan<Quad> row = weights.Slice(i * outputsCount, outputsCount);
                    Quad sum = 0;
                    for (int j = 0; j < outputsCount; j++) sum += outputGradient[j] * row[j];
                    inputGradient[i] = sum;

                    if (trainWeights) VectorMath.Axpy(input[i], outputGradient, weightGradients.AsSpan(i * outputsCount, outputsCount));
                }
            }

            this.lora?.Backpropagate(outputGradients, inputGradients);
            this.weightOptimizer.Step(weights, weightGradients, 0);
            this.biasOptimizer.Step(this.biases, biasGradients, 0);

            this.weightOptimizer.Advance();
            this.biasOptimizer.Advance();

            return inputGradients;
        }
    }
}
