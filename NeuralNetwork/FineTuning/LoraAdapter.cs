using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// Low-rank update of a weight matrix: the outputs gain (α / r) dropout(x) A B, with A of inputs x rank and B of
    /// rank x outputs, both row-major. B starts at zero, so the adapted matrix starts out computing what it computed
    /// </summary>
    [Serializable]
    internal sealed class LoraAdapter
    {
        private readonly Parameters aParameters;
        private readonly Parameters bParameters;
        private readonly Quad[] a;
        private readonly Quad[] b;
        private readonly ArrayOptimizer aOptimizer;
        private readonly ArrayOptimizer bOptimizer;
        private readonly Dropout dropout;
        private readonly NetworkMode mode;
        private Quad[][] lastInputs;
        private Quad[][] lastHidden;

        public LoraAdapter(int inputs, int outputs, LoraSettings settings, ArrayOptimizer adapted, NetworkMode mode, ICollection<LearningRateOptimizer> optimizers)
        {
            ArgumentNullException.ThrowIfNull(settings);
            ArgumentNullException.ThrowIfNull(adapted);
            ArgumentNullException.ThrowIfNull(optimizers);

            Inputs = inputs;
            Outputs = outputs;
            Rank = settings.Rank;
            Scale = settings.Scale;
            this.mode = mode ?? new NetworkMode();
            double bound = 1 / Math.Sqrt(inputs);
            int rank = Rank;
            aParameters = Create(adapted, checked(inputs * Rank), settings, optimizers, () => settings.Initialization == LoraInitialization.Gaussian
                ? (Quad)(Gaussian(NetworkUtils.Rand) / rank)
                : (Quad)(((NetworkUtils.Rand.NextDouble() * 2) - 1) * bound));
            bParameters = Create(adapted, checked(Rank * outputs), settings, optimizers, () => 0);
            (a, aOptimizer) = (aParameters.Values, aParameters.Optimizer);
            (b, bOptimizer) = (bParameters.Values, bParameters.Optimizer);
            dropout = Dropout.Create(settings.Dropout);
        }

        private LoraAdapter(LoraAdapter master, ReplicaContext context)
        {
            Inputs = master.Inputs;
            Outputs = master.Outputs;
            Rank = master.Rank;
            Scale = master.Scale;
            mode = master.mode;
            aParameters = new Parameters(master.aParameters, context, "loraA");
            bParameters = new Parameters(master.bParameters, context, "loraB");
            (a, aOptimizer) = (aParameters.Values, aParameters.Optimizer);
            (b, bOptimizer) = (bParameters.Values, bParameters.Optimizer);
            dropout = master.dropout?.Replicate(context);
        }

        public LoraAdapter Replicate(ReplicaContext context) => new LoraAdapter(this, context);

        public int Inputs { get; }

        public int Outputs { get; }

        public int Rank { get; }

        public float Scale { get; }

        /// <summary>
        /// The down-projection, inputs x rank row-major
        /// </summary>
        public Quad[] A => a;

        /// <summary>
        /// The up-projection, rank x outputs row-major
        /// </summary>
        public Quad[] B => b;

        public IEnumerable<LearningRateOptimizer> Optimizers => new[] { aOptimizer, bOptimizer };

        /// <summary>
        /// A and B with their optimizers
        /// </summary>
        public IEnumerable<Parameters> Parameters => new[] { aParameters, bParameters };

        private static Parameters Create(ArrayOptimizer adapted, int length, LoraSettings settings, ICollection<LearningRateOptimizer> optimizers, Func<Quad> initialValue)
        {
            var parameters = new Parameters(length, adapted.Type, optimizers, initialValue);
            parameters.Optimizer.LearningRate = settings.LearningRate ?? adapted.LearningRate;
            parameters.Optimizer.WeightDecay = adapted.WeightDecay;
            return parameters;
        }

        private static double Gaussian(Random random)
        {
            double u1 = 1 - random.NextDouble();
            double u2 = random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
        }

        /// <summary>
        /// Adds the update of every vector of <paramref name="inputs"/> to the matching vector of
        /// <paramref name="outputs"/>, and keeps what the backward pass needs
        /// </summary>
        public void Add(Quad[][] inputs, Quad[][] outputs)
        {
            Quad[][] dropped = dropout == null ? inputs : dropout.Apply(inputs, mode.Training);
            var hidden = new Quad[dropped.Length][];
            for (int t = 0; t < dropped.Length; t++)
            {
                Quad[] input = dropped[t];
                var h = new Quad[Rank];
                for (int i = 0; i < Inputs; i++)
                {
                    VectorMath.Axpy(input[i], a.AsSpan(i * Rank, Rank), h);
                }

                hidden[t] = h;
                Quad[] output = outputs[t];
                for (int k = 0; k < Rank; k++)
                {
                    VectorMath.Axpy(h[k] * Scale, b.AsSpan(k * Outputs, Outputs), output);
                }
            }

            lastInputs = dropped;
            lastHidden = hidden;
        }

        /// <summary>
        /// One vector; see <see cref="Add(Quad[][], Quad[][])"/>
        /// </summary>
        public void Add(Quad[] input, Quad[] output) => Add(new[] { input }, new[] { output });

        /// <summary>
        /// Adds the gradient of the update with respect to the inputs of the last <see cref="Add(Quad[][], Quad[][])"/> to
        /// <paramref name="inputGradients"/> and trains A and B, with their values before the step
        /// </summary>
        public void Backpropagate(Quad[][] outputGradients, Quad[][] inputGradients)
        {
            if (lastHidden == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (outputGradients.Length != lastHidden.Length) throw new ArgumentException("Gradient sequence length differs from the propagated one", nameof(outputGradients));

            var aGradients = new Quad[a.Length];
            var bGradients = new Quad[b.Length];
            var droppedGradients = new Quad[outputGradients.Length][];
            for (int t = 0; t < outputGradients.Length; t++)
            {
                Quad[] gradient = outputGradients[t];
                Quad[] h = lastHidden[t];
                var hiddenGradient = new Quad[Rank];
                for (int k = 0; k < Rank; k++)
                {
                    ReadOnlySpan<Quad> row = b.AsSpan(k * Outputs, Outputs);
                    Quad sum = 0;
                    for (int j = 0; j < Outputs; j++) sum += row[j] * gradient[j];
                    hiddenGradient[k] = sum * Scale;
                    VectorMath.Axpy(h[k] * Scale, gradient, bGradients.AsSpan(k * Outputs, Outputs));
                }

                Quad[] input = lastInputs[t];
                var inputGradient = new Quad[Inputs];
                for (int i = 0; i < Inputs; i++)
                {
                    ReadOnlySpan<Quad> row = a.AsSpan(i * Rank, Rank);
                    Quad sum = 0;
                    for (int k = 0; k < Rank; k++) sum += row[k] * hiddenGradient[k];
                    inputGradient[i] = sum;
                    VectorMath.Axpy(input[i], hiddenGradient, aGradients.AsSpan(i * Rank, Rank));
                }

                droppedGradients[t] = inputGradient;
            }

            Quad[][] through = dropout == null ? droppedGradients : dropout.Backpropagate(droppedGradients);
            for (int t = 0; t < through.Length; t++)
            {
                VectorMath.Axpy(1, through[t], inputGradients[t]);
            }

            aOptimizer.Step(a, aGradients, 0);
            bOptimizer.Step(b, bGradients, 0);
            aOptimizer.Advance();
            bOptimizer.Advance();
        }

        /// <summary>
        /// One vector; see <see cref="Backpropagate(Quad[][], Quad[][])"/>
        /// </summary>
        public void Backpropagate(Quad[] outputGradient, Quad[] inputGradient) => Backpropagate(new[] { outputGradient }, new[] { inputGradient });

        /// <summary>
        /// Adds (α / r) A B to <paramref name="weights"/>, inputs x outputs row-major
        /// </summary>
        public void MergeInto(Span<Quad> weights)
        {
            if (weights.Length != Inputs * Outputs) throw new ArgumentException($"Expected {Inputs * Outputs} weights", nameof(weights));

            for (int i = 0; i < Inputs; i++)
            {
                Span<Quad> row = weights.Slice(i * Outputs, Outputs);
                for (int k = 0; k < Rank; k++)
                {
                    VectorMath.Axpy(a[(i * Rank) + k] * Scale, b.AsSpan(k * Outputs, Outputs), row);
                }
            }
        }
    }
}
