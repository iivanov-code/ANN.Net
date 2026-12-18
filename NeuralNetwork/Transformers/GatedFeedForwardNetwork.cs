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
    /// Gated linear unit feed forward (Shazeer): (act(x Wg) ⊙ x Wu) Wd. With the swish activation it is SwiGLU, with
    /// GELU it is GeGLU
    /// </summary>
    [Serializable]
    internal sealed class GatedFeedForwardNetwork : IFeedForwardNetwork
    {
        private readonly LinearProjection gate;
        private readonly LinearProjection up;
        private readonly LinearProjection down;
        private readonly IActivationFunction activation;
        private Quad[][] lastGates;
        private Quad[][] lastUps;

        public GatedFeedForwardNetwork(int modelDimension,
                                       int hiddenDimension,
                                       ActivationTypes activationType,
                                       OptimizerTypes optimizerType,
                                       WeightInitType initializationType,
                                       ICollection<LearningRateOptimizer> optimizers)
        {
            this.gate = new LinearProjection(modelDimension, hiddenDimension, optimizerType, initializationType, optimizers);
            this.up = new LinearProjection(modelDimension, hiddenDimension, optimizerType, initializationType, optimizers);
            this.down = new LinearProjection(hiddenDimension, modelDimension, optimizerType, initializationType, optimizers);
            this.activation = NetworkUtils.GetActivation(activationType);
            this.ActivationType = activationType;
        }

        private GatedFeedForwardNetwork(GatedFeedForwardNetwork master, ReplicaContext context)
        {
            this.gate = context.Named("gate", () => master.gate.Replicate(context));
            this.up = context.Named("up", () => master.up.Replicate(context));
            this.down = context.Named("down", () => master.down.Replicate(context));
            this.activation = NetworkUtils.GetActivation(master.ActivationType);
            this.ActivationType = master.ActivationType;
        }

        public IFeedForwardNetwork Replicate(ReplicaContext context) => new GatedFeedForwardNetwork(this, context);

        internal LinearProjection Gate => this.gate;

        internal LinearProjection Up => this.up;

        internal LinearProjection Down => this.down;

        internal ActivationTypes ActivationType { get; }

        public Quad[][] Propagate(Quad[][] inputs)
        {
            Quad[][] gates = this.gate.Propagate(inputs);
            Quad[][] ups = this.up.Propagate(inputs);
            var hidden = new Quad[gates.Length][];
            for (int t = 0; t < gates.Length; t++)
            {
                hidden[t] = new Quad[gates[t].Length];
                for (int i = 0; i < gates[t].Length; i++)
                {
                    Quad value = gates[t][i];
                    hidden[t][i] = this.activation.Activation(ref value) * ups[t][i];
                }
            }

            this.lastGates = gates;
            this.lastUps = ups;
            return this.down.Propagate(hidden);
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            if (this.lastGates == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            Quad[][] hiddenGradients = this.down.Backpropagate(outputGradients);
            var gateGradients = new Quad[hiddenGradients.Length][];
            var upGradients = new Quad[hiddenGradients.Length][];
            for (int t = 0; t < hiddenGradients.Length; t++)
            {
                gateGradients[t] = new Quad[hiddenGradients[t].Length];
                upGradients[t] = new Quad[hiddenGradients[t].Length];
                for (int i = 0; i < hiddenGradients[t].Length; i++)
                {
                    Quad value = this.lastGates[t][i];
                    Quad activated = this.activation.Activation(ref value);
                    upGradients[t][i] = hiddenGradients[t][i] * activated;
                    gateGradients[t][i] = hiddenGradients[t][i] * this.lastUps[t][i] * this.activation.Derivative(this.lastGates[t][i]);
                }
            }

            return TransformerUtils.SequenceSum(this.gate.Backpropagate(gateGradients), this.up.Backpropagate(upGradients));
        }
    }
}
