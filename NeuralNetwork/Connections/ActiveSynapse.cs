using System;
using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Abstractions.Interfaces.Synapses;

namespace ANN.Net.Connections
{
    [Serializable]
    internal class ActiveSynapse : BaseSynapse, ISynapse
    {
        public ActiveSynapse(INeuron input, INeuron output, IUniqueIdentityGenerator identityGenerator, IOptimizer optimizer, Quad weight)
             : base(input, output, identityGenerator)
        {
            Weight = weight;
            this.optimizer = optimizer;
        }

        /// <summary>
        /// A synapse whose weight never changes: it needs no optimizer and still passes the gradient on
        /// </summary>
        public static ActiveSynapse Fixed(INeuron input, INeuron output, IUniqueIdentityGenerator identityGenerator, Quad weight)
        {
            return new ActiveSynapse(input, output, identityGenerator, null, weight);
        }

        /// <summary>
        /// False for a synapse built with <see cref="Fixed"/>
        /// </summary>
        public bool Trainable => optimizer != null;

        public override void UpdateWeight(Quad gradient)
        {
            if (optimizer != null) base.UpdateWeight(gradient);
        }

        /// <summary>
        /// Updates the weight with gradient * activation of the input neuron and passes the output neuron's
        /// gradient, weighted by the weight before the update, to the input neuron. The weight changes first so
        /// that nothing is left to do once the gradient has travelled on; a remote part may report completion
        /// as soon as the last gradient arrives
        /// </summary>
        public virtual void Backpropagate(BackpropagateEventArgs errorSignal)
        {
            Quad delta = errorSignal.ErrorSignal;
            Quad weighted = delta * Weight;

            if (this.Input != null)
            {
                this.UpdateWeight(delta * this.Input.Value);
            }

            Deliver.Error(this.Input, delta, weighted, errorSignal.ShouldActivate);
        }

        /// <summary>
        /// Sends the weighted value on as a new message, so the caller's message stays untouched for its other synapses
        /// </summary>
        public virtual void Propagate(NeuronPropagateEventArgs value)
        {
            Deliver.Signal(this.Output, value.Value * Weight, value.ShouldActivate, value.ClearValue);
        }
    }
}
