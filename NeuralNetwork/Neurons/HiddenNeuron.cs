using System;
using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Collections;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces.Neurons;

namespace ANN.Net.Neurons
{
    [Serializable]
    internal class HiddenNeuron : Neuron, IHiddenNeuron
    {
        public HiddenNeuron(ActivationTypes activationType, uint? id = null)
            : base(true, true, activationType, id)
        { }

        public override void Backpropagate(BackpropagateEventArgs errorSignal)
        {
            Outputs.AccumulateError(errorSignal);
        }

        internal override void ReceiveError(Quad errorSignal, float weightedSignal, bool shouldActivate)
        {
            if (Outputs is Synapses local) local.AccumulateError(weightedSignal, shouldActivate);
            else base.ReceiveError(errorSignal, weightedSignal, shouldActivate);
        }

        public override void Propagate(NeuronPropagateEventArgs value)
        {
            Inputs.AccountSignal(value);
        }

        internal override void Receive(Quad value, bool shouldActivate, bool clearValue)
        {
            if (Inputs is Synapses local) local.AccountSignal(value, shouldActivate, clearValue);
            else base.Receive(value, shouldActivate, clearValue);
        }
    }
}
