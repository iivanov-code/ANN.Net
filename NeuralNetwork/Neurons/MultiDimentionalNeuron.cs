using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Collections;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;

namespace ANN.Net.Neurons
{
    internal class MultiDimentionalNeuron : Neuron, INeuron, IHiddenNeuron, IInputNeuron
    {
        private INetwork network;

        public MultiDimentionalNeuron(INetwork network, ActivationTypes activationType)
             : base(true, true, activationType)
        {
            this.network = network;
        }

        public Quad Gradient => this.Delta;

        public override void Backpropagate(BackpropagateEventArgs errorSignal)
        {
            this.Outputs.AccumulateError(errorSignal);
        }

        internal override void ReceiveError(Quad errorSignal, float weightedSignal, bool shouldActivate)
        {
            if (Outputs is Synapses local) local.AccumulateError(weightedSignal, shouldActivate);
            else base.ReceiveError(errorSignal, weightedSignal, shouldActivate);
        }

        public override void Propagate(NeuronPropagateEventArgs value)
        {
            this.Inputs.AccountSignal(value);
        }

        internal override void Receive(Quad value, bool shouldActivate, bool clearValue)
        {
            if (Inputs is Synapses local) local.AccountSignal(value, shouldActivate, clearValue);
            else base.Receive(value, shouldActivate, clearValue);
        }

        protected override void ActivateNeuron(NeuronPropagateEventArgs value)
        {
            this.PreActivation = value.Value;
            this.WasActivated = value.ShouldActivate;

            Quad output = value.Value;
            if (this.WasActivated)
            {
                output = this.Function.Activation(ref output);
            }

            output = this.network.Propagate(output)[0];
            this.Value = output;
            this.Outputs.PropagateForEach(new NeuronPropagateEventArgs(output));
        }

        protected override void FeedbackError(BackpropagateEventArgs errorSignal)
        {
            Quad delta = this.network.Backpropagate(this.ToDelta(errorSignal));
            this.Delta = delta;
            this.Inputs.BackpropagateForEach(new BackpropagateEventArgs(delta));
        }
    }
}
