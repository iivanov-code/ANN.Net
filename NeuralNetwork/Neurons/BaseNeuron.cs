using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Collections;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Utils;

namespace ANN.Net.Neurons
{
    internal abstract class BaseNeuron
    {
        public BaseNeuron(bool initInputs, bool initOutputs, uint? id = null)
        {
            if (initInputs) this.Inputs = new Synapses(ActivateNeuron);
            if (initOutputs) this.Outputs = new Synapses(FeedbackError);

            if (id == null || !id.HasValue)
            {
                ID = NetworkUtils.NewID();
            }
            else
            {
                ID = id.Value;
            }
        }

        public uint ID { get; }

        /// <summary>
        /// Output of the last propagation, after activation
        /// </summary>
        public Quad Value { get; protected set; }

        public ISynapses Inputs { get; protected set; }

        public ISynapses Outputs { get; protected set; }

        public abstract void Backpropagate(BackpropagateEventArgs errorSignal);

        public abstract void Propagate(NeuronPropagateEventArgs value);

        /// <summary>
        /// What <see cref="Propagate"/> does with a message holding <paramref name="value"/>; neurons that only add the
        /// value to their inputs take it without the message object, which a synapse would otherwise create per signal
        /// </summary>
        internal virtual void Receive(Quad value, bool shouldActivate, bool clearValue)
        {
            Propagate(new NeuronPropagateEventArgs(value) { ShouldActivate = shouldActivate, ClearValue = clearValue });
        }

        /// <summary>
        /// What <see cref="Backpropagate"/> does with an error message; neurons that only add the weighted error of
        /// their outputs take it without the message object
        /// </summary>
        internal virtual void ReceiveError(Quad errorSignal, float weightedSignal, bool shouldActivate)
        {
            Backpropagate(new BackpropagateEventArgs(errorSignal, weightedSignal, null) { ShouldActivate = shouldActivate });
        }

        protected abstract void FeedbackError(BackpropagateEventArgs errorSignal);

        protected abstract void ActivateNeuron(NeuronPropagateEventArgs value);
    }
}
