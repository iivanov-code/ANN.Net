using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Neurons;

namespace ANN.Net.Connections
{
    /// <summary>
    /// How a synapse hands a weighted value or error to its neuron: a neuron of this library takes it without a message
    /// object, any other neuron (a remote one, for example) gets the message as before
    /// </summary>
    internal static class Deliver
    {
        public static void Signal(INeuron neuron, Quad value, bool shouldActivate, bool clearValue)
        {
            if (neuron is BaseNeuron local)
            {
                local.Receive(value, shouldActivate, clearValue);
                return;
            }

            neuron.Propagate(new NeuronPropagateEventArgs(value) { ShouldActivate = shouldActivate, ClearValue = clearValue });
        }

        public static void Error(INeuron neuron, Quad errorSignal, Quad weightedSignal, bool shouldActivate)
        {
            if (neuron == null) return;
            if (neuron is BaseNeuron local)
            {
                local.ReceiveError(errorSignal, weightedSignal, shouldActivate);
                return;
            }

            neuron.Backpropagate(new BackpropagateEventArgs(errorSignal, weightedSignal, null) { ShouldActivate = shouldActivate });
        }
    }
}
