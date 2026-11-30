using System;
using ANN.Net.Abstractions.Arguments;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Synapses;

namespace ANN.Net.Abstractions.Collections
{
    public class Synapses : SynapseCollection<ISynapse>, ISynapses
    {
        public Synapses()
             : base()
        { }

        public Synapses(Action<NeuronPropagateEventArgs> receivingFunc)
             : base()
        {
            this.sendPropagateValue = receivingFunc;
        }

        public Synapses(Action<BackpropagateEventArgs> receivingFunc)
            : base()
        {
            this.sendBackpropagateValue = receivingFunc;
        }

        private object padlock = new object();
        private Action<NeuronPropagateEventArgs> sendPropagateValue;
        private Action<BackpropagateEventArgs> sendBackpropagateValue;

        public void PropagateForEach(NeuronPropagateEventArgs value)
        {
            foreach (var synapse in this.list)
            {
                synapse.Propagate(value);
            }
        }

        public void BackpropagateForEach(BackpropagateEventArgs errorSignal)
        {
            foreach (var synapse in this.list)
            {
                synapse.Backpropagate(errorSignal);
            }
        }

        /// <summary>
        /// Adds one incoming weighted value. Once every synapse has delivered, the sum is handed
        /// to the neuron and the collection is reset for the next propagation
        /// </summary>
        public void AccountSignal(NeuronPropagateEventArgs value)
        {
            ArgumentNullException.ThrowIfNull(value);
            AccountSignal(value.Value, value.ShouldActivate, value.ClearValue);
        }

        /// <summary>
        /// <see cref="AccountSignal(NeuronPropagateEventArgs)"/> without a message object, for synapses that deliver
        /// their weighted value directly
        /// </summary>
        public void AccountSignal(Quad value, bool shouldActivate, bool clearValue)
        {
            lock (padlock)
            {
                Value += value;

                checked
                {
                    activatedCount++;
                }

                if (activatedCount == this.list.Count)
                {
                    activatedCount = 0;
                    Quad sum = Value;
                    Value = 0;

                    sendPropagateValue(new NeuronPropagateEventArgs(sum)
                    {
                        ShouldActivate = shouldActivate,
                        ClearValue = clearValue
                    });
                }
            }
        }

        /// <summary>
        /// Adds one incoming weighted error. Once every forward synapse has delivered, the sum is handed
        /// to the neuron and the collection is reset for the next backpropagation
        /// </summary>
        public void AccumulateError(BackpropagateEventArgs errorSignal)
        {
            ArgumentNullException.ThrowIfNull(errorSignal);
            AccumulateError(errorSignal.ErrorWeightedSignal, errorSignal.ShouldActivate);
        }

        /// <summary>
        /// <see cref="AccumulateError(BackpropagateEventArgs)"/> without a message object, for synapses that deliver
        /// their weighted error directly
        /// </summary>
        public void AccumulateError(float weightedSignal, bool shouldActivate)
        {
            lock (padlock)
            {
                Value += weightedSignal;

                checked
                {
                    activatedCount++;
                }

                if (activatedCount + recurrentCount == this.list.Count)
                {
                    activatedCount = 0;
                    Quad sum = Value;
                    Value = 0;

                    sendBackpropagateValue(new BackpropagateEventArgs(sum)
                    {
                        ShouldActivate = shouldActivate
                    });
                }
            }
        }
    }
}
