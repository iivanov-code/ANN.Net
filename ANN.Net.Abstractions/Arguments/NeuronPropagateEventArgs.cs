using System;

namespace ANN.Net.Abstractions.Arguments
{
    /// <summary>
    /// One value travelling between two neurons. The value is kept in a field; <see cref="Values"/>, a one-element
    /// array, is only created when it is read, since a network sends one of these messages per synapse. Writing
    /// Values[0] still changes <see cref="Value"/>
    /// </summary>
    public class NeuronPropagateEventArgs : PropagateEventArgs
    {
        private Quad value;
        private Quad[] values;

        public NeuronPropagateEventArgs()
        {
            this.ShouldActivate = true;
        }

        public NeuronPropagateEventArgs(Quad value)
             : this()
        {
            this.value = value;
        }

        public override Quad[] Values
        {
            get => this.values ??= new[] { this.value };
            set
            {
                if (value == null || value.Length != 1) throw new ArgumentException("A neuron message holds exactly one value", nameof(value));
                this.values = value;
            }
        }

        public bool ShouldActivate { get; set; }

        public Quad Value
        {
            get => this.values == null ? this.value : this.values[0];
            set
            {
                if (this.values == null) this.value = value;
                else this.values[0] = value;
            }
        }

        public NeuronPropagateEventArgs ApplyWeight(Quad multiplier)
        {
            Value *= multiplier;
            return this;
        }

        public NeuronPropagateEventArgs SumValue(Quad value)
        {
            Value += value;
            return this;
        }
    }
}
