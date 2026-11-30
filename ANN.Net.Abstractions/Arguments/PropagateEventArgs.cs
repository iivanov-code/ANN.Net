using System;

namespace ANN.Net.Abstractions.Arguments
{
    public class PropagateEventArgs : EventArgs
    {
        /// <summary>
        /// For derived types that keep their values themselves
        /// </summary>
        protected PropagateEventArgs()
        {
        }

        public PropagateEventArgs(int count)
        {
            Values = new Quad[count];
        }

        public PropagateEventArgs(Quad[] values)
        {
            Values = values;
        }

        public bool ClearValue { get; set; }
        public virtual Quad[] Values { get; set; }
    }
}
