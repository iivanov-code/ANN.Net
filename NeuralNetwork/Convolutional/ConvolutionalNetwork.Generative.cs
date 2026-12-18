using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Generative;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    internal sealed partial class ConvolutionalNetwork : IGradientProbeSource
    {
        public IVectorNetwork CreateGradientProbe()
        {
            var context = new ReplicaContext();
            return new GradientProbe(new ConvolutionalNetwork(this, context), context);
        }

        public IEnumerable<TensorValues> GenerativeTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new ConvolutionalNetwork(this, context);
            return context.Links.Select(x => x.Values).ToList();
        }
    }
}
