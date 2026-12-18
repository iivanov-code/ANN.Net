using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Generative;
using ANN.Net.Optimizers;

namespace ANN.Net.Matrix
{
    internal sealed partial class MatrixNetwork : IGradientProbeSource
    {
        public IVectorNetwork CreateGradientProbe()
        {
            var context = new ReplicaContext();
            return new GradientProbe(Replicate(context), context);
        }

        public IEnumerable<TensorValues> GenerativeTensors()
        {
            foreach (MatrixLayer layer in Layers)
            {
                Quad[] weights = layer.Weights;
                yield return () => weights;
                if (layer.Bias is Quad[] bias) yield return () => bias;
            }
        }
    }
}
