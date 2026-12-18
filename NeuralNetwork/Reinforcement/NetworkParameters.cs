using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Optimizers;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Copies or blends the trainable values of one network into another of the same architecture, for target
    /// networks (DQN) and frozen reference policies. Supports matrix, convolutional, transformer, recurrent,
    /// encoder-decoder and graph neural networks and transformers seen as vector networks; batch normalization's running
    /// averages and optimizer states are not copied
    /// </summary>
    public static class NetworkParameters
    {
        /// <summary>
        /// target ← source, value by value
        /// </summary>
        public static void Copy(IVectorNetwork source, IVectorNetwork target) => Blend(Tensors(source), Tensors(target), 1);

        /// <inheritdoc cref="Copy(IVectorNetwork, IVectorNetwork)"/>
        public static void Copy(ISequenceNetwork source, ISequenceNetwork target) => Blend(Tensors(source), Tensors(target), 1);

        /// <summary>
        /// Polyak averaging: target ← τ source + (1 - τ) target, value by value
        /// </summary>
        public static void Blend(IVectorNetwork source, IVectorNetwork target, float rate) => Blend(Tensors(source), Tensors(target), rate);

        /// <inheritdoc cref="Blend(IVectorNetwork, IVectorNetwork, float)"/>
        public static void Blend(ISequenceNetwork source, ISequenceNetwork target, float rate) => Blend(Tensors(source), Tensors(target), rate);

        /// <summary>
        /// Every trainable value of the network, in a fixed order
        /// </summary>
        public static Quad[] Get(IVectorNetwork network) => Flatten(Tensors(network));

        /// <inheritdoc cref="Get(IVectorNetwork)"/>
        public static Quad[] Get(ISequenceNetwork network) => Flatten(Tensors(network));

        private static Quad[] Flatten(List<TensorValues> tensors)
        {
            var values = new List<Quad>();
            foreach (TensorValues tensor in tensors) values.AddRange(tensor().ToArray());
            return values.ToArray();
        }

        private static void Blend(List<TensorValues> source, List<TensorValues> target, float rate)
        {
            if (!(rate >= 0 && rate <= 1)) throw new ArgumentOutOfRangeException(nameof(rate), rate, "Must be between 0 and 1");
            if (source.Count != target.Count) throw new ArgumentException("The networks have different architectures", nameof(target));

            for (int t = 0; t < source.Count; t++)
            {
                Span<Quad> from = source[t]();
                Span<Quad> to = target[t]();
                if (from.Length != to.Length) throw new ArgumentException("The networks have different architectures", nameof(target));
                if (from == to) continue;

                for (int i = 0; i < from.Length; i++) to[i] = rate == 1 ? from[i] : (Quad)((rate * (double)from[i]) + ((1 - rate) * (double)to[i]));
            }
        }

        private static List<TensorValues> Tensors(object network)
        {
            ArgumentNullException.ThrowIfNull(network);
            switch (network)
            {
                case Matrix.MatrixNetwork matrix:
                    var tensors = new List<TensorValues>();
                    foreach (Matrix.MatrixLayer layer in matrix.Layers)
                    {
                        Quad[] weights = layer.Weights;
                        tensors.Add(() => weights);
                        if (layer.Bias != null)
                        {
                            Quad[] bias = layer.Bias;
                            tensors.Add(() => bias);
                        }
                    }

                    return tensors;
                case Convolutional.ConvolutionalNetwork convolutional:
                    ReplicaContext context = ReplicaContext.ForEnumeration();
                    foreach (Convolutional.IConvolutionalLayer layer in convolutional.Layers) _ = layer.Replicate(context);
                    return Links(context);
                case Transformers.TransformerNetwork transformer:
                    return Links(transformer.EnumerateTensors());
                case Transformers.EncoderDecoderNetwork encoderDecoder:
                    return Links(encoderDecoder.EnumerateTensors());
                case Recurrent.RecurrentNetwork recurrent:
                    return Links(recurrent.EnumerateTensors());
                case GraphNeural.GraphNeuralNetwork graph:
                    return Links(graph.EnumerateTensors());
                case Nested.SequenceVectorNetwork sequence:
                    return Links(sequence.Network.EnumerateTensors());
                default:
                    throw new NotSupportedException($"Cannot reach the parameters of a {network.GetType().Name}");
            }
        }

        private static List<TensorValues> Links(ReplicaContext context) => context.Links.Select(x => x.Values).ToList();
    }
}
