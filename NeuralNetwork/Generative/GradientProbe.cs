using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Nested;
using ANN.Net.Optimizers;

namespace ANN.Net.Generative
{
    /// <summary>
    /// A network that passes gradients back to its input without learning: a training replica of a matrix or
    /// convolutional network that shares its weights, whose optimizers only collect the gradients, which are thrown away
    /// after every backpropagation. Neither the weights nor the state of the optimizers (Adam moments, step counts) nor
    /// the running averages of batch normalization change. The dropout of the replica replays the same masks
    /// </summary>
    internal sealed class GradientProbe : IVectorNetwork
    {
        private readonly IVectorNetwork replica;
        private readonly ReplicaContext context;

        public GradientProbe(IVectorNetwork replica, ReplicaContext context)
        {
            this.replica = replica;
            this.context = context;
        }

        public int InputSize => replica.InputSize;

        public int OutputSize => replica.OutputSize;

        public long ParameterCount => 0;

        public ICollection<LearningRateOptimizer> Optimizers { get; } = new List<LearningRateOptimizer>();

        public Quad[] Propagate(params Quad[] values) => replica.Propagate(values);

        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            try
            {
                return replica.BackpropagateGradient(outputGradients);
            }
            finally
            {
                foreach (var link in context.Links) link.Collector.ClearCollected();
                foreach (Action reset in context.Resetters) reset();
            }
        }
    }

    /// <summary>
    /// Implemented by the networks a GAN can pass gradients through without training them
    /// </summary>
    internal interface IGradientProbeSource
    {
        /// <summary>
        /// A network that computes as this one, with the same weights, and passes gradients without changing anything
        /// </summary>
        IVectorNetwork CreateGradientProbe();

        /// <summary>
        /// Every trainable array, for clipping the weights of a Wasserstein critic
        /// </summary>
        IEnumerable<TensorValues> GenerativeTensors();
    }

    internal static class GenerativeNetworks
    {
        /// <summary>
        /// A network that passes gradients through <paramref name="network"/> without changing it: matrix and
        /// convolutional networks, and nested networks of those
        /// </summary>
        public static IVectorNetwork Probe(IVectorNetwork network)
        {
            switch (network)
            {
                case IGradientProbeSource source:
                    return source.CreateGradientProbe();

                case LatentSampler sampler:
                    // no weights to keep
                    return sampler;

                case NestedNetwork nested:
                    var settings = new NestedNetworkSettings { InputSize = nested.InputSize, LossType = nested.LossType, LossOptions = nested.LossOptions };
                    foreach (var (id, inner, inputs, combination) in nested.NodeList)
                    {
                        settings.Nodes.Add(new NestedNode { Id = id, Network = Probe(inner), Inputs = inputs.ToList(), Combination = combination });
                    }

                    foreach (uint output in nested.OutputIds) settings.Outputs.Add(output);
                    return NestedNetwork.Build(settings);

                default:
                    throw new NotSupportedException(
                        $"Gradients cannot pass through a {network?.GetType().Name ?? "null"} without training it; use a matrix (BuildMatrixFFN), convolutional or nested network of those");
            }
        }

        /// <summary>
        /// Every trainable array of the network
        /// </summary>
        public static IEnumerable<TensorValues> Tensors(IVectorNetwork network)
        {
            return network switch
            {
                IGradientProbeSource source => source.GenerativeTensors(),
                LatentSampler => Enumerable.Empty<TensorValues>(),
                NestedNetwork nested => nested.NodeList.SelectMany(x => Tensors(x.Network)).ToList(),
                _ => throw new NotSupportedException($"The weights of a {network?.GetType().Name ?? "null"} cannot be reached")
            };
        }

        /// <summary>
        /// The values followed by every one of <paramref name="extra"/> repeated <paramref name="repeat"/> times: once
        /// for vectors, over a whole channel of an image
        /// </summary>
        public static Quad[] Append(ReadOnlySpan<Quad> values, ReadOnlySpan<Quad> extra, int repeat)
        {
            var result = new Quad[values.Length + (extra.Length * repeat)];
            values.CopyTo(result);
            int position = values.Length;
            foreach (Quad value in extra)
            {
                result.AsSpan(position, repeat).Fill(value);
                position += repeat;
            }

            return result;
        }

        /// <summary>
        /// One-hot values of a label; all 0 for no label
        /// </summary>
        public static Quad[] OneHot(int? label, int classes)
        {
            var values = new Quad[classes];
            if (label is int index) values[index] = 1;
            return values;
        }

        public static void CheckLabel(int? label, int classes, string name)
        {
            if (label == null) return;
            if (classes == 0) throw new ArgumentException("An unconditional model takes no labels", name);
            if (label < 0 || label >= classes) throw new ArgumentOutOfRangeException(name, label, $"Labels are from 0 to {classes - 1}");
        }

        /// <summary>
        /// A value from N(0, 1) by the Box-Muller transform
        /// </summary>
        public static double NextNormal(Random random)
        {
            double u = 1 - random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble());
        }

        public static void Shuffle(int[] order, Random random)
        {
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        public static void CheckTraining(int count, IReadOnlyList<int> labels, GenerativeTrainingOptions options)
        {
            if (count == 0) throw new ArgumentException("No training data", nameof(count));
            if (labels != null && labels.Count != count) throw new ArgumentException("Every sample needs a label", nameof(labels));
            if (options.Epochs < 1) throw new ArgumentOutOfRangeException(nameof(options), options.Epochs, "At least one epoch");
            if (options.BatchSize < 1) throw new ArgumentOutOfRangeException(nameof(options), options.BatchSize, "At least one sample per batch");
        }
    }
}
