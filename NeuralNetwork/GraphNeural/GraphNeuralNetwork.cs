using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;
using ANN.Net.Utils;

namespace ANN.Net.GraphNeural
{
    /// <summary>
    /// Graph layers, each followed by the activation and dropout, then an optional readout over the nodes and a linear
    /// output layer (with soft-max)
    /// </summary>
    internal sealed class GraphNeuralNetwork : IGraphNeuralNetwork, ITrainingMode
    {
        private const double LOG_EPSILON = 1e-7;

        private readonly GraphNeuralNetworkSettings settings;
        private readonly IGraphLayer[] layers;
        private readonly Dropout[] dropouts;
        private readonly IActivationFunction activation;
        private readonly LinearProjection outputProjection;
        private readonly Convolutional.NetworkMode mode;

        private BatchTrainer<GraphNeuralNetwork> trainer;
        private Quad[][][] lastPreActivations;
        private Quad[][] lastNodes;

        public GraphNeuralNetwork(GraphNeuralNetworkSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            Validate(settings);

            this.settings = settings;
            this.mode = new Convolutional.NetworkMode();
            this.Optimizers = new List<LearningRateOptimizer>();
            this.activation = NetworkUtils.GetActivation(settings.ActivationType);
            using IDisposable seed = NetworkUtils.SeedRandom(settings.Seed);

            this.layers = new IGraphLayer[settings.LayersCount];
            for (int l = 0; l < this.layers.Length; l++)
            {
                int inputs = l == 0 ? settings.InputDimension : settings.HiddenDimension;
                this.layers[l] = settings.LayerType switch
                {
                    GraphLayerType.Convolution => new GraphConvolutionLayer(inputs, settings.HiddenDimension, settings.OptimizerType,
                                                                            settings.InitializationType, this.Optimizers),
                    GraphLayerType.Sage => new GraphSageLayer(inputs, settings.HiddenDimension, settings.OptimizerType, settings.InitializationType,
                                                              this.Optimizers),
                    _ => new GraphAttentionLayer(inputs, settings.HiddenDimension, settings.HeadsCount, settings.OptimizerType,
                                                 settings.InitializationType, this.Optimizers)
                };
            }

            this.outputProjection = new LinearProjection(settings.HiddenDimension, settings.OutputDimension, settings.OptimizerType,
                                                         settings.InitializationType, this.Optimizers);
            this.dropouts = this.layers.Select(_ => Dropout.Create(settings.Dropout)).ToArray();
        }

        private GraphNeuralNetwork(GraphNeuralNetwork master, ReplicaContext context)
        {
            this.settings = master.settings;
            this.mode = master.mode;
            this.Optimizers = new List<LearningRateOptimizer>();
            this.activation = NetworkUtils.GetActivation(master.settings.ActivationType);
            this.layers = context.Named("layers", () => master.layers.Select((x, l) => context.Named(l.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                                                                                    () => x.Replicate(context))).ToArray());
            this.outputProjection = context.Named("head", () => master.outputProjection.Replicate(context));
            this.dropouts = master.dropouts.Select(x => x?.Replicate(context)).ToArray();
        }

        internal GraphNeuralNetworkSettings Settings => this.settings;

        internal IReadOnlyList<IGraphLayer> Layers => this.layers;

        internal LinearProjection OutputProjection => this.outputProjection;

        /// <summary>
        /// Every trainable tensor and dropout, in a fixed order; see <see cref="ReplicaContext.ForEnumeration"/>
        /// </summary>
        /// <summary>
        /// Every trainable tensor: "layers.i..." and "head.weights", "head.biases"
        /// </summary>
        public IReadOnlyList<INetworkTensor> Tensors => FineTuning.NetworkTensor.From(this.EnumerateTensors());

        internal ReplicaContext EnumerateTensors()
        {
            ReplicaContext context = ReplicaContext.ForEnumeration();
            _ = new GraphNeuralNetwork(this, context);
            return context;
        }

        public bool Training
        {
            get => this.mode.Training;
            set => this.mode.Training = value;
        }

        public Quad[][] Values { get; private set; }

        public Quad[][] Errors { get; private set; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public int InputDimension => this.settings.InputDimension;

        public int OutputDimension => this.settings.OutputDimension;

        public GraphReadout Readout => this.settings.Readout;

        public bool OutputApplySoftMax => this.settings.OutputApplySoftMax;

        public Quad[][] Propagate(GraphData graph)
        {
            GraphStructure structure = GraphStructure.Build(graph, this.settings.InputDimension);

            Quad[][] hidden = graph.NodeFeatures;
            this.lastPreActivations = new Quad[this.layers.Length][][];
            for (int l = 0; l < this.layers.Length; l++)
            {
                Quad[][] preActivations = this.layers[l].Propagate(structure, hidden);
                this.lastPreActivations[l] = preActivations;
                hidden = preActivations.Select(row => row.Select(x => this.activation.Activation(ref x)).ToArray()).ToArray();
                if (this.dropouts[l] != null) hidden = this.dropouts[l].Apply(hidden, this.mode.Training);
            }

            this.lastNodes = hidden;
            Quad[][] outputs = this.outputProjection.Propagate(this.settings.Readout == GraphReadout.Nodes ? hidden : new[] { this.Pool(hidden) });
            if (this.settings.OutputApplySoftMax)
            {
                foreach (Quad[] output in outputs) TransformerUtils.SoftMax(output);
            }

            this.Values = outputs;
            return outputs;
        }

        public Quad Backpropagate(Quad[][] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (targets.Length != this.Values.Length)
                throw new ArgumentException($"Expected {this.Values.Length} targets but found {targets.Length}", nameof(targets));

            Quad totalError = 0;
            var errors = new Quad[targets.Length][];
            for (int t = 0; t < targets.Length; t++)
            {
                errors[t] = new Quad[this.settings.OutputDimension];
                if (targets[t] == null) continue;
                if (targets[t].Length != this.settings.OutputDimension)
                    throw new ArgumentException($"Expected targets of size {this.settings.OutputDimension} but found {targets[t].Length}", nameof(targets));

                for (int i = 0; i < errors[t].Length; i++)
                {
                    Quad predicted = this.Values[t][i], target = targets[t][i];

                    // the gradient of both the squared error on a linear output and the cross entropy on a soft-max output
                    errors[t][i] = predicted - target;
                    totalError += this.settings.OutputApplySoftMax
                        ? (Quad)(-target * Math.Log(Math.Max(predicted, LOG_EPSILON)))
                        : (predicted - target) * (predicted - target) / 2;
                }
            }

            this.Errors = errors;
            this.BackpropagateLayers(errors);
            return totalError;
        }

        /// <summary>
        /// Takes the gradient of the loss with respect to the outputs (before a soft-max), updates the weights and
        /// returns the gradient with respect to the node features
        /// </summary>
        internal Quad[][] BackpropagateGradient(Quad[][] outputGradients)
        {
            ArgumentNullException.ThrowIfNull(outputGradients);
            if (this.Values == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            this.Errors = outputGradients;
            return this.BackpropagateLayers(outputGradients);
        }

        public Quad TrainBatch(IReadOnlyList<GraphData> graphs, IReadOnlyList<Quad[][]> targets, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(graphs);
            ArgumentNullException.ThrowIfNull(targets);
            if (graphs.Count != targets.Count) throw new ArgumentException("Every graph needs targets", nameof(targets));

            this.trainer ??= new BatchTrainer<GraphNeuralNetwork>(context => new GraphNeuralNetwork(this, context));
            return this.trainer.Train(graphs.Count, options, (replica, i) =>
            {
                replica.Propagate(graphs[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        private Quad[][] BackpropagateLayers(Quad[][] errors)
        {
            Quad[][] outputGradients = this.outputProjection.Backpropagate(errors);
            Quad[][] gradients = this.settings.Readout == GraphReadout.Nodes ? outputGradients : this.Unpool(outputGradients[0]);

            for (int l = this.layers.Length - 1; l >= 0; l--)
            {
                if (this.dropouts[l] != null) gradients = this.dropouts[l].Backpropagate(gradients);
                Quad[][] preActivations = this.lastPreActivations[l];
                for (int i = 0; i < gradients.Length; i++)
                {
                    for (int k = 0; k < gradients[i].Length; k++) gradients[i][k] *= this.activation.Derivative(preActivations[i][k]);
                }

                gradients = this.layers[l].Backpropagate(gradients);
            }

            return gradients;
        }

        private Quad[] Pool(Quad[][] nodes)
        {
            int width = nodes[0].Length;
            var pooled = new Quad[width];
            if (this.settings.Readout == GraphReadout.Max)
            {
                for (int k = 0; k < width; k++) pooled[k] = nodes.Max(x => x[k]);
                return pooled;
            }

            foreach (Quad[] node in nodes) VectorMath.Axpy((Quad)1, node, pooled);
            if (this.settings.Readout == GraphReadout.Mean)
            {
                for (int k = 0; k < width; k++) pooled[k] /= nodes.Length;
            }

            return pooled;
        }

        /// <summary>
        /// The gradient of the pooled vector spread over the nodes it came from
        /// </summary>
        private Quad[][] Unpool(Quad[] gradient)
        {
            Quad[][] nodes = this.lastNodes;
            Quad[][] gradients = TransformerUtils.CreateSequence(nodes.Length, gradient.Length);
            for (int k = 0; k < gradient.Length; k++)
            {
                switch (this.settings.Readout)
                {
                    case GraphReadout.Max:
                        int winner = 0;
                        for (int i = 1; i < nodes.Length; i++)
                        {
                            if (nodes[i][k] > nodes[winner][k]) winner = i;
                        }

                        gradients[winner][k] = gradient[k];
                        break;

                    case GraphReadout.Mean:
                        for (int i = 0; i < nodes.Length; i++) gradients[i][k] = gradient[k] / nodes.Length;
                        break;

                    default:
                        for (int i = 0; i < nodes.Length; i++) gradients[i][k] = gradient[k];
                        break;
                }
            }

            return gradients;
        }

        private static void Validate(GraphNeuralNetworkSettings settings)
        {
            if (settings.InputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.InputDimension));
            if (settings.HiddenDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.HiddenDimension));
            if (settings.LayersCount < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.LayersCount));
            if (settings.OutputDimension < 1) throw new ArgumentException("Must be greater than 0", nameof(settings.OutputDimension));
            if (!Enum.IsDefined(settings.LayerType)) throw new ArgumentException("Invalid value", nameof(settings.LayerType));
            if (!Enum.IsDefined(settings.Readout)) throw new ArgumentException("Invalid value", nameof(settings.Readout));
            if (!(settings.Dropout >= 0 && settings.Dropout < 1)) throw new ArgumentException("Must be in [0, 1)", nameof(settings.Dropout));
            if (settings.LayerType == GraphLayerType.Attention && (settings.HeadsCount < 1 || settings.HiddenDimension % settings.HeadsCount != 0))
                throw new ArgumentException("The hidden dimension must be divisible by the heads count", nameof(settings.HeadsCount));
        }
    }
}
