using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// File contents of a saved network. Neurons and synapses refer to each other by their index in
    /// <see cref="Neurons"/> and <see cref="Synapses"/>, so the file does not depend on neuron ids being unique
    /// </summary>
    internal sealed class NetworkDocument
    {
        public string Format { get; set; }

        public int Version { get; set; }

        public NetworkKind Kind { get; set; }

        public LossFunctionTypes LossType { get; set; }

        /// <summary>
        /// Parameters of the loss; absent for the defaults
        /// </summary>
        public LossOptions LossOptions { get; set; }

        public bool ShouldNormalize { get; set; }

        /// <summary>
        /// [min, max] of every input/output value, used when <see cref="ShouldNormalize"/> is set
        /// </summary>
        public List<float[]> MinMaxValues { get; set; }

        public bool OutputApplySoftMax { get; set; }

        /// <summary>
        /// The soft-max of <see cref="OutputApplySoftMax"/>; files without it divide by the sum
        /// </summary>
        public SoftMaxType SoftMaxType { get; set; }

        /// <summary>
        /// Layered network saved from a matrix network (<c>NetworkFactory.BuildMatrixFFN</c>); it loads as one again
        /// </summary>
        public bool? Matrix { get; set; }

        /// <summary>
        /// Dropout of the hidden layers of a matrix network, layer by layer (null for a layer without), or null when
        /// no layer has dropout
        /// </summary>
        public List<DropoutDocument> Dropout { get; set; }

        /// <summary>
        /// Matrix networks saved with their optimizer state during quantization-aware training: the format the weight
        /// matrices are rounded to and, per layer, the full-precision master copies of the weights (null for a layer
        /// that is not rounded)
        /// </summary>
        public QuantizationFormat? Quantization { get; set; }

        public List<float[]> MasterWeights { get; set; }

        /// <summary>
        /// Names of the frozen tensors of a matrix network; null when every tensor trains
        /// </summary>
        public List<string> FrozenTensors { get; set; }

        /// <summary>
        /// The LoRA adapters of a matrix network, or null
        /// </summary>
        public LoraSettings Lora { get; set; }

        /// <summary>
        /// A and B of every adapted layer of a matrix network, in layer order
        /// </summary>
        public List<ParametersDocument> LoraTensors { get; set; }

        public List<int> InputLayer { get; set; } = new List<int>();

        public List<List<int>> HiddenLayers { get; set; } = new List<List<int>>();

        public List<int> OutputLayer { get; set; } = new List<int>();

        public List<NeuronDocument> Neurons { get; set; } = new List<NeuronDocument>();

        /// <summary>
        /// Every synapse, in the order of the output synapses of the neurons
        /// </summary>
        public List<SynapseDocument> Synapses { get; set; } = new List<SynapseDocument>();

        public List<SharedWeightDocument> SharedWeights { get; set; }

        /// <summary>
        /// Shape of a graph network built by <c>NetworkFactory.BuildKan</c>, which loads as a Kolmogorov-Arnold network again
        /// </summary>
        public Kan.KanDocument Kan { get; set; }

        /// <summary>
        /// Layers of a <see cref="NetworkKind.Convolutional"/> network
        /// </summary>
        public ConvolutionalDocument Convolutional { get; set; }

        /// <summary>
        /// Nodes of a <see cref="NetworkKind.Nested"/> network
        /// </summary>
        public NestedDocument Nested { get; set; }

        /// <summary>
        /// Gate and experts of a <see cref="NetworkKind.MixtureOfExperts"/> network
        /// </summary>
        public MixtureOfExpertsDocument MixtureOfExperts { get; set; }

        /// <summary>
        /// Weights and settings of a <see cref="NetworkKind.RestrictedBoltzmannMachine"/>
        /// </summary>
        public BoltzmannDocument Boltzmann { get; set; }

        /// <summary>
        /// Weights, patterns and settings of a <see cref="NetworkKind.Hopfield"/> network
        /// </summary>
        public HopfieldDocument Hopfield { get; set; }

        /// <summary>
        /// Grid, prototypes and labels of a <see cref="NetworkKind.SelfOrganizingMap"/>
        /// </summary>
        public SelfOrganizingMapDocument SelfOrganizingMap { get; set; }
    }

    internal enum NetworkKind
    {
        /// <summary>
        /// Layered network from <c>NetworkFactory.BuildFFN</c>
        /// </summary>
        Layered = 0,

        /// <summary>
        /// Free-form network from <c>NetworkFactory.BuildGraph</c>
        /// </summary>
        Graph = 1,

        /// <summary>
        /// Convolutional network from <c>NetworkFactory.BuildConvolutional</c>; stored in <see cref="NetworkDocument.Convolutional"/>
        /// </summary>
        Convolutional = 2,

        /// <summary>
        /// Network of networks from <c>NetworkFactory.BuildNested</c>; stored in <see cref="NetworkDocument.Nested"/>
        /// </summary>
        Nested = 3,

        /// <summary>
        /// Mixture of experts from <c>NetworkFactory.BuildMixtureOfExperts</c>; stored in <see cref="NetworkDocument.MixtureOfExperts"/>
        /// </summary>
        MixtureOfExperts = 4,

        /// <summary>
        /// Restricted Boltzmann machine from <c>NetworkFactory.BuildRestrictedBoltzmannMachine</c>; stored in <see cref="NetworkDocument.Boltzmann"/>
        /// </summary>
        RestrictedBoltzmannMachine = 5,

        /// <summary>
        /// Classic or modern Hopfield network or Hopfield layer; stored in <see cref="NetworkDocument.Hopfield"/>
        /// </summary>
        Hopfield = 6,

        /// <summary>
        /// Self-organizing map from <c>NetworkFactory.BuildSelfOrganizingMap</c>; stored in <see cref="NetworkDocument.SelfOrganizingMap"/>
        /// </summary>
        SelfOrganizingMap = 7
    }

    internal sealed class NeuronDocument
    {
        public uint Id { get; set; }

        public NodeType Type { get; set; }

        public ActivationTypes Activation { get; set; }

        /// <summary>
        /// Output neurons only: whether the activation is applied (it is not when the network applies soft-max)
        /// </summary>
        public bool? ApplyActivation { get; set; }

        /// <summary>
        /// Indexes of the input synapses in the order the neuron holds them
        /// </summary>
        public List<int> Inputs { get; set; }
    }

    internal sealed class SynapseDocument
    {
        /// <summary>
        /// Connection id of a graph network
        /// </summary>
        public uint? Id { get; set; }

        public int From { get; set; }

        public int To { get; set; }

        public float Weight { get; set; }

        public bool Recurrent { get; set; }

        public OptimizerTypes Optimizer { get; set; }

        public float? LearningRate { get; set; }

        /// <summary>
        /// Decoupled weight decay of the optimizer, when it is not the default of its type
        /// </summary>
        public float? WeightDecay { get; set; }

        /// <summary>
        /// Lookahead of the optimizer, when it has it
        /// </summary>
        public LookaheadDocument Lookahead { get; set; }

        /// <summary>
        /// What the optimizer remembers between steps, when the file is a checkpoint
        /// </summary>
        public Optimizers.OptimizerState State { get; set; }

        /// <summary>
        /// Index in <see cref="NetworkDocument.SharedWeights"/> for a synapse that shares its weight; its own
        /// <see cref="Weight"/>, <see cref="Optimizer"/> and <see cref="LearningRate"/> are then ignored
        /// </summary>
        public int? SharedWeight { get; set; }

        /// <summary>
        /// True for a synapse whose weight does not train (<c>GraphConnection.Trainable</c> false); absent otherwise
        /// </summary>
        public bool? Fixed { get; set; }
    }

    /// <summary>
    /// Weight used by several synapses (convolutional layers)
    /// </summary>
    internal sealed class SharedWeightDocument
    {
        public float Weight { get; set; }

        public OptimizerTypes Optimizer { get; set; }

        public float? LearningRate { get; set; }

        /// <summary>
        /// Decoupled weight decay of the optimizer, when it is not the default of its type
        /// </summary>
        public float? WeightDecay { get; set; }

        /// <summary>
        /// Lookahead of the optimizer, when it has it
        /// </summary>
        public LookaheadDocument Lookahead { get; set; }

        /// <summary>
        /// What the optimizer remembers between steps, when the file is a checkpoint
        /// </summary>
        public Optimizers.OptimizerState State { get; set; }
    }

    /// <summary>
    /// The Lookahead settings of an optimizer
    /// </summary>
    internal sealed class LookaheadDocument
    {
        public int Steps { get; set; }

        public float Alpha { get; set; }
    }

    internal sealed class DropoutDocument
    {
        public float Rate { get; set; }

        /// <summary>
        /// Seed of the dropout masks
        /// </summary>
        public ulong Seed { get; set; }

        /// <summary>
        /// Training propagations so far, which pick the next mask; null for none
        /// </summary>
        public ulong? Position { get; set; }

        /// <summary>
        /// Positions of the training replicas of mini-batches, by replica; null before the first batch
        /// </summary>
        public List<ulong> Replicas { get; set; }
    }
}
