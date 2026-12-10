using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Settings of a graph neural network; see <see cref="Interfaces.IGraphNeuralNetwork"/>
    /// </summary>
    public class GraphNeuralNetworkSettings
    {
        /// <summary>
        /// Features of every node
        /// </summary>
        public ushort InputDimension { get; set; }

        /// <summary>
        /// Features every graph layer gives every node
        /// </summary>
        public ushort HiddenDimension { get; set; }

        /// <summary>
        /// Graph layers, each followed by the activation and dropout; a node sees the nodes up to this many edges away
        /// </summary>
        public ushort LayersCount { get; set; }

        /// <summary>
        /// Size of every output vector, computed by a linear layer from the last graph layer (or its readout)
        /// </summary>
        public ushort OutputDimension { get; set; }

        [DefaultValue(GraphLayerType.Convolution)]
        public GraphLayerType LayerType { get; set; }

        /// <summary>
        /// Attention heads of <see cref="GraphLayerType.Attention"/> layers; HiddenDimension must be divisible by it
        /// </summary>
        [DefaultValue(1)]
        public ushort HeadsCount { get; set; } = 1;

        [DefaultValue(GraphReadout.Nodes)]
        public GraphReadout Readout { get; set; }

        [DefaultValue(ActivationTypes.RELU)]
        public ActivationTypes ActivationType { get; set; } = ActivationTypes.RELU;

        public bool OutputApplySoftMax { get; set; }

        [DefaultValue(OptimizerTypes.Normal)]
        public OptimizerTypes OptimizerType { get; set; }

        [DefaultValue(WeightInitType.Xavier)]
        public WeightInitType InitializationType { get; set; }

        public int? Seed { get; set; }

        /// <summary>
        /// Inverted dropout of the node features after every graph layer while the network trains; 0 turns it off
        /// </summary>
        public float Dropout { get; set; }
    }
}
