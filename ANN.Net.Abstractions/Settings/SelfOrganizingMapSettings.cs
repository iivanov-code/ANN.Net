using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A self-organizing map (Kohonen 1982): a <see cref="Width"/> x <see cref="Height"/> grid of nodes, each with a
    /// prototype of <see cref="InputSize"/> values. Training moves the node nearest to every input, and its grid
    /// neighbours, towards that input, so neighbouring nodes come to stand for similar inputs
    /// </summary>
    public class SelfOrganizingMapSettings
    {
        public int InputSize { get; set; }

        public int Width { get; set; } = 10;

        public int Height { get; set; } = 10;

        public SomTopology Topology { get; set; } = SomTopology.Rectangular;

        /// <summary>
        /// Wraps the grid around at its edges (a torus), so no node lies at a border; a hexagonal torus needs an even height
        /// </summary>
        public bool Toroidal { get; set; }

        public SomNeighborhood Neighborhood { get; set; } = SomNeighborhood.Gaussian;

        /// <summary>
        /// Neighbourhood radius σ at the start of training, in grid steps; 0 means half the larger side of the grid
        /// </summary>
        public float InitialRadius { get; set; }

        /// <summary>
        /// Neighbourhood radius at the end of training
        /// </summary>
        public float FinalRadius { get; set; } = 0.5f;

        /// <summary>
        /// Learning rate of online training at the start; batch training needs none
        /// </summary>
        public float InitialLearningRate { get; set; } = 0.5f;

        public float FinalLearningRate { get; set; } = 0.01f;

        public SomDecay Decay { get; set; } = SomDecay.Exponential;

        public SomInitialization Initialization { get; set; } = SomInitialization.Random;

        /// <summary>
        /// Seed of the starting prototypes and of the order of online training; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
