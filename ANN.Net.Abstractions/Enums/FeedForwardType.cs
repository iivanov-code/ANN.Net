namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Implementation of the position-wise feed forward sub-layer of a transformer block
    /// </summary>
    public enum FeedForwardType
    {
        /// <summary>
        /// Two dense projections over weight matrices; weights are updated once per sequence
        /// </summary>
        Matrix = 0,

        /// <summary>
        /// A graph of neuron objects connected by synapses, built with <c>NetworkBuilder</c>;
        /// weights are updated after every position of the sequence
        /// </summary>
        NeuronGraph = 1,

        /// <summary>
        /// Mixture of experts (Switch Transformer, Mixtral): a linear router picks
        /// <see cref="Settings.TransformerSettings.ExpertsPerToken"/> of
        /// <see cref="Settings.TransformerSettings.ExpertsCount"/> dense feed-forward networks for every token, and the
        /// token's output is the sum of theirs weighted by their gates. Every expert has
        /// <see cref="Settings.TransformerSettings.FeedForwardDimension"/> hidden values
        /// </summary>
        MixtureOfExperts = 2,

        /// <summary>
        /// Gated linear unit (Shazeer, "GLU Variants Improve Transformer"): activation(x·W) ⊙ (x·V), then a projection
        /// back. With <c>ActivationTypes.SWISH</c> it is SwiGLU (LLaMA, PaLM), with <c>ActivationTypes.GELU</c> GeGLU. It
        /// has three weight matrices instead of two, so a third smaller <see cref="Settings.TransformerSettings.FeedForwardDimension"/>
        /// keeps the same number of weights
        /// </summary>
        Gated = 3
    }
}
