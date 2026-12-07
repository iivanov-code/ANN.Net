using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Result of a recall of a classic Hopfield network
    /// </summary>
    public sealed record HopfieldRecall(Quad[] State, bool Converged, int Sweeps, Quad Energy);

    /// <summary>
    /// Classic Hopfield network built by <c>NetworkFactory.BuildHopfieldNetwork</c>: an associative memory that stores
    /// patterns of -1 and 1 in one go (no training loop) and recalls the stored pattern nearest to a noisy or partial cue
    /// by updating its units until they settle in a minimum of the energy E(s) = -½ sᵀ W s. Values above 0 count as 1,
    /// the others as -1, so patterns of 0 and 1 work too. <see cref="INetwork.Propagate"/> recalls; Hopfield networks do
    /// not train by backpropagation
    /// </summary>
    public interface IHopfieldNetwork : INetwork
    {
        int Size { get; }

        int PatternCount { get; }

        HopfieldLearningRule LearningRule { get; }

        HopfieldUpdate Update { get; }

        void Store(params Quad[] pattern);

        void Store(IEnumerable<Quad[]> patterns);

        /// <summary>
        /// Forgets every stored pattern
        /// </summary>
        void Clear();

        HopfieldRecall Recall(params Quad[] cue);

        /// <summary>
        /// Recall from a partial cue: the known (non-null) units stay clamped, the missing ones start neutral and settle
        /// </summary>
        HopfieldRecall Recall(Quad?[] cue);

        /// <summary>
        /// -½ sᵀ W s of a state (values above 0 count as 1, the others as -1)
        /// </summary>
        Quad Energy(params Quad[] state);
    }

    /// <summary>
    /// Modern Hopfield network built by <c>NetworkFactory.BuildModernHopfieldNetwork</c>: a dense associative memory of
    /// real-valued patterns X that retrieves with ξ ← Xᵀ softmax(β X ξ), the update of attention. It stores exponentially
    /// many patterns in their size and usually retrieves in one step; every step lowers the energy
    /// E(ξ) = -lse(β, X ξ) / β + ½ ξᵀξ. <see cref="INetwork.Propagate"/> retrieves in one step
    /// </summary>
    public interface IModernHopfieldNetwork : INetwork
    {
        int PatternSize { get; }

        int PatternCount { get; }

        /// <summary>
        /// Inverse temperature β
        /// </summary>
        float Beta { get; set; }

        void Store(params Quad[] pattern);

        void Store(IEnumerable<Quad[]> patterns);

        void Clear();

        Quad[] Retrieve(Quad[] query, int steps = 1);

        /// <summary>
        /// Retrieval from a partial query: missing (null) values are 0 in the query, the result is a whole pattern
        /// </summary>
        Quad[] Retrieve(Quad?[] query, int steps = 1);

        /// <summary>
        /// softmax(β X ξ): how much the query attends to every stored pattern
        /// </summary>
        Quad[] Attention(params Quad[] query);

        Quad Energy(params Quad[] state);
    }

    /// <summary>
    /// Trainable Hopfield layer built by <c>NetworkFactory.BuildHopfieldLayer</c>: a vector network whose output is the
    /// retrieval Vᵀ softmax(β X ξ) of its input from stored patterns X that learn by backpropagation (with values V = X,
    /// or learned values of their own), for example as a learned associative memory or prototype layer in a nested network
    /// </summary>
    public interface IHopfieldLayer : INetwork, IVectorNetwork
    {
        /// <summary>
        /// The retrieval of the input; one method for <see cref="INetwork"/> and <see cref="IVectorNetwork"/>
        /// </summary>
        new Quad[] Propagate(params Quad[] values);

        int MemorySize { get; }

        float Beta { get; }

        /// <summary>
        /// Stored pattern <paramref name="index"/> (a copy)
        /// </summary>
        Quad[] Pattern(int index);

        /// <summary>
        /// Attention over the stored patterns in the last propagation
        /// </summary>
        IReadOnlyList<Quad> LastAttention { get; }
    }
}
