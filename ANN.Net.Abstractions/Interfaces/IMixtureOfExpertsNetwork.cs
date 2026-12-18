using System.Collections.Generic;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Mixture of experts built by <c>NetworkFactory.BuildMixtureOfExperts</c>: a gate network scores the experts for
    /// every input, the <see cref="ExpertsPerInput"/> best ones run, and the output is the sum of their outputs weighted
    /// by their gates. Only the chosen experts propagate and learn, so the experts add parameters without adding work
    /// per input. It is a network and a vector network: it trains on its own, sits inside nested networks, and saves
    /// and loads when the gate and every expert can
    /// </summary>
    public interface IMixtureOfExpertsNetwork : INetwork, IVectorNetwork, IFreezableNetwork
    {
        /// <summary>
        /// Outputs for the input values; one method for <see cref="INetwork"/> and <see cref="IVectorNetwork"/>
        /// </summary>
        new Quad[] Propagate(params Quad[] values);

        /// <summary>
        /// Gives one score (logit) per expert
        /// </summary>
        IVectorNetwork Gate { get; }

        IReadOnlyList<IVectorNetwork> Experts { get; }

        /// <summary>
        /// Number of experts that run for every input (top-k)
        /// </summary>
        int ExpertsPerInput { get; }

        /// <summary>
        /// Weight α of the load balancing loss that keeps the gate from sending every input to the same experts; 0 turns
        /// it off
        /// </summary>
        float LoadBalancingWeight { get; set; }

        /// <summary>
        /// Experts chosen for the last input, in ascending order
        /// </summary>
        IReadOnlyList<int> LastExperts { get; }

        /// <summary>
        /// Gates of <see cref="LastExperts"/>
        /// </summary>
        IReadOnlyList<Quad> LastGates { get; }

        /// <summary>
        /// Load balancing loss of the last backpropagation, α · E · Σᵢ fᵢ pᵢ with the running shares f; α when the
        /// experts are used equally. It is not part of the loss <see cref="INetwork.Backpropagate"/> returns
        /// </summary>
        Quad LastLoadBalancingLoss { get; }

        /// <summary>
        /// How many inputs each expert was chosen for since the network was built or <see cref="ResetUsage"/>
        /// </summary>
        IReadOnlyList<long> ExpertUsage { get; }

        void ResetUsage();
    }
}
