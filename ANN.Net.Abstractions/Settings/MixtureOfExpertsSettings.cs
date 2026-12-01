using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A mixture of experts made of vector networks: all experts take the same input and give outputs of the same size,
    /// and the gate takes that input and gives one score per expert
    /// </summary>
    public class MixtureOfExpertsSettings
    {
        /// <summary>
        /// Scores the experts; its outputs are logits, so give it the identity activation, for example a matrix network
        /// without hidden layers (a linear router, as in Switch Transformer and Mixtral)
        /// </summary>
        public IVectorNetwork Gate { get; set; }

        /// <summary>
        /// The experts: networks of any kind with the same input and output sizes, every one a separate network
        /// </summary>
        public IList<IVectorNetwork> Experts { get; set; } = new List<IVectorNetwork>();

        /// <summary>
        /// Experts that run for every input (top-k): 1 as in Switch Transformer, 2 as in Mixtral. With 1 the output is
        /// the expert's output times its probability; with more, the chosen probabilities are scaled to add up to 1
        /// </summary>
        public int ExpertsPerInput { get; set; } = 1;

        /// <summary>
        /// Weight α of the load balancing loss α · E · Σᵢ fᵢ pᵢ (Switch Transformer). The network trains one input at a
        /// time, so f is a running average of the share of inputs each expert got, over about the last 100 inputs
        /// </summary>
        public float LoadBalancingWeight { get; set; } = 0.01f;

        /// <summary>
        /// Loss the network trains on and <see cref="INetwork.Backpropagate"/> returns
        /// </summary>
        public LossFunctionTypes LossType { get; set; } = LossFunctionTypes.Squared;

        public LossOptions LossOptions { get; set; }
    }
}
