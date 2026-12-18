using System;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// Stochastic policy π(a | s) computed by a vector network: the network maps the state to the parameters of a
    /// distribution over the actions (<see cref="CategoricalPolicy"/> for a choice among a fixed set of actions,
    /// <see cref="GaussianPolicy"/> for continuous actions). The methods that take the outputs of the network work on
    /// a propagation that already happened, so a trainer can use them inside <see cref="IVectorNetwork.TrainOutputs"/>
    /// </summary>
    public abstract class VectorPolicy<TAction>
    {
        protected VectorPolicy(IVectorNetwork network)
        {
            Network = network ?? throw new ArgumentNullException(nameof(network));
        }

        public IVectorNetwork Network { get; }

        /// <summary>
        /// Trainable values of the distribution that the network does not compute, such as the log standard
        /// deviations of a <see cref="GaussianPolicy"/>; empty for most policies
        /// </summary>
        public virtual Quad[] DistributionParameters => Array.Empty<Quad>();

        /// <summary>
        /// Propagates the state and draws an action from π(· | s); <paramref name="logProbability"/> is ln π(a | s)
        /// </summary>
        public TAction Sample(Quad[] state, Random random, out Quad logProbability)
        {
            ArgumentNullException.ThrowIfNull(random);
            Quad[] outputs = Network.Propagate(state);
            TAction action = Sample(outputs, random);
            logProbability = (Quad)LogProbability(outputs, action);
            return action;
        }

        /// <summary>
        /// The most likely action in the state, to use the policy once it is trained
        /// </summary>
        public TAction Greedy(Quad[] state) => Mode(Network.Propagate(state));

        /// <summary>
        /// Draws an action from the distribution the network gave
        /// </summary>
        public abstract TAction Sample(Quad[] outputs, Random random);

        /// <summary>
        /// The most likely action of the distribution the network gave
        /// </summary>
        public abstract TAction Mode(Quad[] outputs);

        /// <summary>
        /// ln π(a | s), given the outputs of the network for s
        /// </summary>
        public abstract double LogProbability(Quad[] outputs, TAction action);

        /// <summary>
        /// Entropy of the distribution the network gave
        /// </summary>
        public abstract double Entropy(Quad[] outputs);

        /// <summary>
        /// Adds <paramref name="logProbabilityWeight"/> · ∂ ln π(a | s) + <paramref name="entropyWeight"/> · ∂ H(π(· | s))
        /// with respect to the outputs of the network to <paramref name="outputGradients"/>, and with respect to
        /// <see cref="DistributionParameters"/> to <paramref name="parameterGradients"/> (which may be null when there
        /// are none)
        /// </summary>
        public abstract void AddGradient(Quad[] outputs, TAction action, double logProbabilityWeight, double entropyWeight, Quad[] outputGradients,
                                         double[] parameterGradients);

        /// <summary>
        /// Moves <see cref="DistributionParameters"/> against the gradient of the loss, after the network took its step
        /// </summary>
        public virtual void Step(double[] parameterGradients)
        {
        }
    }
}
