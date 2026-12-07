using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Restricted Boltzmann machine built by <c>NetworkFactory.BuildRestrictedBoltzmannMachine</c>: an energy-based model
    /// E(v, h) = -bᵀv - cᵀh - vᵀW h of visible units v and hidden units h, trained without labels by contrastive
    /// divergence (<see cref="Train"/>). As a vector network it maps the visible values to the probabilities of the hidden
    /// units, p(h = 1 | v) = sigmoid(c + Wᵀv), and backpropagates like a sigmoid layer, so trained machines can be stacked
    /// into a deep belief network and fine-tuned, for example in a nested network
    /// </summary>
    public interface IRestrictedBoltzmannMachine : INetwork, IVectorNetwork
    {
        /// <summary>
        /// Probabilities of the hidden units for visible values; one method for <see cref="INetwork"/> and
        /// <see cref="IVectorNetwork"/>
        /// </summary>
        new Quad[] Propagate(params Quad[] values);

        int VisibleCount { get; }

        int HiddenCount { get; }

        VisibleUnitType VisibleType { get; }

        /// <summary>
        /// p(h = 1 | v) of every hidden unit
        /// </summary>
        Quad[] HiddenProbabilities(params Quad[] visible);

        /// <summary>
        /// Mean of every visible unit given the hidden values: p(v = 1 | h) for binary units, b + W h for Gaussian ones
        /// </summary>
        Quad[] VisibleMeans(params Quad[] hidden);

        /// <summary>
        /// The visible means of the hidden probabilities of the visible values: how the machine sees the input
        /// </summary>
        Quad[] Reconstruct(params Quad[] visible);

        /// <summary>
        /// Free energy F(v) = -ln Σₕ e^(-E(v, h)): lower for inputs the machine finds more likely, since p(v) ∝ e^(-F(v))
        /// </summary>
        Quad FreeEnergy(params Quad[] visible);

        /// <summary>
        /// One contrastive divergence update on one sample; returns the mean squared error of its one-step reconstruction,
        /// to follow training
        /// </summary>
        Quad Train(params Quad[] visible);

        /// <summary>
        /// One contrastive divergence update on the mean gradient of several samples; returns their mean reconstruction error
        /// </summary>
        Quad TrainBatch(IReadOnlyList<Quad[]> samples);

        /// <summary>
        /// Runs a Gibbs chain for <paramref name="steps"/> steps, from <paramref name="start"/> or from random visible
        /// values, and returns the visible means of the last step: a new sample of what the machine learned
        /// </summary>
        Quad[] Generate(int steps, Quad[] start = null);

        /// <summary>
        /// Fills in the missing (null) visible values: the known ones stay clamped while a Gibbs chain samples the others
        /// for <paramref name="steps"/> steps; a missing value is the mean of its visible means over the second half of
        /// the chain
        /// </summary>
        Quad[] FillIn(Quad?[] visible, int steps = 200);
    }
}
