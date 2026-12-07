using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Self-organizing map built by <c>NetworkFactory.BuildSelfOrganizingMap</c>. Nodes are numbered row by row,
    /// node = y · width + x. <see cref="INetwork.Propagate"/> gives the grid coordinates (x, y) of the best-matching unit;
    /// maps train with <see cref="Train"/> or <see cref="TrainBatch"/>, not by backpropagation
    /// </summary>
    public interface ISelfOrganizingMap : INetwork
    {
        int InputSize { get; }

        int Width { get; }

        int Height { get; }

        int NodeCount { get; }

        SomTopology Topology { get; }

        bool Toroidal { get; }

        /// <summary>
        /// Prototype of a node (a copy)
        /// </summary>
        Quad[] Prototype(int node);

        (int X, int Y) Coordinates(int node);

        /// <summary>
        /// Distance between two nodes on the grid, in grid steps
        /// </summary>
        double GridDistance(int first, int second);

        /// <summary>
        /// The node whose prototype is nearest to the input (Euclidean distance)
        /// </summary>
        int BestMatchingUnit(params Quad[] input);

        /// <summary>
        /// Euclidean distance from the input to the prototype of every node
        /// </summary>
        Quad[] Distances(params Quad[] input);

        /// <summary>
        /// Sets the starting prototypes from the data as <see cref="Settings.SelfOrganizingMapSettings.Initialization"/>
        /// says; training does it by itself on its first call
        /// </summary>
        void Initialize(IReadOnlyList<Quad[]> data);

        /// <summary>
        /// Online training (Kohonen): every sample in random order moves its best-matching unit and that node's
        /// neighbours towards it, with the learning rate and the radius going down over all epochs. Returns the
        /// quantization error afterwards
        /// </summary>
        Quad Train(IReadOnlyList<Quad[]> data, int epochs);

        /// <summary>
        /// Batch training: every epoch sets every prototype to the mean of the data weighted by the neighbourhood of
        /// the samples' best-matching units, with the radius going down over the epochs. Deterministic, needs no learning
        /// rate, and finds the best-matching units on several threads. Returns the quantization error afterwards
        /// </summary>
        Quad TrainBatch(IReadOnlyList<Quad[]> data, int epochs);

        /// <summary>
        /// Mean distance from every sample to the prototype of its best-matching unit: how closely the map fits the data
        /// </summary>
        Quad QuantizationError(IReadOnlyList<Quad[]> data);

        /// <summary>
        /// Share of the samples whose best and second best matching units are not neighbours on the grid: how well the map
        /// keeps the shape of the data
        /// </summary>
        Quad TopographicError(IReadOnlyList<Quad[]> data);

        /// <summary>
        /// U-matrix: for every node, the mean distance from its prototype to those of its grid neighbours. High values
        /// mark the borders between clusters
        /// </summary>
        Quad[] UMatrix();

        /// <summary>
        /// Gives every node the most common label of the samples it is the best-matching unit for; nodes without samples
        /// take the label of the nearest labelled prototype
        /// </summary>
        void Label(IReadOnlyList<Quad[]> data, IReadOnlyList<int> labels);

        /// <summary>
        /// Label of every node, -1 before <see cref="Label"/>
        /// </summary>
        IReadOnlyList<int> NodeLabels { get; }

        /// <summary>
        /// The label of the input's best-matching unit
        /// </summary>
        int Classify(params Quad[] input);
    }
}
