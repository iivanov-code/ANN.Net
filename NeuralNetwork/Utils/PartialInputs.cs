using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net
{
    /// <summary>
    /// Partial inputs for every network that supports them (<see cref="IPartialInputNetwork"/>), for example the
    /// <see cref="INetwork"/> that <c>NetworkFactory.BuildFFN</c> returns
    /// </summary>
    public static class PartialInputs
    {
        /// <inheritdoc cref="IPartialInputNetwork.PropagatePartial(Quad?[], IReadOnlyList{Quad})"/>
        public static Quad[] PropagatePartial(this INetwork network, Quad?[] values, IReadOnlyList<Quad> defaults = null)
        {
            return Supporting(network).PropagatePartial(values, defaults);
        }

        /// <inheritdoc cref="IPartialInputNetwork.PropagatePartial(IReadOnlyDictionary{int, Quad}, IReadOnlyList{Quad})"/>
        public static Quad[] PropagatePartial(this INetwork network, IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null)
        {
            return Supporting(network).PropagatePartial(values, defaults);
        }

        /// <inheritdoc cref="ICompactPartialInputNetwork.PropagatePartial(Quad?[], IReadOnlyList{Quad})"/>
        public static Quad[] PropagatePartial(this ICompactNetwork network, Quad?[] values, IReadOnlyList<Quad> defaults = null)
        {
            return Supporting(network).PropagatePartial(values, defaults);
        }

        /// <inheritdoc cref="ICompactPartialInputNetwork.PropagatePartial(IReadOnlyDictionary{int, Quad}, IReadOnlyList{Quad})"/>
        public static Quad[] PropagatePartial(this ICompactNetwork network, IReadOnlyDictionary<int, Quad> values, IReadOnlyList<Quad> defaults = null)
        {
            return Supporting(network).PropagatePartial(values, defaults);
        }

        private static ICompactPartialInputNetwork Supporting(ICompactNetwork network)
        {
            ArgumentNullException.ThrowIfNull(network);
            return network as ICompactPartialInputNetwork
                ?? throw new NotSupportedException($"A {network.GetType().Name} needs every input; partial inputs work with compact graph networks");
        }

        private static IPartialInputNetwork Supporting(INetwork network)
        {
            ArgumentNullException.ThrowIfNull(network);
            return network as IPartialInputNetwork
                ?? throw new NotSupportedException($"A {network.GetType().Name} needs every input; partial inputs work with feed-forward, matrix and graph networks");
        }

        /// <summary>
        /// The values with missing inputs as null, checked against the number of inputs
        /// </summary>
        internal static Quad?[] FromIndexes(IReadOnlyDictionary<int, Quad> values, int inputs)
        {
            ArgumentNullException.ThrowIfNull(values);
            var result = new Quad?[inputs];
            foreach (KeyValuePair<int, Quad> value in values)
            {
                if (value.Key < 0 || value.Key >= inputs)
                    throw new ArgumentOutOfRangeException(nameof(values), $"Input {value.Key} does not exist; the network has {inputs} inputs");
                result[value.Key] = value.Value;
            }

            return result;
        }

        /// <summary>
        /// The value of every input, a default for a missing one, and which inputs stay silent
        /// </summary>
        internal static (Quad[] Values, bool[] Silent) Resolve(Quad?[] values, IReadOnlyList<Quad> defaults, int inputs)
        {
            ArgumentNullException.ThrowIfNull(values);
            if (values.Length != inputs) throw new ArgumentException($"Expected {inputs} input values (null for a missing one) but found {values.Length}", nameof(values));
            if (defaults != null && defaults.Count != inputs) throw new ArgumentException($"Expected a default for each of the {inputs} inputs but found {defaults.Count}", nameof(defaults));

            var resolved = new Quad[inputs];
            var silent = new bool[inputs];
            for (int i = 0; i < inputs; i++)
            {
                if (values[i] is Quad value) resolved[i] = value;
                else if (defaults != null) resolved[i] = defaults[i];
                else silent[i] = true;
            }

            return (resolved, silent);
        }
    }
}
