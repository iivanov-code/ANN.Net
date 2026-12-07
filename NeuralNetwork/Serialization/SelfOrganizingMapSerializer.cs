using System;
using System.IO;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Maps;

namespace ANN.Net.Serialization
{
    internal sealed class SelfOrganizingMapDocument
    {
        public SelfOrganizingMapSettings Settings { get; set; }

        /// <summary>
        /// Node by node, every prototype's values
        /// </summary>
        public double[] Prototypes { get; set; }

        /// <summary>
        /// Label of every node, or null before labelling
        /// </summary>
        public int[] Labels { get; set; }
    }

    internal static class SelfOrganizingMapSerializer
    {
        public static SelfOrganizingMapDocument ToDocument(SelfOrganizingMap map) => new SelfOrganizingMapDocument
        {
            Settings = map.Settings,
            Prototypes = (double[])map.Prototypes.Clone(),
            Labels = System.Linq.Enumerable.Any(map.NodeLabels, x => x >= 0) ? System.Linq.Enumerable.ToArray(map.NodeLabels) : null
        };

        public static SelfOrganizingMap FromDocument(SelfOrganizingMapDocument document)
        {
            if (document?.Settings == null) throw new InvalidDataException("The file holds no self-organizing map");
            try
            {
                SelfOrganizingMap map = SelfOrganizingMap.Build(document.Settings);
                map.Restore(document.Prototypes, document.Labels);
                return map;
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid self-organizing map: {exception.Message}", exception);
            }
        }
    }
}
