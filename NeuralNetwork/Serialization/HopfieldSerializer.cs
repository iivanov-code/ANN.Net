using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Hopfield;

namespace ANN.Net.Serialization
{
    internal enum HopfieldVariant
    {
        Classic = 0,
        Modern = 1,
        Layer = 2,
    }

    internal sealed class HopfieldDocument
    {
        public HopfieldVariant Variant { get; set; }

        // classic
        public int? Size { get; set; }

        public HopfieldLearningRule? LearningRule { get; set; }

        public HopfieldUpdate? Update { get; set; }

        public int? MaxSweeps { get; set; }

        public int? PatternCount { get; set; }

        /// <summary>
        /// Classic: the N x N weights; modern: the stored patterns row by row
        /// </summary>
        public double[] Weights { get; set; }

        // modern and layer
        public int? PatternSize { get; set; }

        public float? Beta { get; set; }

        // layer
        public int? InputSize { get; set; }

        public int? MemorySize { get; set; }

        public int? OutputSize { get; set; }

        public float[] Keys { get; set; }

        public float[] Values { get; set; }

        public OptimizerTypes? OptimizerType { get; set; }

        public float? LearningRate { get; set; }

        public LossFunctionTypes? LossType { get; set; }

        public LossOptions LossOptions { get; set; }
    }

    internal static class HopfieldSerializer
    {
        public static HopfieldDocument ToDocument(HopfieldNetwork network) => new HopfieldDocument
        {
            Variant = HopfieldVariant.Classic,
            Size = network.Size,
            LearningRule = network.LearningRule,
            Update = network.Update,
            MaxSweeps = network.MaxSweeps,
            PatternCount = network.PatternCount,
            Weights = (double[])network.Weights.Clone()
        };

        public static HopfieldDocument ToDocument(ModernHopfieldNetwork network) => new HopfieldDocument
        {
            Variant = HopfieldVariant.Modern,
            PatternSize = network.PatternSize,
            Beta = network.Beta,
            Weights = network.Patterns.ToArray()
        };

        public static HopfieldDocument ToDocument(HopfieldLayer layer) => new HopfieldDocument
        {
            Variant = HopfieldVariant.Layer,
            InputSize = layer.InputSize,
            MemorySize = layer.MemorySize,
            OutputSize = layer.Tied ? 0 : layer.OutputSize,
            Beta = layer.Beta,
            Keys = layer.Keys.Select(x => (float)x).ToArray(),
            Values = layer.ValueArray?.Select(x => (float)x).ToArray(),
            OptimizerType = layer.OptimizerType,
            LearningRate = layer.LearningRate,
            LossType = layer.LossType,
            LossOptions = layer.LossOptions
        };

        public static ANNetwork FromDocument(HopfieldDocument document)
        {
            if (document == null) throw new InvalidDataException("The file holds no Hopfield network");
            try
            {
                switch (document.Variant)
                {
                    case HopfieldVariant.Classic:
                        HopfieldNetwork classic = HopfieldNetwork.Build(new HopfieldNetworkSettings
                        {
                            Size = Required(document.Size), LearningRule = Required(document.LearningRule), Update = Required(document.Update), MaxSweeps = Required(document.MaxSweeps)
                        });
                        classic.Restore(document.Weights, document.PatternCount ?? 0);
                        return classic;

                    case HopfieldVariant.Modern:
                        ModernHopfieldNetwork modern = ModernHopfieldNetwork.Build(new ModernHopfieldNetworkSettings { PatternSize = Required(document.PatternSize), Beta = Required(document.Beta) });
                        double[] patterns = document.Weights ?? Array.Empty<double>();
                        if (patterns.Length % modern.PatternSize != 0) throw new InvalidDataException("The stored patterns do not fit their size");
                        for (int start = 0; start < patterns.Length; start += modern.PatternSize)
                        {
                            modern.Store(patterns.Skip(start).Take(modern.PatternSize).Select(x => (Quad)x).ToArray());
                        }

                        return modern;

                    case HopfieldVariant.Layer:
                        HopfieldLayer layer = HopfieldLayer.Build(new HopfieldLayerSettings
                        {
                            InputSize = Required(document.InputSize), MemorySize = Required(document.MemorySize), OutputSize = document.OutputSize ?? 0,
                            Beta = Required(document.Beta), OptimizerType = document.OptimizerType ?? OptimizerTypes.Normal,
                            LossType = document.LossType ?? LossFunctionTypes.Squared, LossOptions = document.LossOptions, InitialScale = 0
                        });
                        layer.Restore(document.Keys, document.Values, document.LearningRate);
                        return layer;

                    default:
                        throw new InvalidDataException($"Unknown Hopfield network {document.Variant}");
                }
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid Hopfield network: {exception.Message}", exception);
            }
        }

        private static T Required<T>(T? value)
            where T : struct
        {
            return value ?? throw new InvalidDataException("The Hopfield network is missing a setting");
        }
    }
}
