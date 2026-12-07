using System;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Boltzmann;

namespace ANN.Net.Serialization
{
    internal sealed class BoltzmannDocument
    {
        public int VisibleCount { get; set; }

        public int HiddenCount { get; set; }

        public VisibleUnitType VisibleType { get; set; }

        public int GibbsSteps { get; set; }

        public int PersistentChains { get; set; }

        public OptimizerTypes OptimizerType { get; set; }

        public float? LearningRate { get; set; }

        public LossFunctionTypes LossType { get; set; }

        public LossOptions LossOptions { get; set; }

        /// <summary>
        /// Visible by visible: W[i · hidden count + j]
        /// </summary>
        public float[] Weights { get; set; }

        public float[] VisibleBias { get; set; }

        public float[] HiddenBias { get; set; }
    }

    /// <summary>
    /// A restricted Boltzmann machine keeps its weights, biases and training settings; persistent chains start afresh
    /// </summary>
    internal static class BoltzmannSerializer
    {
        public static BoltzmannDocument ToDocument(RestrictedBoltzmannMachine machine)
        {
            return new BoltzmannDocument
            {
                VisibleCount = machine.VisibleCount,
                HiddenCount = machine.HiddenCount,
                VisibleType = machine.VisibleType,
                GibbsSteps = machine.GibbsSteps,
                PersistentChains = machine.PersistentChains,
                OptimizerType = machine.OptimizerType,
                LearningRate = machine.LearningRate,
                LossType = machine.LossType,
                LossOptions = machine.LossOptions,
                Weights = machine.Weights.Select(x => (float)x).ToArray(),
                VisibleBias = machine.VisibleBias.Select(x => (float)x).ToArray(),
                HiddenBias = machine.HiddenBias.Select(x => (float)x).ToArray()
            };
        }

        public static RestrictedBoltzmannMachine FromDocument(BoltzmannDocument document)
        {
            if (document == null) throw new InvalidDataException("The file holds no Boltzmann machine");

            var settings = new RestrictedBoltzmannMachineSettings
            {
                VisibleCount = document.VisibleCount,
                HiddenCount = document.HiddenCount,
                VisibleType = document.VisibleType,
                GibbsSteps = document.GibbsSteps,
                PersistentChains = document.PersistentChains,
                OptimizerType = document.OptimizerType,
                LossType = document.LossType,
                LossOptions = document.LossOptions,
                InitialWeightScale = 0
            };

            try
            {
                return RestrictedBoltzmannMachine.Restore(settings, document.Weights, document.VisibleBias, document.HiddenBias, document.LearningRate);
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid Boltzmann machine: {exception.Message}", exception);
            }
        }
    }
}
