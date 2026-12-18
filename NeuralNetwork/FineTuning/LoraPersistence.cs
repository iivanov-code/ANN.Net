using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Convolutional;
using ANN.Net.Serialization;

namespace ANN.Net.FineTuning
{
    /// <summary>
    /// The LoRA matrices of the networks saved by <see cref="NetworkSerializer"/>: A and B of every adapted matrix in
    /// the order of the network's targets
    /// </summary>
    internal static class LoraPersistence
    {
        public static List<ParametersDocument> Save(IEnumerable<ILoraTarget> targets)
        {
            List<ParametersDocument> documents = targets.Where(x => x.Lora != null).SelectMany(x => x.Lora.Parameters).Select(x => new ParametersDocument
            {
                Values = x.Values.Select(v => (float)v).ToArray(),
                LearningRate = x.LearningRate,
                WeightDecay = Utils.NetworkUtils.SavedWeightDecay(x.Optimizer),
                State = SaveScope.StateOf(x.Optimizer)
            }).ToList();
            return documents.Count == 0 ? null : documents;
        }

        /// <summary>
        /// Gives <paramref name="network"/> the saved adapters and their matrices
        /// </summary>
        public static void Restore(ILoraNetwork network, Abstractions.Settings.LoraSettings settings, List<ParametersDocument> documents,
                                   System.Func<IEnumerable<ILoraTarget>> targets)
        {
            if (settings == null)
            {
                if (documents != null) throw new InvalidDataException("The file holds LoRA matrices without their settings");
                return;
            }

            try
            {
                network.ApplyLora(settings);
            }
            catch (System.ArgumentException exception)
            {
                throw new InvalidDataException($"Invalid LoRA settings: {exception.Message}", exception);
            }

            List<Parameters> parameters = targets().Where(x => x.Lora != null).SelectMany(x => x.Lora.Parameters).ToList();
            if (documents == null || documents.Count != parameters.Count) throw new InvalidDataException($"The LoRA adapters need {parameters.Count} matrices");

            for (int i = 0; i < parameters.Count; i++)
            {
                ParametersDocument document = documents[i];
                if (document?.Values == null || document.Values.Length != parameters[i].Values.Length)
                    throw new InvalidDataException($"LoRA matrix {i} needs {parameters[i].Values.Length} values");

                for (int k = 0; k < document.Values.Length; k++) parameters[i].Values[k] = document.Values[k];
                if (document.LearningRate is float rate)
                {
                    if (!(rate >= 0 && float.IsFinite(rate))) throw new InvalidDataException($"Invalid learning rate {rate}");
                    parameters[i].LearningRate = rate;
                }

                Utils.NetworkUtils.RestoreWeightDecay(parameters[i].Optimizer, document.WeightDecay);
                SaveScope.Restore(parameters[i].Optimizer, document.State);
            }
        }
    }
}
