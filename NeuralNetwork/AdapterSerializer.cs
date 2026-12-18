using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.FineTuning;
using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// Saves the LoRA and bottleneck adapters of a fine-tuned network without its base weights, and adds saved adapters
    /// to a base network: one base model can carry the adapters of several tasks in small files. The file is JSON with the
    /// adapter settings and every adapter tensor by name, with its learning rate, weight decay and, with
    /// <see cref="SaveOptions.OptimizerState"/>, what its optimizer remembers. Use <see cref="ModelSerializer"/> or
    /// <see cref="NetworkSerializer"/> to save a network together with its adapters
    /// </summary>
    public static class AdapterSerializer
    {
        public const string FileExtension = "annadapter";

        private const string FormatName = "ANN.Net adapters";
        private const int FormatVersion = 1;

        public static void Save(IFreezableNetwork network, string filePath, SaveOptions options = null)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.Create(filePath);
            Save(network, stream, options);
        }

        /// <summary>
        /// Saves the adapters of <paramref name="network"/>, which must have LoRA or bottleneck adapters
        /// </summary>
        public static void Save(IFreezableNetwork network, Stream stream, SaveOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(network);
            ArgumentNullException.ThrowIfNull(stream);

            var document = new AdapterDocument
            {
                Format = FormatName,
                Version = FormatVersion,
                Lora = (network as ILoraNetwork)?.Lora,
                Adapters = (network as IAdapterNetwork)?.Adapters
            };

            if (document.Lora == null && document.Adapters == null) throw new InvalidOperationException("The network has no adapters to save");

            using IDisposable scope = SaveScope.Begin(options);
            foreach (NetworkTensor tensor in network.Tensors.Where(x => IsAdapter(x.Name)).Select(NetworkTensor.Unwrap))
            {
                document.Tensors.Add(new AdapterTensorDocument
                {
                    Name = tensor.Name,
                    Parameters = new ParametersDocument
                    {
                        Values = tensor.Values().ToArray().Select(x => (float)x).ToArray(),
                        LearningRate = tensor.Optimizer.LearningRate,
                        WeightDecay = Utils.NetworkUtils.SavedWeightDecay(tensor.Optimizer),
                        State = SaveScope.StateOf(tensor.Optimizer)
                    }
                });
            }

            JsonSerializer.Serialize(stream, document, NetworkJsonContext.Default.AdapterDocument);
        }

        public static void Load(IFreezableNetwork network, string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.OpenRead(filePath);
            Load(network, stream);
        }

        /// <summary>
        /// Adds the saved adapters to <paramref name="network"/>, a network without adapters built with the settings of
        /// the one they were trained on; everything else is frozen, as when the adapters were added
        /// </summary>
        public static void Load(IFreezableNetwork network, Stream stream)
        {
            ArgumentNullException.ThrowIfNull(network);
            ArgumentNullException.ThrowIfNull(stream);

            AdapterDocument document;
            try
            {
                document = JsonSerializer.Deserialize(stream, NetworkJsonContext.Default.AdapterDocument);
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException("The file is not a valid adapter file", exception);
            }

            if (document == null || !string.Equals(document.Format, FormatName, StringComparison.Ordinal)) throw new InvalidDataException("The file is not an adapter file");
            if (document.Version != FormatVersion) throw new InvalidDataException($"Unsupported adapter file version {document.Version}");

            if (document.Lora != null)
            {
                if (network is not ILoraNetwork lora) throw new InvalidDataException("The file holds LoRA adapters, which this network cannot take");
                lora.ApplyLora(document.Lora);
            }

            if (document.Adapters != null)
            {
                if (network is not IAdapterNetwork adapters) throw new InvalidDataException("The file holds bottleneck adapters, which this network cannot take");
                adapters.AddAdapters(document.Adapters);
            }

            Dictionary<string, ParametersDocument> saved = (document.Tensors ?? new List<AdapterTensorDocument>())
                .Where(x => x?.Name != null)
                .ToDictionary(x => x.Name, x => x.Parameters, StringComparer.Ordinal);
            List<NetworkTensor> tensors = network.Tensors.Where(x => IsAdapter(x.Name)).Select(NetworkTensor.Unwrap).ToList();
            if (tensors.Count != saved.Count) throw new InvalidDataException($"The adapters have {tensors.Count} tensors, the file {saved.Count}");

            foreach (NetworkTensor tensor in tensors)
            {
                if (!saved.TryGetValue(tensor.Name, out ParametersDocument parameters) || parameters?.Values == null)
                    throw new InvalidDataException($"The file has no tensor {tensor.Name}");

                Span<Quad> values = tensor.Values();
                if (parameters.Values.Length != values.Length) throw new InvalidDataException($"Tensor {tensor.Name} needs {values.Length} values");
                for (int i = 0; i < values.Length; i++) values[i] = parameters.Values[i];

                if (parameters.LearningRate is float rate)
                {
                    if (!(rate >= 0 && float.IsFinite(rate))) throw new InvalidDataException($"Invalid learning rate {rate}");
                    tensor.Optimizer.LearningRate = rate;
                }

                Utils.NetworkUtils.RestoreWeightDecay(tensor.Optimizer, parameters.WeightDecay);
                SaveScope.Restore(tensor.Optimizer, parameters.State);
            }
        }

        /// <summary>
        /// Whether the tensor named <paramref name="name"/> belongs to an adapter: a LoRA matrix or a part of a
        /// bottleneck adapter
        /// </summary>
        internal static bool IsAdapter(string name)
        {
            string[] segments = name.Split('.');
            return segments[^1] is "loraA" or "loraB" || segments.Any(x => x.EndsWith("Adapter", StringComparison.Ordinal));
        }
    }
}
