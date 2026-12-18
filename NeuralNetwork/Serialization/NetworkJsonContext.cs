using System.Text.Json.Serialization;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// JSON code for the network files, generated when the library is compiled: saving and loading use no
    /// reflection, so they also work in trimmed and native (ahead-of-time compiled) applications. The options are those
    /// of the files written before, so the JSON is the same and old files load
    /// </summary>
    [JsonSourceGenerationOptions(
        WriteIndented = true,
        PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
        UseStringEnumConverter = true)]
    [JsonSerializable(typeof(NetworkDocument))]
    [JsonSerializable(typeof(ModelDocument))]
    [JsonSerializable(typeof(AdapterDocument))]
    internal sealed partial class NetworkJsonContext : JsonSerializerContext
    {
    }
}
