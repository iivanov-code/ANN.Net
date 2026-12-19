using System.IO;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net
{
    /// <summary>
    /// Model files of any kind, for the checkpoints of the training loop
    /// </summary>
    public static partial class ModelSerializer
    {
        internal static void SaveAny(object model, Stream stream, SaveOptions options) => SaveModel(model, stream, options);

        internal static object LoadAny(Stream stream) => LoadModel<object>(stream);
    }
}
