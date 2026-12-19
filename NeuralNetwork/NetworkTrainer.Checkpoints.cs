using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// Checkpoints of the training loop on disk; see <c>TrainingOptions.Checkpoints</c> and <c>TrainingOptions.ResumeFrom</c>
    /// </summary>
    public static partial class NetworkTrainer
    {
        /// <summary>
        /// The JSON file of the latest complete checkpoint that training with <c>TrainingOptions.Checkpoints</c> wrote to
        /// <paramref name="directory"/>, or null when it holds none (or does not exist). Its network file has the same
        /// name with the extension of <see cref="NetworkSerializer"/> or <see cref="ModelSerializer"/> and loads with them
        /// </summary>
        public static string FindLatestCheckpoint(string directory) => TrainingCheckpoints.FindLatest(directory);
    }
}
