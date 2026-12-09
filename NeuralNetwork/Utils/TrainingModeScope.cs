using System;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Utils
{
    /// <summary>
    /// Sets the training mode of a network back when disposed
    /// </summary>
    internal sealed class TrainingModeScope : IDisposable
    {
        public static readonly IDisposable None = new TrainingModeScope(null, false);

        private readonly ITrainingMode network;
        private readonly bool training;

        public TrainingModeScope(ITrainingMode network, bool training)
        {
            this.network = network;
            this.training = training;
        }

        public void Dispose()
        {
            if (network != null) network.Training = training;
        }
    }
}
