using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Abstractions.Models
{
    /// <summary>
    /// What <c>NetworkTrainer.Fit</c> did: every epoch, the best one and why training ended
    /// </summary>
    public sealed class TrainingResult<TNetwork>
        where TNetwork : INetwork
    {
        public IReadOnlyList<EpochResult> History { get; init; }

        /// <summary>
        /// Epoch with the lowest monitored loss, or 0 when no epoch ran
        /// </summary>
        public int BestEpoch { get; init; }

        /// <summary>
        /// Lowest monitored loss
        /// </summary>
        public Quad? BestLoss { get; init; }

        /// <summary>
        /// Copy of the network after <see cref="BestEpoch"/>, when it is kept; its optimizers start afresh, as after
        /// loading any saved network. The trained network itself stays as the last epoch left it
        /// </summary>
        public TNetwork BestNetwork { get; init; }

        /// <summary>
        /// Training stopped because the monitored loss did not improve for the patience
        /// </summary>
        public bool StoppedEarly { get; init; }

        /// <summary>
        /// Training stopped because the training loss was not a finite number
        /// </summary>
        public bool Diverged { get; init; }

        /// <summary>
        /// Training stopped because the epoch callback returned false
        /// </summary>
        public bool Cancelled { get; init; }
    }
}
