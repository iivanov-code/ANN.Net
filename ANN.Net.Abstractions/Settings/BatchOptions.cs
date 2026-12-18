namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// How <c>TrainBatch</c> spreads a batch over the processors. The samples are split into chunks of
    /// <see cref="ChunkSize"/>; every chunk is computed on one thread, in sample order, and the gradients of the chunks
    /// are added in chunk order. The result therefore depends on the chunk size but not on the number of processors or
    /// threads, so the same training gives the same network on every machine
    /// </summary>
    public sealed class BatchOptions
    {
        /// <summary>
        /// Samples computed one after the other by one thread. Smaller chunks spread better over many processors;
        /// every chunk keeps one copy of the per-sample state and of the gradients, so larger chunks use less memory
        /// </summary>
        public int ChunkSize { get; set; } = 8;

        /// <summary>
        /// Most threads used at once; -1 uses every processor
        /// </summary>
        public int MaxDegreeOfParallelism { get; set; } = -1;

        /// <summary>
        /// Largest L2 norm of the mean gradient of all weights of the batch; a larger gradient is scaled down to it
        /// before the step. 0 for no clipping
        /// </summary>
        public float MaxGradientNorm { get; set; }

        /// <summary>
        /// Gradient accumulation: the gradients of the batch are added to those collected since the last update, and the
        /// weights do not change. The next <c>TrainBatch</c> without it updates every weight once with the mean gradient
        /// of all samples since the last update (clipped by <see cref="MaxGradientNorm"/> as a whole), as one batch of all
        /// of them would, apart from the order in which the gradients are added. The accumulated gradients live in the
        /// training replicas only: they are not saved with the network, and training sample by sample in between does
        /// not apply them. <c>NetworkTrainer</c> sets it from <c>TrainingOptions.GradientAccumulationSteps</c>
        /// </summary>
        public bool AccumulateGradients { get; set; }
    }
}
