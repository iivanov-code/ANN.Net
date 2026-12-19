namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Checkpoints that <c>NetworkTrainer</c> writes to disk during training. A checkpoint is the network saved with
    /// <c>NetworkSerializer</c> (matrix and convolutional networks, <c>checkpoint-000012.ann</c>) or <c>ModelSerializer</c>
    /// (transformers, encoder-decoder, recurrent and graph neural networks, <c>checkpoint-000012.annm</c>), with its
    /// optimizer state, next to a small JSON file with the state of the training (<c>checkpoint-000012.json</c>): the
    /// epoch, the history, early stopping, the learning rate schedule, the shuffling and the dropout positions. Every
    /// file is written to a temporary file in the same directory and then renamed, so a crash never leaves a
    /// half-written checkpoint; the JSON file is written last and marks the checkpoint complete
    /// </summary>
    public sealed class CheckpointOptions
    {
        /// <summary>
        /// Directory of the checkpoints; created when missing. Required
        /// </summary>
        public string Directory { get; set; }

        /// <summary>
        /// Writes a checkpoint after every this many epochs, and after the last epoch, also when early stopping or the
        /// epoch callback ends the training (not after an epoch whose loss diverged). At least 1; 1 (the default)
        /// writes one after every epoch
        /// </summary>
        public int Every { get; set; } = 1;

        /// <summary>
        /// How many of the latest checkpoints are kept; older ones are deleted after a new one is written. 0 keeps all;
        /// the default keeps 3
        /// </summary>
        public int KeepLast { get; set; } = 3;

        /// <summary>
        /// Writes the network of the best epoch to <c>best.ann</c> or <c>best.annm</c> in <see cref="Directory"/>
        /// whenever the monitored value improves, without optimizer state as <c>TrainingResult.BestNetwork</c>. A
        /// resumed training takes its <c>BestNetwork</c> from this file. True by default
        /// </summary>
        public bool SaveBest { get; set; } = true;

        /// <summary>
        /// Saves the state of the optimizers (Adam moments, step counts, Lookahead slow values) in every checkpoint, so
        /// a resumed training continues exactly. Without it the optimizers of a resumed training start afresh. True by
        /// default
        /// </summary>
        public bool OptimizerState { get; set; } = true;
    }
}
