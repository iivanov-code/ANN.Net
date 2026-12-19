using System;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Data augmentation of training mini-batches, applied by the training loop (<c>TrainingOptions.Augmentation</c>) to
    /// every training batch and never to validation data. <c>AugmentationPipeline</c> implements it
    /// </summary>
    public interface ITrainingAugmentation
    {
        /// <summary>
        /// Seed of the random numbers of the augmentation; null takes one derived from <c>TrainingOptions.Seed</c>, or
        /// draws one when that is null too
        /// </summary>
        int? Seed { get; }

        /// <summary>
        /// Augments a batch of vector samples in place: entries of <paramref name="inputs"/> and
        /// <paramref name="targets"/> are replaced by new arrays, the arrays they held are never written to
        /// </summary>
        void AugmentBatch(Quad[][] inputs, Quad[][] targets, Random random);

        /// <summary>
        /// Augments a batch of sequences and their targets in place, as <see cref="AugmentBatch"/>
        /// </summary>
        void AugmentSequenceBatch(Quad[][][] sequences, Quad[][][] targets, Random random);
    }
}
