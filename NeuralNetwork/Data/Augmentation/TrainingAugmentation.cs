using System;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// The augmentation of one training run and its own random numbers, apart from the shuffling, so the order of the
    /// samples is the same with and without augmentation. <see cref="State"/> saves and restores the random numbers, so
    /// a resumed run augments exactly as an uninterrupted one
    /// </summary>
    internal sealed class TrainingAugmentation
    {
        private TrainingAugmentation(ITrainingAugmentation augmentation, AugmentationRandom random)
        {
            Augmentation = augmentation;
            Random = random;
        }

        /// <summary>
        /// The augmentation of <paramref name="options"/>, seeded by its seed, else by the seed of the options, else by a
        /// drawn one; null without augmentation
        /// </summary>
        public static TrainingAugmentation For(TrainingOptions options)
        {
            ITrainingAugmentation augmentation = options?.Augmentation;
            return augmentation == null ? null : new TrainingAugmentation(augmentation, AugmentationRandom.Create(augmentation.Seed ?? options.Seed));
        }

        public ITrainingAugmentation Augmentation { get; }

        public AugmentationRandom Random { get; }

        /// <summary>
        /// The state of the random numbers (four numbers); setting it continues from a saved state
        /// </summary>
        public ulong[] State
        {
            get => Random.State;
            set => Random.State = value;
        }

        public void AugmentBatch(Quad[][] inputs, Quad[][] targets) => Augmentation.AugmentBatch(inputs, targets, Random);

        public (Quad[] Input, Quad[] Target) AugmentSample(Quad[] input, Quad[] target)
        {
            Quad[][] inputs = { input }, targets = { target };
            Augmentation.AugmentBatch(inputs, targets, Random);
            return (inputs[0], targets[0]);
        }

        public void AugmentSequenceBatch(Quad[][][] sequences, Quad[][][] targets) => Augmentation.AugmentSequenceBatch(sequences, targets, Random);

        public (Quad[][] Sequence, Quad[][] Targets) AugmentSequence(Quad[][] sequence, Quad[][] targets)
        {
            Quad[][][] sequences = { sequence }, allTargets = { targets };
            Augmentation.AugmentSequenceBatch(sequences, allTargets, Random);
            return (sequences[0], allTargets[0]);
        }

        /// <summary>
        /// Training loops that cannot augment refuse augmentation rather than ignore it
        /// </summary>
        public static void Reject(TrainingOptions options, string loop)
        {
            if (options?.Augmentation != null) throw new NotSupportedException($"{loop} does not augment its training data; set TrainingOptions.Augmentation to null");
        }
    }
}
