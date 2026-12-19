using System;
using System.Collections;
using System.Collections.Generic;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Augmentation steps applied one after another, each with its probability, from seeded random numbers:
    /// <code>
    /// new AugmentationPipeline(new SampleShape(3, 32, 32)) { new HorizontalFlip(), new RandomCrop(4), new Mixup(0.2f) }
    /// </code>
    /// Sample steps (<see cref="ISampleAugmentation"/>) apply to every sample on its own, batch steps
    /// (<see cref="IBatchAugmentation"/>: mixup, cutmix) to the whole batch at their place in the order, sequence steps
    /// (<see cref="ISequenceAugmentation"/>) to every sequence of <c>FitSequences</c>. As
    /// <c>TrainingOptions.Augmentation</c> it augments every training batch with new draws every epoch
    /// </summary>
    public sealed class AugmentationPipeline : ITrainingAugmentation, IEnumerable<IAugmentation>
    {
        private readonly List<IAugmentation> steps = new List<IAugmentation>();
        private int? seed;
        private Random random;

        /// <summary>
        /// A pipeline for plain vectors (each treated as a 1-D signal of one channel) or sequences
        /// </summary>
        public AugmentationPipeline()
        {
        }

        /// <summary>
        /// A pipeline for images, volumes or signals of <paramref name="shape"/>
        /// </summary>
        public AugmentationPipeline(SampleShape shape)
        {
            Shape = shape;
        }

        /// <summary>
        /// Layout of the inputs; null treats every input as a 1-D signal of one channel
        /// </summary>
        public SampleShape? Shape { get; set; }

        /// <summary>
        /// Layout of targets that are images of the same height, width and depth as the inputs (segmentation masks,
        /// dense predictions): geometric steps and cutmix then move them with the inputs. Null (the default) leaves
        /// targets in place, except that mixup and cutmix blend them
        /// </summary>
        public SampleShape? TargetShape { get; set; }

        /// <summary>
        /// Seed of the random numbers; null draws one (in training, one derived from <c>TrainingOptions.Seed</c> when
        /// that is set). Setting it starts the pipeline's own random numbers again
        /// </summary>
        public int? Seed
        {
            get => seed;
            set
            {
                seed = value;
                random = null;
            }
        }

        public int Count => steps.Count;

        /// <summary>
        /// Adds a sample, batch or sequence step
        /// </summary>
        public void Add(IAugmentation step)
        {
            ArgumentNullException.ThrowIfNull(step);
            if (step is not (ISampleAugmentation or IBatchAugmentation or ISequenceAugmentation))
                throw new ArgumentException($"A {step.GetType().Name} is no sample, batch or sequence step; token steps go into a TokenAugmentationPipeline", nameof(step));
            steps.Add(step);
        }

        /// <summary>
        /// Augments one input with the sample steps (batch steps need a batch and are skipped), drawing from
        /// <paramref name="random"/> or, when it is null, the pipeline's own seeded random numbers
        /// </summary>
        public Quad[] Apply(Quad[] input, Random random = null)
        {
            ArgumentNullException.ThrowIfNull(input);
            var context = new AugmentationContext(random ?? Own, Shape, TargetShape);
            Quad[] target = null;
            foreach (IAugmentation step in steps)
            {
                if (step is ISampleAugmentation sample && Draw.Chance(context.Random, step.Probability)) (input, target) = sample.Apply(input, target, context);
            }

            return input;
        }

        /// <summary>
        /// Augmented copies of a batch of inputs and targets; see <see cref="AugmentBatch"/>
        /// </summary>
        public (Quad[][] Inputs, Quad[][] Targets) ApplyBatch(IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, Random random = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            Quad[][] newInputs = Copy(inputs), newTargets = Copy(targets);
            AugmentBatch(newInputs, newTargets, random ?? Own);
            return (newInputs, newTargets);
        }

        /// <summary>
        /// Augmented copies of a batch of sequences and their targets; see <see cref="AugmentSequenceBatch"/>
        /// </summary>
        public (Quad[][][] Sequences, Quad[][][] Targets) ApplySequences(IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets, Random random = null)
        {
            ArgumentNullException.ThrowIfNull(sequences);
            ArgumentNullException.ThrowIfNull(targets);
            Quad[][][] newSequences = Copy(sequences), newTargets = Copy(targets);
            AugmentSequenceBatch(newSequences, newTargets, random ?? Own);
            return (newSequences, newTargets);
        }

        /// <summary>
        /// Applies the steps in order: a sample step to every sample, with its probability drawn for each sample, a batch
        /// step to the whole batch, with its probability drawn once. Sequence steps cannot augment vectors
        /// </summary>
        public void AugmentBatch(Quad[][] inputs, Quad[][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            ArgumentNullException.ThrowIfNull(random);
            if (inputs.Length != targets.Length) throw new ArgumentException("Every input needs a target", nameof(targets));

            var context = new AugmentationContext(random, Shape, TargetShape);
            foreach (IAugmentation step in steps)
            {
                switch (step)
                {
                    case ISampleAugmentation sample:
                        for (int i = 0; i < inputs.Length; i++)
                        {
                            if (Draw.Chance(random, step.Probability)) (inputs[i], targets[i]) = sample.Apply(inputs[i], targets[i], context);
                        }

                        break;
                    case IBatchAugmentation batch:
                        if (Draw.Chance(random, step.Probability)) batch.Apply(inputs, targets, context);
                        break;
                    default:
                        throw new NotSupportedException($"A {step.GetType().Name} augments sequences, not vector samples");
                }
            }
        }

        /// <summary>
        /// Applies the sequence steps in order to every sequence, with the probability drawn for each sequence. Sample
        /// and batch steps cannot augment sequences
        /// </summary>
        public void AugmentSequenceBatch(Quad[][][] sequences, Quad[][][] targets, Random random)
        {
            ArgumentNullException.ThrowIfNull(sequences);
            ArgumentNullException.ThrowIfNull(targets);
            ArgumentNullException.ThrowIfNull(random);
            if (sequences.Length != targets.Length) throw new ArgumentException("Every sequence needs targets", nameof(targets));

            foreach (IAugmentation step in steps)
            {
                if (step is not ISequenceAugmentation sequence) throw new NotSupportedException($"A {step.GetType().Name} augments vector samples, not sequences");
                for (int i = 0; i < sequences.Length; i++)
                {
                    if (Draw.Chance(random, step.Probability)) (sequences[i], targets[i]) = sequence.Apply(sequences[i], targets[i], random);
                }
            }
        }

        /// <summary>
        /// Starts the pipeline's own random numbers again from <see cref="Seed"/>
        /// </summary>
        public void Reset() => random = null;

        public IEnumerator<IAugmentation> GetEnumerator() => steps.GetEnumerator();

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

        private Random Own => random ??= AugmentationRandom.Create(seed);

        private static T[] Copy<T>(IReadOnlyList<T> values)
        {
            var result = new T[values.Count];
            for (int i = 0; i < result.Length; i++) result[i] = values[i];
            return result;
        }
    }
}
