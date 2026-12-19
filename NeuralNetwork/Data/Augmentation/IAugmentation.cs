using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// One step of an augmentation pipeline
    /// </summary>
    public interface IAugmentation
    {
        /// <summary>
        /// Chance in [0, 1] that the pipeline applies the step to a sample (or, for a batch step, to a batch). The step's
        /// own Apply always applies it
        /// </summary>
        float Probability { get; }
    }

    /// <summary>
    /// Augments one vector sample: an image, volume or signal of the context's shape, or a plain vector
    /// </summary>
    public interface ISampleAugmentation : IAugmentation
    {
        /// <summary>
        /// The augmented input and target. Geometric steps move a target of <see cref="AugmentationContext.TargetShape"/>
        /// (a segmentation mask, say) with the input; other targets come back as given. The given arrays are never written
        /// to; unchanged ones may come back as they are
        /// </summary>
        (Quad[] Input, Quad[] Target) Apply(Quad[] input, Quad[] target, AugmentationContext context);
    }

    /// <summary>
    /// Augments a whole batch, for steps that mix samples (mixup, cutmix) and so change the targets too
    /// </summary>
    public interface IBatchAugmentation : IAugmentation
    {
        /// <summary>
        /// Replaces entries of <paramref name="inputs"/> and <paramref name="targets"/> with new arrays; the arrays they
        /// held are never written to
        /// </summary>
        void Apply(Quad[][] inputs, Quad[][] targets, AugmentationContext context);
    }

    /// <summary>
    /// Augments one sequence of vectors (positions x features) and its targets, as <c>FitSequences</c> trains on them
    /// </summary>
    public interface ISequenceAugmentation : IAugmentation
    {
        /// <summary>
        /// The augmented sequence and targets; the given arrays are never written to
        /// </summary>
        (Quad[][] Sequence, Quad[][] Targets) Apply(Quad[][] sequence, Quad[][] targets, Random random);
    }

    /// <summary>
    /// The random numbers and the layouts a sample or batch step works with
    /// </summary>
    public sealed class AugmentationContext
    {
        public AugmentationContext(Random random, SampleShape? shape = null, SampleShape? targetShape = null)
        {
            Random = random ?? throw new ArgumentNullException(nameof(random));
            Shape = shape;
            TargetShape = targetShape;
        }

        public Random Random { get; }

        /// <summary>
        /// Layout of the inputs; null treats an input as a 1-D signal of one channel
        /// </summary>
        public SampleShape? Shape { get; }

        /// <summary>
        /// Layout of targets that are images of the same height, width and depth as the inputs (segmentation masks,
        /// dense predictions): geometric steps then move them with the inputs. Null leaves targets in place
        /// </summary>
        public SampleShape? TargetShape { get; }

        /// <summary>
        /// The shape of <paramref name="input"/>, checked against its length
        /// </summary>
        internal SampleShape ShapeOf(Quad[] input)
        {
            ArgumentNullException.ThrowIfNull(input);
            SampleShape shape = Shape ?? SampleShape.Signal(1, Math.Max(1, input.Length));
            if (input.Length != shape.Size) throw new ArgumentException($"A sample of shape {shape} has {shape.Size} values, not {input.Length}", nameof(input));
            return shape;
        }

        /// <summary>
        /// The shape of a target that moves with the input, or null
        /// </summary>
        internal SampleShape? TargetShapeOf(Quad[] target, SampleShape input)
        {
            if (TargetShape is not SampleShape shape || target == null) return null;
            if (!shape.SameSpace(input)) throw new ArgumentException($"Targets of shape {shape} do not cover inputs of shape {input}", nameof(target));
            if (target.Length != shape.Size) throw new ArgumentException($"A target of shape {shape} has {shape.Size} values, not {target.Length}", nameof(target));
            return shape;
        }
    }
}
