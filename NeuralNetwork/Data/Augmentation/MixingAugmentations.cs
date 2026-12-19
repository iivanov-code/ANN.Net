using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// Mixup (Zhang et al.): every sample of the batch is blended with a partner from a random order of the batch,
    /// x = λ x + (1 - λ) x', and so are the targets, which become soft labels. One λ ~ Beta(α, α) per batch. A sample
    /// may draw itself as partner and stay as it is; a batch of one is unchanged
    /// </summary>
    public sealed class Mixup : AugmentationStep, IBatchAugmentation
    {
        public Mixup(float alpha = 0.2f, float probability = 1)
            : base(probability)
        {
            CheckPositive(alpha, nameof(alpha));
            Alpha = alpha;
        }

        /// <summary>
        /// α of the Beta(α, α) distribution of λ: small values keep most samples close to one of the pair
        /// </summary>
        public float Alpha { get; }

        public void Apply(Quad[][] inputs, Quad[][] targets, AugmentationContext context)
        {
            CutMix.Check(inputs, targets, context);
            double lambda = Draw.Beta(context.Random, Alpha, Alpha);
            int[] partner = Draw.Permutation(context.Random, inputs.Length);
            var (originalInputs, originalTargets) = ((Quad[][])inputs.Clone(), (Quad[][])targets.Clone());
            for (int i = 0; i < inputs.Length; i++)
            {
                inputs[i] = Blend(originalInputs[i], originalInputs[partner[i]], lambda);
                targets[i] = Blend(originalTargets[i], originalTargets[partner[i]], lambda);
            }
        }

        internal static Quad[] Blend(Quad[] a, Quad[] b, double lambda)
        {
            if (a.Length != b.Length) throw new ArgumentException("Mixed samples must have the same length", nameof(b));
            var result = new Quad[a.Length];
            for (int i = 0; i < a.Length; i++) result[i] = (Quad)((lambda * (float)a[i]) + ((1 - lambda) * (float)b[i]));
            return result;
        }
    }

    /// <summary>
    /// CutMix (Yun et al.): a box of every sample is replaced by the same box of a partner from a random order of the
    /// batch. λ ~ Beta(α, α) sets the box to about 1 - λ of the positions (the same share on every axis longer than 1:
    /// a rectangle of an image, a stretch of a signal, a cuboid of a volume); the centre is anywhere, so the box may be
    /// cut off by the border, and the targets are blended by the share actually kept. Targets of the context's
    /// <see cref="AugmentationContext.TargetShape"/> (masks) get the partner's box instead. One box per batch
    /// </summary>
    public sealed class CutMix : AugmentationStep, IBatchAugmentation
    {
        public CutMix(float alpha = 1, float probability = 1)
            : base(probability)
        {
            CheckPositive(alpha, nameof(alpha));
            Alpha = alpha;
        }

        public float Alpha { get; }

        public void Apply(Quad[][] inputs, Quad[][] targets, AugmentationContext context)
        {
            Check(inputs, targets, context);
            if (inputs.Length == 0) return;

            SampleShape shape = context.ShapeOf(inputs[0]);
            double lambda = Draw.Beta(context.Random, Alpha, Alpha);
            int axes = 0;
            for (int axis = 0; axis < 3; axis++)
            {
                if (shape.Extent(axis) > 1) axes++;
            }

            var box = new (int Start, int Length)[3];
            double side = axes == 0 ? 0 : Math.Pow(1 - lambda, 1.0 / axes);
            int boxed = 1;
            for (int axis = 0; axis < 3; axis++)
            {
                int extent = shape.Extent(axis);
                if (extent == 1)
                {
                    box[axis] = (0, axes == 0 ? 0 : 1);
                    continue;
                }

                int length = (int)Math.Round(extent * side), centre = context.Random.Next(extent);
                int start = Math.Clamp(centre - (length / 2), 0, extent), end = Math.Clamp(centre + (length / 2), 0, extent);
                box[axis] = (start, end - start);
                boxed *= end - start;
            }

            if (axes == 0) boxed = 0;
            double kept = 1 - ((double)boxed / shape.Positions);
            int[] partner = Draw.Permutation(context.Random, inputs.Length);
            var (originalInputs, originalTargets) = ((Quad[][])inputs.Clone(), (Quad[][])targets.Clone());
            for (int i = 0; i < inputs.Length; i++)
            {
                if (context.ShapeOf(originalInputs[i]) != shape) throw new ArgumentException("The samples of a batch must have the same shape", nameof(inputs));
            }

            for (int i = 0; i < inputs.Length; i++)
            {
                Quad[] mixed = (Quad[])originalInputs[i].Clone();
                Geometry.Paste(mixed, shape, box, originalInputs[partner[i]], null);
                inputs[i] = mixed;

                SampleShape? own = context.TargetShapeOf(originalTargets[i], shape), other = context.TargetShapeOf(originalTargets[partner[i]], shape);
                if (own is SampleShape targetShape && other.HasValue)
                {
                    Quad[] mask = (Quad[])originalTargets[i].Clone();
                    Geometry.Paste(mask, targetShape, box, originalTargets[partner[i]], null);
                    targets[i] = mask;
                }
                else
                {
                    targets[i] = Mixup.Blend(originalTargets[i], originalTargets[partner[i]], kept);
                }
            }
        }

        internal static void Check(Quad[][] inputs, Quad[][] targets, AugmentationContext context)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            ArgumentNullException.ThrowIfNull(context);
            if (inputs.Length != targets.Length) throw new ArgumentException("Every input needs a target", nameof(targets));
            if (Array.Exists(targets, x => x == null)) throw new ArgumentException("Mixing samples needs the target of every sample", nameof(targets));
        }
    }
}
