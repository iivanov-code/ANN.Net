using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Data.Augmentation;
using Xunit;

namespace ANN.Net.Tests.Data
{
    /// <summary>
    /// The augmentation steps on small hand-computed examples, their random behaviour with fixed seeds, and the
    /// pipeline
    /// </summary>
    public class AugmentationTests
    {
        private static readonly SampleShape Image = new SampleShape(2, 3, 3);

        /// <summary>
        /// 2 x 3 x 3: channel 0 holds 1 .. 9 row by row, channel 1 holds 11 .. 19
        /// </summary>
        private static Quad[] Sample() => Enumerable.Range(0, 18).Select(i => (Quad)((i < 9 ? 1 : 2) + i)).ToArray();

        private static float[] Channel(Quad[] values, int channel, int size = 9) => values.Skip(channel * size).Take(size).Select(x => (float)x).ToArray();

        private static float[] Floats(params float[] values) => values;

        private static AugmentationContext Context(int seed = 1, SampleShape? shape = null, SampleShape? targetShape = null) =>
            new AugmentationContext(new Random(seed), shape ?? Image, targetShape);

        private static Quad[] Apply(ISampleAugmentation step, Quad[] input, int seed = 1, SampleShape? shape = null) => step.Apply(input, null, Context(seed, shape)).Input;

        [Fact]
        public void Flips_MirrorEveryChannel()
        {
            Quad[] input = Sample();

            Quad[] horizontal = Apply(new HorizontalFlip(), input);
            Assert.Equal(Floats(3, 2, 1, 6, 5, 4, 9, 8, 7), Channel(horizontal, 0));
            Assert.Equal(Floats(13, 12, 11, 16, 15, 14, 19, 18, 17), Channel(horizontal, 1));

            Quad[] vertical = Apply(new VerticalFlip(), input);
            Assert.Equal(Floats(7, 8, 9, 4, 5, 6, 1, 2, 3), Channel(vertical, 0));
            Assert.Equal(Floats(17, 18, 19, 14, 15, 16, 11, 12, 13), Channel(vertical, 1));

            // the input is never written to
            Assert.Equal(Sample().Select(x => (float)x), input.Select(x => (float)x));

            // a volume of 1 x 2 x 1 x 2 reverses its frames; a signal reverses its time axis
            Quad[] volume = Apply(new DepthFlip(), new Quad[] { 1, 2, 3, 4 }, shape: new SampleShape(1, 2, 1, 2));
            Assert.Equal(Floats(3, 4, 1, 2), volume.Select(x => (float)x));
            Assert.Equal(Floats(3, 2, 1, 6, 5, 4), Apply(new HorizontalFlip(), new Quad[] { 1, 2, 3, 4, 5, 6 }, shape: SampleShape.Signal(2, 3)).Select(x => (float)x));
        }

        [Fact]
        public void QuarterTurns_AreTransposeAndFlip()
        {
            Quad[] input = Sample();
            Quad[] once = Geometry.Rotate90(input, Image, 1);

            // counter-clockwise, as numpy's rot90
            Assert.Equal(Floats(3, 6, 9, 2, 5, 8, 1, 4, 7), Channel(once, 0));
            Assert.Equal(Floats(13, 16, 19, 12, 15, 18, 11, 14, 17), Channel(once, 1));

            // a quarter turn is the transpose turned upside down
            Quad[] transposed = new Quad[18];
            for (int c = 0; c < 2; c++)
            {
                for (int r = 0; r < 3; r++)
                {
                    for (int k = 0; k < 3; k++) transposed[(c * 9) + (r * 3) + k] = input[(c * 9) + (k * 3) + r];
                }
            }

            Assert.Equal(Geometry.Flip(transposed, Image, 1).Select(x => (float)x), once.Select(x => (float)x));
            Assert.Equal(Floats(9, 8, 7, 6, 5, 4, 3, 2, 1), Channel(Geometry.Rotate90(input, Image, 2), 0));
            Assert.Equal(input.Select(x => (float)x), Geometry.Rotate90(Geometry.Rotate90(once, Image, 2), Image, 1).Select(x => (float)x));

            // the random step turns 1, 2 or 3 times, and frames that are not square only by half turns
            var seen = new HashSet<string>();
            for (int seed = 0; seed < 40; seed++) seen.Add(string.Join(",", Channel(Apply(new RandomRotation90(1), input, seed), 0)));
            Assert.Equal(3, seen.Count);
            Assert.DoesNotContain(string.Join(",", Channel(input, 0)), seen);
            Assert.Equal(Floats(6, 5, 4, 3, 2, 1), Apply(new RandomRotation90(1), new Quad[] { 1, 2, 3, 4, 5, 6 }, shape: new SampleShape(1, 2, 3)).Select(x => (float)x));
            Assert.Throws<ArgumentException>(() => Geometry.Rotate90(new Quad[6], new SampleShape(1, 2, 3), 1));
        }

        [Fact]
        public void Rotation_SamplesBilinearlyAndMatchesQuarterTurns()
        {
            Quad[] input = Sample();
            Assert.Equal(Geometry.Rotate90(input, Image, 1).Select(x => (float)x), Geometry.Rotate(input, Image, 90, 0).Select(x => (float)x), new FloatComparer(1e-5f));
            Assert.Equal(Geometry.Rotate90(input, Image, 2).Select(x => (float)x), Geometry.Rotate(input, Image, 180, 0).Select(x => (float)x), new FloatComparer(1e-5f));

            // 45 degrees: the centre stays, the corners come from outside and blend with the fill
            Quad[] turned = Geometry.Rotate(input, Image, 45, -1);
            Assert.Equal(5, (float)turned[4], 5);

            // the top-left corner reads (row, column) = (1 - √2, 1) of the original: between the fill above and 2
            double root2 = Math.Sqrt(2);
            Assert.Equal(((root2 - 1) * -1) + ((2 - root2) * 2), (float)turned[0], 4);

            // the random step stays within its angle: no rotation at all for 0 degrees
            Assert.Equal(input.Select(x => (float)x), Apply(new RandomRotation(0), input).Select(x => (float)x), new FloatComparer(1e-6f));
            Assert.Throws<ArgumentException>(() => Apply(new RandomRotation(10), new Quad[3], shape: SampleShape.Signal(1, 3)));
        }

        [Fact]
        public void Shifts_PadByTheirMode()
        {
            Quad[] input = Sample();
            Assert.Equal(Floats(0, 4, 5, 0, 7, 8, 0, 0, 0), Channel(Geometry.Shift(input, Image, 0, 1, -1, PaddingMode.Constant, 0), 0));
            Assert.Equal(Floats(3, 2, 1, 6, 5, 4, 9, 8, 7), Channel(Geometry.Shift(input, Image, 0, 0, -2, PaddingMode.Reflect, 0), 0));
            Assert.Equal(Floats(1, 1, 1, 4, 4, 4, 7, 7, 7), Channel(Geometry.Shift(input, Image, 0, 0, -2, PaddingMode.Replicate, 0), 0));
            Assert.Equal(Floats(3, 1, 2, 6, 4, 5, 9, 7, 8), Channel(Geometry.Shift(input, Image, 0, 0, -1, PaddingMode.Wrap, 0), 0));
            Assert.Equal(Floats(5, 6, -1, 8, 9, -1, -1, -1, -1), Channel(Geometry.Shift(input, Image, 0, 1, 1, PaddingMode.Constant, -1), 0));

            // reflection repeats for paddings larger than the sample
            Assert.Equal(new[] { 1, 2, 1, 0, 1, 2, 1, 0 }, Enumerable.Range(-3, 8).Select(i => Geometry.Pad(i, 3, PaddingMode.Reflect)));
        }

        [Fact]
        public void RandomCrop_IsAShiftWithinThePadding()
        {
            Quad[] input = Sample();
            var candidates = new List<float[]>();
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++) candidates.Add(Geometry.Shift(input, Image, 0, dy, dx, PaddingMode.Reflect, 0).Select(x => (float)x).ToArray());
            }

            var seen = new HashSet<int>();
            for (int seed = 0; seed < 100; seed++)
            {
                float[] cropped = Apply(new RandomCrop(1, PaddingMode.Reflect), input, seed).Select(x => (float)x).ToArray();
                int match = candidates.FindIndex(x => x.SequenceEqual(cropped));
                Assert.True(match >= 0);
                seen.Add(match);
            }

            Assert.Equal(9, seen.Count);

            // translation by a fraction moves whole pixels within it
            for (int seed = 0; seed < 20; seed++)
            {
                float[] moved = Apply(new RandomTranslation(0.34f), input, seed).Select(x => (float)x).ToArray();
                Assert.Contains(candidates.Select((_, i) => i), i => Geometry.Shift(input, Image, 0, (i / 3) - 1, (i % 3) - 1, PaddingMode.Constant, 0).Select(x => (float)x).SequenceEqual(moved));
            }

            // a signal is padded along its length only
            Quad[] signal = { 1, 2, 3, 4 };
            for (int seed = 0; seed < 10; seed++)
            {
                float[] cropped = Apply(new RandomCrop(1), signal, seed, SampleShape.Signal(1, 4)).Select(x => (float)x).ToArray();
                Assert.Contains(cropped, new[] { Floats(0, 1, 2, 3), Floats(1, 2, 3, 4), Floats(2, 3, 4, 0) }, new SequenceComparer());
            }
        }

        [Fact]
        public void ResizedCrop_ResizesTheRegionBilinearly()
        {
            Quad[] input = Sample();
            Assert.Equal(Floats(1, 1.5f, 2, 2.5f, 3, 3.5f, 4, 4.5f, 5), Channel(Geometry.ResizeCrop(input, Image, 0, 0, 2, 2), 0));
            Assert.Equal(Floats(15, 15, 15, 15, 15, 15, 15, 15, 15), Channel(Geometry.ResizeCrop(input, Image, 1, 1, 1, 1), 1));
            Assert.Equal(input.Select(x => (float)x), Geometry.ResizeCrop(input, Image, 0, 0, 3, 3).Select(x => (float)x));

            // the whole area at ratio 1 keeps the sample; random crops stay within its values
            Assert.Equal(input.Select(x => (float)x), Apply(new RandomResizedCrop(1, 1, 1, 1), input).Select(x => (float)x));
            for (int seed = 0; seed < 20; seed++)
            {
                float[] channel = Channel(Apply(new RandomResizedCrop(0.2f), input, seed), 0);
                Assert.All(channel, x => Assert.InRange(x, 1, 9));
            }
        }

        [Fact]
        public void GeometricSteps_MoveMasksWithTheImage()
        {
            Quad[] input = Sample(), mask = Channel(input, 0).Select(x => (Quad)(x * 10)).ToArray();
            var maskShape = new SampleShape(1, 3, 3);
            foreach (ISampleAugmentation step in new ISampleAugmentation[] { new HorizontalFlip(1), new RandomCrop(1), new RandomRotation90(1), new RandomTranslation(0.5f) })
            {
                for (int seed = 0; seed < 5; seed++)
                {
                    (Quad[] image, Quad[] moved) = step.Apply(input, mask, Context(seed, Image, maskShape));
                    Assert.Equal(Channel(image, 0).Select(x => x * 10), moved.Select(x => (float)x));
                }
            }

            // without a target shape the target stays as it is
            Assert.Same(mask, new HorizontalFlip(1).Apply(input, mask, Context()).Target);
            Assert.Throws<ArgumentException>(() => new HorizontalFlip(1).Apply(input, new Quad[4], Context(1, Image, new SampleShape(1, 2, 2))));
        }

        [Fact]
        public void GaussianNoise_HasTheStandardDeviationAndKeepsTargets()
        {
            var shape = new SampleShape(1, 100, 100);
            Quad[] target = { 1 };
            (Quad[] noisy, Quad[] kept) = new GaussianNoise(0.5f).Apply(new Quad[shape.Size], target, Context(7, shape));
            double mean = noisy.Average(x => (float)x), deviation = Math.Sqrt(noisy.Average(x => ((float)x - mean) * ((float)x - mean)));
            Assert.InRange(mean, -0.02, 0.02);
            Assert.InRange(deviation, 0.49, 0.51);
            Assert.Same(target, kept);

            // the same seed gives the same noise
            Assert.Equal(noisy.Select(x => (float)x), new GaussianNoise(0.5f).Apply(new Quad[shape.Size], target, Context(7, shape)).Input.Select(x => (float)x));
        }

        [Fact]
        public void ColorJitter_ScalesBrightnessContrastAndSaturation()
        {
            var shape = new SampleShape(3, 2, 2);
            Quad[] grey = Enumerable.Repeat((Quad)0.5f, 12).ToArray();

            // brightness multiplies every value by one factor in [0.5, 1.5]
            float[] brighter = Apply(new ColorJitter(brightness: 0.5f), grey, 3, shape).Select(x => (float)x).ToArray();
            Assert.All(brighter, x => Assert.Equal(brighter[0], x, 6));
            Assert.InRange(brighter[0], 0.25f, 0.75f);
            Assert.NotEqual(0.5f, brighter[0]);

            // contrast keeps the mean; saturation leaves grey pixels (all channels equal) alone
            Quad[] ramp = Enumerable.Range(0, 12).Select(i => (Quad)(i / 11f)).ToArray();
            float[] contrasted = Apply(new ColorJitter(contrast: 0.5f), ramp, 3, shape).Select(x => (float)x).ToArray();
            Assert.Equal(0.5f, contrasted.Average(), 5);
            Assert.NotEqual(ramp.Select(x => (float)x), contrasted);
            Assert.Equal(Floats(0.5f, 0.5f, 0.5f), Apply(new ColorJitter(saturation: 0.9f), grey, 3, shape).Take(3).Select(x => (float)x));

            // saturation 1 with a factor of 0 would make every pixel its luminance; check the formula on one colour pixel
            Quad[] red = { 1, 0, 0 };
            float[] saturated = Apply(new ColorJitter(saturation: 0.5f), red, 5, new SampleShape(3, 1, 1)).Select(x => (float)x).ToArray();
            double factor = (saturated[0] - 0.299) / (1 - 0.299);
            Assert.Equal(0.299 * (1 - factor), saturated[1], 5);
            Assert.Equal(saturated[1], saturated[2], 6);

            // per channel, every channel gets its own gain
            float[] perChannel = Apply(new ColorJitter(brightness: 0.5f, perChannel: true), grey, 3, shape).Select(x => (float)x).ToArray();
            Assert.Equal(3, new[] { perChannel[0], perChannel[4], perChannel[8] }.Distinct().Count());
        }

        [Fact]
        public void Cutout_ErasesASquareCutOffByTheBorder()
        {
            var shape = new SampleShape(2, 6, 6);
            Quad[] ones = Enumerable.Repeat((Quad)1, shape.Size).ToArray();
            var areas = new HashSet<int>();
            for (int seed = 0; seed < 60; seed++)
            {
                Quad[] cut = Apply(new Cutout(2), ones, seed, shape);
                int[] zeros = Enumerable.Range(0, 36).Where(i => (float)cut[i] == 0).ToArray();

                // the same box in both channels, a rectangle of at most 2 x 2
                Assert.Equal(zeros, Enumerable.Range(0, 36).Where(i => (float)cut[36 + i] == 0));
                int rows = zeros.Select(i => i / 6).Distinct().Count(), columns = zeros.Select(i => i % 6).Distinct().Count();
                Assert.Equal(rows * columns, zeros.Length);
                Assert.InRange(rows, 1, 2);
                Assert.InRange(columns, 1, 2);
                areas.Add(zeros.Length);
            }

            Assert.Equal(new[] { 1, 2, 4 }, areas.OrderBy(x => x));
        }

        [Fact]
        public void RandomErasing_ErasesTheDrawnArea()
        {
            var shape = new SampleShape(1, 10, 10);
            Quad[] ones = Enumerable.Repeat((Quad)1, shape.Size).ToArray();
            for (int seed = 0; seed < 10; seed++)
            {
                Quad[] erased = Apply(new RandomErasing(0.1f, 0.1f, 1, 1, probability: 1), ones, seed, shape);
                Assert.Equal(9, erased.Count(x => (float)x == 0));
            }

            // random values instead of a constant
            Quad[] noisy = Apply(new RandomErasing(0.25f, 0.25f, 1, 1, fill: null), ones, 1, shape);
            Assert.Equal(75, noisy.Count(x => (float)x == 1));
        }

        [Fact]
        public void Beta_HasTheMeanAndVarianceOfItsParameters()
        {
            var random = new AugmentationRandom(3);
            foreach ((double a, double b) in new[] { (0.2, 0.2), (1.0, 1.0), (2.0, 5.0) })
            {
                double[] draws = Enumerable.Range(0, 20000).Select(_ => Draw.Beta(random, a, b)).ToArray();
                double mean = draws.Average(), variance = draws.Average(x => (x - mean) * (x - mean));
                double expectedMean = a / (a + b), expectedVariance = a * b / ((a + b) * (a + b) * (a + b + 1));
                Assert.All(draws, x => Assert.InRange(x, 0, 1));
                Assert.InRange(mean, expectedMean - 0.01, expectedMean + 0.01);
                Assert.InRange(variance, expectedVariance * 0.95, expectedVariance * 1.05);
            }
        }

        [Fact]
        public void Mixup_BlendsInputsAndTargetsByTheSameLambda()
        {
            for (int seed = 0; seed < 20; seed++)
            {
                Quad[][] inputs = { new Quad[] { 0, 0 }, new Quad[] { 1, 1 }, new Quad[] { 0, 0 }, new Quad[] { 1, 1 } };
                Quad[][] targets = { new Quad[] { 1, 0 }, new Quad[] { 0, 1 }, new Quad[] { 1, 0 }, new Quad[] { 0, 1 } };
                Quad[] first = inputs[0];
                new Mixup(0.4f).Apply(inputs, targets, Context(seed));

                Assert.Equal(0, (float)first[0]);
                for (int i = 0; i < 4; i++)
                {
                    Assert.Equal((float)inputs[i][0], (float)inputs[i][1]);
                    Assert.Equal((float)inputs[i][0], (float)targets[i][1], 5);
                    Assert.Equal(1, (float)targets[i][0] + (float)targets[i][1], 5);
                }
            }
        }

        [Fact]
        public void CutMix_PastesABoxAndMixesTargetsByItsArea()
        {
            var shape = new SampleShape(1, 4, 4);
            bool mixed = false;
            for (int seed = 0; seed < 30; seed++)
            {
                Quad[][] inputs = { new Quad[16], Enumerable.Repeat((Quad)1, 16).ToArray() };
                Quad[][] targets = { new Quad[] { 1, 0 }, new Quad[] { 0, 1 } };
                new CutMix().Apply(inputs, targets, Context(seed, shape));
                for (int i = 0; i < 2; i++)
                {
                    // the share of the partner's values is the target of its class
                    Assert.Equal(inputs[i].Average(x => (float)x), (float)targets[i][1], 5);
                }

                mixed |= (float)targets[0][1] is > 0 and < 1;
            }

            Assert.True(mixed);

            // masks get the partner's box
            for (int seed = 0; seed < 10; seed++)
            {
                Quad[][] inputs = { new Quad[16], Enumerable.Repeat((Quad)1, 16).ToArray() };
                Quad[][] masks = { new Quad[16], Enumerable.Repeat((Quad)1, 16).ToArray() };
                new CutMix().Apply(inputs, masks, Context(seed, shape, shape));
                for (int i = 0; i < 2; i++) Assert.Equal(inputs[i].Select(x => (float)x), masks[i].Select(x => (float)x));
            }
        }

        [Fact]
        public void Pipeline_IsDeterministicWithASeedAndAppliesStepsByTheirProbability()
        {
            Quad[] input = Sample();
            AugmentationPipeline Pipeline(int seed) => new AugmentationPipeline(Image) { new HorizontalFlip(), new RandomCrop(1), new GaussianNoise(0.1f) }.WithSeed(seed);

            float[][] first = Enumerable.Range(0, 5).Select(_ => (float[])null).ToArray();
            AugmentationPipeline a = Pipeline(4), b = Pipeline(4), c = Pipeline(5);
            for (int i = 0; i < 5; i++)
            {
                first[i] = a.Apply(input).Select(x => (float)x).ToArray();
                Assert.Equal(first[i], b.Apply(input).Select(x => (float)x));
            }

            Assert.NotEqual(first[0], c.Apply(input).Select(x => (float)x));
            Assert.NotEqual(first[0], first[1]);
            a.Reset();
            Assert.Equal(first[0], a.Apply(input).Select(x => (float)x));

            // a step of probability 0.3 applies to about 30 % of the samples, one of 0 never
            var flips = new AugmentationPipeline(Image) { new HorizontalFlip(0.3f), new VerticalFlip(0) }.WithSeed(1);
            float[] original = input.Select(x => (float)x).ToArray(), flipped = Geometry.Flip(input, Image, 2).Select(x => (float)x).ToArray();
            int count = 0;
            for (int i = 0; i < 2000; i++)
            {
                float[] result = flips.Apply(input).Select(x => (float)x).ToArray();
                if (result.SequenceEqual(flipped)) count++;
                else Assert.Equal(original, result);
            }

            Assert.InRange(count, 540, 660);
            Assert.Throws<ArgumentOutOfRangeException>(() => new HorizontalFlip(1.5f));
        }

        [Fact]
        public void Pipeline_AppliesBatchStepsInOrderAndRefusesStepsOfTheOtherKind()
        {
            var pipeline = new AugmentationPipeline(SampleShape.Signal(1, 2)) { new HorizontalFlip(1), new Mixup() }.WithSeed(2);
            Quad[][] inputs = { new Quad[] { 0, 1 }, new Quad[] { 1, 0 } }, targets = { new Quad[] { 1, 0 }, new Quad[] { 0, 1 } };
            (Quad[][] newInputs, Quad[][] newTargets) = pipeline.ApplyBatch(inputs, targets);

            Assert.Equal(0, (float)inputs[0][0]);
            Assert.All(newTargets, x => Assert.Equal(1, (float)x[0] + (float)x[1], 5));
            Assert.All(newInputs, x => Assert.Equal(1, (float)x[0] + (float)x[1], 5));

            Assert.Throws<NotSupportedException>(() => new AugmentationPipeline { new TimeMasking(2) }.ApplyBatch(inputs, targets));
            Assert.Throws<NotSupportedException>(() => new AugmentationPipeline { new HorizontalFlip() }.ApplySequences(new[] { new[] { new Quad[1] } }, new Quad[1][][]));
            Assert.Throws<ArgumentException>(() => new AugmentationPipeline { new TokenSwap() });
            Assert.Throws<ArgumentException>(() => new AugmentationPipeline(Image) { new HorizontalFlip(1) }.Apply(new Quad[5]));
        }

        [Fact]
        public void RandomState_ContinuesWhereItWasSaved()
        {
            var random = new AugmentationRandom(9);
            for (int i = 0; i < 100; i++) random.NextDouble();
            ulong[] state = random.State;
            double[] next = Enumerable.Range(0, 10).Select(_ => random.NextDouble()).ToArray();

            var resumed = new AugmentationRandom(1) { State = state };
            Assert.Equal(next, Enumerable.Range(0, 10).Select(_ => resumed.NextDouble()));
            Assert.All(Enumerable.Range(0, 1000).Select(_ => resumed.Next(7)), x => Assert.InRange(x, 0, 6));
            Assert.NotEqual(new AugmentationRandom(1).NextDouble(), new AugmentationRandom(2).NextDouble());
        }

        private sealed class FloatComparer : IEqualityComparer<float>
        {
            private readonly float tolerance;

            public FloatComparer(float tolerance) => this.tolerance = tolerance;

            public bool Equals(float x, float y) => Math.Abs(x - y) <= tolerance;

            public int GetHashCode(float obj) => 0;
        }

        private sealed class SequenceComparer : IEqualityComparer<float[]>
        {
            public bool Equals(float[] x, float[] y) => x.SequenceEqual(y);

            public int GetHashCode(float[] obj) => 0;
        }
    }

    internal static class AugmentationPipelineTestExtensions
    {
        public static AugmentationPipeline WithSeed(this AugmentationPipeline pipeline, int seed)
        {
            pipeline.Seed = seed;
            return pipeline;
        }
    }
}
