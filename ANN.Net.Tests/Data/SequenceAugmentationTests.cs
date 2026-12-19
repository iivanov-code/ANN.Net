using System;
using System.Linq;
using ANN.Net.Data.Augmentation;
using Xunit;

namespace ANN.Net.Tests.Data
{
    /// <summary>
    /// Augmentation of vector sequences and of token ids, and how targets stay aligned
    /// </summary>
    public class SequenceAugmentationTests
    {
        /// <summary>
        /// Position t holds (t, 10 t, 100 t); its target holds t
        /// </summary>
        private static (Quad[][] Sequence, Quad[][] Targets) Numbered(int length) =>
            (Enumerable.Range(0, length).Select(t => new Quad[] { t, 10 * t, 100 * t }).ToArray(), Enumerable.Range(0, length).Select(t => new Quad[] { t }).ToArray());

        [Fact]
        public void TimeMasking_ZeroesStretchesOfInputsOnly()
        {
            (Quad[][] sequence, Quad[][] targets) = Numbered(10);
            for (int seed = 0; seed < 20; seed++)
            {
                (Quad[][] masked, Quad[][] kept) = new TimeMasking(3).Apply(sequence, targets, new Random(seed));
                int[] zeroed = Enumerable.Range(1, 9).Where(t => masked[t].All(x => (float)x == 0)).ToArray();
                Assert.Same(targets, kept);
                // position 0 is zero anyway, so a mask counts from position 1 on, unless it covers position 0
                Assert.InRange(zeroed.Length, masked[0] == sequence[0] ? 1 : 0, 3);
                Assert.True(zeroed.Length == 0 || zeroed[^1] - zeroed[0] == zeroed.Length - 1);
                Assert.All(Enumerable.Range(1, 9).Except(zeroed), t => Assert.Same(sequence[t], masked[t]));
            }

            Assert.Equal(1, (float)sequence[1][0]);
        }

        [Fact]
        public void FeatureMasking_ZeroesTheSameFeaturesEverywhere()
        {
            (Quad[][] sequence, Quad[][] targets) = Numbered(5);
            (Quad[][] masked, _) = new FeatureMasking(1).Apply(sequence, targets, new Random(3));
            int feature = Enumerable.Range(0, 3).Single(f => (float)masked[4][f] == 0);
            Assert.All(masked, x => Assert.Equal(0, (float)x[feature]));
            Assert.All(Enumerable.Range(1, 4), t => Assert.Equal(3 - 1, Enumerable.Range(0, 3).Count(f => (float)masked[t][f] != 0)));
        }

        [Fact]
        public void TimeShiftAndCrop_KeepTargetsAligned()
        {
            (Quad[][] sequence, Quad[][] targets) = Numbered(8);
            bool shifted = false;
            for (int seed = 0; seed < 20; seed++)
            {
                (Quad[][] moved, Quad[][] movedTargets) = new RandomTimeShift(3).Apply(sequence, targets, new Random(seed));
                Assert.Equal(8, moved.Length);
                // a rotation by at most 3 positions either way, with every target still beside its position
                int first = (int)(float)moved[0][0];
                for (int t = 0; t < 8; t++)
                {
                    Assert.Equal((first + t) % 8, (float)moved[t][0]);
                    Assert.Equal((float)moved[t][0], (float)movedTargets[t][0]);
                }

                Assert.True(first <= 3 || first >= 5);
                shifted |= first != 0;

                (Quad[][] cropped, Quad[][] croppedTargets) = new RandomTimeCrop(5).Apply(sequence, targets, new Random(seed));
                Assert.Equal(5, cropped.Length);
                Assert.Equal(cropped.Select(x => (float)x[0]), croppedTargets.Select(x => (float)x[0]));
                Assert.Equal(Enumerable.Range((int)(float)cropped[0][0], 5).Select(x => (float)x), cropped.Select(x => (float)x[0]));
            }

            Assert.True(shifted);

            // without wrapping, new positions are zero vectors without targets; a target for the whole sequence stays
            (Quad[][] padded, Quad[][] paddedTargets) = new RandomTimeShift(2, wrap: false).Apply(sequence, targets, new Random(1));
            Assert.All(Enumerable.Range(0, 8).Where(t => paddedTargets[t] == null), t => Assert.All(padded[t], x => Assert.Equal(0, (float)x)));
            Quad[][] single = { new Quad[] { 1 } };
            Assert.Same(single, new RandomTimeShift(2).Apply(sequence, single, new Random(1)).Targets);
        }

        [Fact]
        public void GaussianNoise_AddsNoiseToEveryPosition()
        {
            (Quad[][] sequence, Quad[][] targets) = Numbered(200);
            (Quad[][] noisy, Quad[][] kept) = new GaussianNoise(0.1f).Apply(sequence, targets, new Random(2));
            double[] noise = noisy.Zip(sequence).SelectMany(x => x.First.Zip(x.Second, (a, b) => (double)((float)a - (float)b))).ToArray();
            Assert.Same(targets, kept);
            Assert.InRange(noise.Average(), -0.02, 0.02);
            Assert.InRange(Math.Sqrt(noise.Average(x => x * x)), 0.09, 0.11);
        }

        [Fact]
        public void TokenMasking_FollowsTheEightyTenTenRule()
        {
            const int Mask = 999, Vocabulary = 50;
            var random = new AugmentationRandom(5);
            int[] tokens = Enumerable.Range(0, 20000).Select(i => i % Vocabulary).ToArray();
            TokenSequence masked = new TokenMasking(Mask, Vocabulary) { ProtectedTokens = new[] { 0 } }.Apply(new TokenSequence(tokens), random);

            int chosen = masked.Masked.Count(x => x), toMask = 0, kept = 0;
            for (int i = 0; i < tokens.Length; i++)
            {
                if (!masked.Masked[i])
                {
                    Assert.Equal(tokens[i], masked.Tokens[i]);
                    continue;
                }

                Assert.NotEqual(0, tokens[i]);
                if (masked.Tokens[i] == Mask) toMask++;
                else if (masked.Tokens[i] == tokens[i]) kept++;
            }

            Assert.InRange(chosen / (tokens.Length * 0.98), 0.14, 0.16);
            Assert.InRange(toMask / (double)chosen, 0.77, 0.83);
            Assert.InRange(kept / (double)chosen, 0.08, 0.13);

            // the targets are the tokens before masking at the chosen positions
            int[] mlm = masked.MaskedTargets();
            Assert.All(Enumerable.Range(0, tokens.Length), i => Assert.Equal(masked.Masked[i] ? tokens[i] : -1, mlm[i]));

            // everything to the mask token
            TokenSequence all = new TokenMasking(Mask, Vocabulary, rate: 1, maskShare: 1, randomShare: 0).Apply(new TokenSequence(new[] { 4, 5, 6 }, new[] { 1, 2, 3 }), random);
            Assert.Equal(new[] { Mask, Mask, Mask }, all.Tokens);
            Assert.Equal(new[] { 4, 5, 6 }, all.MaskedTargets());
            Assert.Equal(new[] { 1, 2, 3 }, all.Labels);
        }

        [Fact]
        public void SpanMasking_MasksSpansUpToTheRate()
        {
            int[] tokens = Enumerable.Range(1, 200).ToArray();
            TokenSequence masked = new SpanMasking(0, rate: 0.2f, meanSpanLength: 4).Apply(new TokenSequence(tokens), new AugmentationRandom(3));
            int count = masked.Masked.Count(x => x);
            Assert.InRange(count, 35, 40);
            Assert.All(Enumerable.Range(0, 200).Where(i => masked.Masked[i]), i => Assert.Equal(0, masked.Tokens[i]));
            Assert.Equal(tokens.Where((_, i) => masked.Masked[i]), masked.MaskedTargets().Where(x => x >= 0));

            // spans: fewer runs than masked tokens
            int runs = Enumerable.Range(0, 200).Count(i => masked.Masked[i] && (i == 0 || !masked.Masked[i - 1]));
            Assert.True(runs < count / 2, $"{runs} runs of {count}");
        }

        [Fact]
        public void DeletionSwapAndInsertion_MoveLabelsWithTheirTokens()
        {
            int[] tokens = Enumerable.Range(1, 30).ToArray(), labels = tokens.Select(x => x * 10).ToArray();
            var random = new AugmentationRandom(8);

            TokenSequence deleted = new TokenDeletion(0.5f).Apply(new TokenSequence(tokens, labels), random);
            Assert.InRange(deleted.Count, 5, 25);
            Assert.All(Enumerable.Range(0, deleted.Count), i => Assert.Equal(deleted.Tokens[i] * 10, deleted.Labels[i]));
            Assert.All(Enumerable.Range(0, deleted.Count), i => Assert.Equal(deleted.Tokens[i] - 1, deleted.Sources[i]));
            Assert.Equal(deleted.Sources.OrderBy(x => x), deleted.Sources);
            Assert.Equal(1, new TokenDeletion(1).Apply(new TokenSequence(tokens), random).Count);

            TokenSequence swapped = new TokenSwap().Apply(new TokenSequence(tokens, labels), random);
            Assert.Equal(2, Enumerable.Range(0, 30).Count(i => swapped.Tokens[i] != tokens[i]));
            Assert.All(Enumerable.Range(0, 30), i => Assert.Equal(swapped.Tokens[i] * 10, swapped.Labels[i]));

            TokenSequence inserted = new TokenInsertion(count: 3, vocabularySize: 5).Apply(new TokenSequence(tokens, labels), random);
            Assert.Equal(33, inserted.Count);
            int[] added = Enumerable.Range(0, 33).Where(i => inserted.Sources[i] < 0).ToArray();
            Assert.Equal(3, added.Length);
            Assert.All(added, i => Assert.Equal(-1, inserted.Labels[i]));
            Assert.All(added, i => Assert.InRange(inserted.Tokens[i], 0, 4));
            Assert.Equal(tokens, Enumerable.Range(0, 33).Where(i => inserted.Sources[i] >= 0).Select(i => inserted.Tokens[i]));

            // copies of the sequence's own tokens without a vocabulary; protected tokens are never deleted or swapped
            TokenSequence copied = new TokenInsertion(count: 2).Apply(new TokenSequence(tokens), random);
            Assert.All(Enumerable.Range(0, 32).Where(i => copied.Sources[i] < 0), i => Assert.Contains(copied.Tokens[i], tokens));
            TokenSequence guarded = new TokenDeletion(1) { ProtectedTokens = new[] { 1, 30 } }.Apply(new TokenSequence(tokens), random);
            Assert.Equal(new[] { 1, 30 }, guarded.Tokens);
        }

        [Fact]
        public void TokenPipeline_IsDeterministicWithASeed()
        {
            int[] tokens = Enumerable.Range(1, 40).ToArray();
            TokenAugmentationPipeline Pipeline(int seed) => new TokenAugmentationPipeline { new TokenDeletion(0.1f), new TokenSwap(2, probability: 0.5f), new TokenMasking(0, 41) }.Seeded(seed);

            TokenAugmentationPipeline a = Pipeline(3), b = Pipeline(3);
            for (int i = 0; i < 5; i++) Assert.Equal(a.Apply(tokens).Tokens, b.Apply(tokens).Tokens);
            Assert.NotEqual(Pipeline(3).Apply(tokens).Tokens, Pipeline(4).Apply(tokens).Tokens);
            Assert.Equal(3, a.Count);
        }
    }

    internal static class TokenPipelineTestExtensions
    {
        public static TokenAugmentationPipeline Seeded(this TokenAugmentationPipeline pipeline, int seed)
        {
            pipeline.Seed = seed;
            return pipeline;
        }
    }
}
