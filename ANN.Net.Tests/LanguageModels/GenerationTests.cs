using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.LanguageModels;
using Xunit;
using W = ANN.Net.Tests.LanguageModels.WordTokenizer;

namespace ANN.Net.Tests.LanguageModels
{
    /// <summary>
    /// Nucleus sampling, repetition, frequency and presence penalties, and beam search
    /// </summary>
    public class GenerationTests
    {
        private static readonly WordTokenizer TOKENIZER = new WordTokenizer();

        // the next token depends only on the last one: greedy picks b after a (0.55) and then at best 0.25, while c
        // (0.45) is followed by d with 0.9
        private static readonly float[][] TRANSITIONS =
        {
            new[] { 0f, 0f, 0.97f, 0.01f, 0.01f, 0.01f },
            new[] { 0f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f },
            new[] { 0f, 0f, 0f, 0.55f, 0.45f, 0f },
            new[] { 0f, 0f, 0.25f, 0.25f, 0.25f, 0.25f },
            new[] { 0f, 0.02f, 0.02f, 0.02f, 0.04f, 0.9f },
            new[] { 0f, 0.9f, 0.1f, 0f, 0f, 0f },
        };

        private static ILanguageModel Model() => NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 6, ShuffleWindows = false, Seed = 1 },
                                                                                  TOKENIZER, new TransitionNetwork(TRANSITIONS));

        private static int[] Generate(GenerationSettings settings) => Model().Generate(new[] { W.A }, settings);

        [Fact]
        public void Greedy_TakesTheLocallyBestTokens()
        {
            Assert.Equal(new[] { W.B, W.A }, Generate(new GenerationSettings { Temperature = 0, MaxNewTokens = 2, StopAtEndToken = false }));
        }

        [Fact]
        public void BeamSearch_FindsTheMoreLikelySequence()
        {
            Assert.Equal(new[] { W.C, W.D }, Generate(new GenerationSettings { BeamWidth = 2, MaxNewTokens = 2, StopAtEndToken = false }));
        }

        [Fact]
        public void BeamSearch_StopsAtTheEndToken()
        {
            Assert.Equal(new[] { W.C, W.D }, Generate(new GenerationSettings { BeamWidth = 3, MaxNewTokens = 6 }));
        }

        [Fact]
        public void BeamSearch_LengthPenaltyFavoursLongerSequences()
        {
            // without the end token: a b . . . keeps 0.25 per token, a c d <eos> ends; with a strong length bonus
            // the beam that runs on to the limit wins over the one that ended
            int[] ended = Generate(new GenerationSettings { BeamWidth = 2, MaxNewTokens = 6, LengthPenalty = 0 });
            int[] longer = Generate(new GenerationSettings { BeamWidth = 2, MaxNewTokens = 6, LengthPenalty = 3 });

            Assert.True(longer.Length > ended.Length, $"{longer.Length} vs {ended.Length}");
        }

        [Fact]
        public void PresencePenalty_AvoidsTokensAlreadySeen()
        {
            // after a b, the tied candidates a and b were seen, so the next lowest is c
            Assert.Equal(new[] { W.B, W.C }, Generate(new GenerationSettings { Temperature = 0, MaxNewTokens = 2, StopAtEndToken = false, PresencePenalty = 1 }));
        }

        [Fact]
        public void Penalize_ScalesSeenLogProbabilitiesAndSubtractsCounts()
        {
            Quad[] probabilities = { 0.5f, 0.3f, 0.2f };
            Quad[] penalized = TokenSampler.Penalize(probabilities, new[] { 0, 0, 1 }, 2, 0.5f, 0.1f);

            double[] logits = { (Math.Log(0.5) * 2) - 1.0 - 0.1, (Math.Log(0.3) * 2) - 0.5 - 0.1, Math.Log(0.2) };
            double total = logits.Sum(Math.Exp);
            for (int i = 0; i < 3; i++) Assert.Equal(Math.Exp(logits[i]) / total, (float)penalized[i], 5);

            Assert.Same(probabilities, TokenSampler.Penalize(probabilities, new[] { 0 }, 1, 0, 0));
        }

        [Fact]
        public void TopP_SamplesOnlyFromTheNucleus()
        {
            Quad[] distribution = { 0.5f, 0.3f, 0.15f, 0.05f };
            var random = new Random(3);
            var seen = new HashSet<int>();
            for (int i = 0; i < 500; i++) seen.Add(TokenSampler.Sample(distribution, 1, 0, 0.6f, random));

            Assert.Equal(new[] { 0, 1 }, seen.OrderBy(x => x));

            for (int i = 0; i < 50; i++) Assert.Equal(0, TokenSampler.Sample(distribution, 1, 0, 0.45f, random));
        }

        [Fact]
        public void TopP_OneKeepsEveryToken()
        {
            Quad[] distribution = { 0.4f, 0.3f, 0.2f, 0.1f };
            var random = new Random(4);
            var seen = new HashSet<int>();
            for (int i = 0; i < 2000; i++) seen.Add(TokenSampler.Sample(distribution, 1, 0, 1, random));

            Assert.Equal(4, seen.Count);
        }

        [Theory]
        [InlineData(1.5f, 1, 0)]
        [InlineData(-0.1f, 1, 0)]
        [InlineData(0, 0, 0)]
        [InlineData(0, 1, -1)]
        public void RejectsInvalidSettings(float topP, float repetition, float lengthPenalty)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => Generate(new GenerationSettings
            {
                TopP = topP, RepetitionPenalty = repetition, LengthPenalty = lengthPenalty, BeamWidth = 2
            }));
        }

        /// <summary>
        /// Outputs at every position the transition row of the token there
        /// </summary>
        private sealed class TransitionNetwork : ISequenceNetwork
        {
            private readonly float[][] transitions;

            public TransitionNetwork(float[][] transitions)
            {
                this.transitions = transitions;
            }

            public Quad[][] Values { get; private set; }

            public Quad[][] Errors => null;

            public ICollection<LearningRateOptimizer> Optimizers { get; } = new List<LearningRateOptimizer>();

            public int InputDimension => transitions.Length;

            public int OutputDimension => transitions.Length;

            public int MaxSequenceLength => 16;

            public bool OutputApplySoftMax => true;

            public Quad[][] Propagate(Quad[][] sequence)
            {
                Values = sequence.Select(x => transitions[Array.IndexOf(x, (Quad)1)].Select(p => (Quad)p).ToArray()).ToArray();
                return Values;
            }

            public Quad Backpropagate(Quad[][] targets) => 0;
        }
    }
}
