using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Reinforcement;
using ANN.Net.Tests.LanguageModels;
using Xunit;

namespace ANN.Net.Tests.Reinforcement
{
    /// <summary>
    /// GRPO and GSPO: group advantages, sequence ratios and the gradients of their losses by hand and against
    /// finite differences, the language model as a policy, and learning on a toy task
    /// </summary>
    public class GroupPolicyTests
    {
        private static Quad[] V(params double[] values) => values.Select(x => (Quad)x).ToArray();

        private static Quad[] Log(params double[] probabilities) => probabilities.Select(x => (Quad)Math.Log(x)).ToArray();

        private static void AssertGradient(Func<double> loss, IReadOnlyList<Quad[]> values, IReadOnlyList<Quad[]> gradients, string name)
        {
            const double step = 1e-3;
            for (int v = 0; v < values.Count; v++)
            {
                for (int k = 0; k < values[v].Length; k++)
                {
                    Quad original = values[v][k];
                    values[v][k] = (Quad)(original + step);
                    double plus = loss();
                    values[v][k] = (Quad)(original - step);
                    double minus = loss();
                    values[v][k] = original;

                    double numeric = (plus - minus) / (2 * step);
                    Assert.True(Math.Abs(numeric - gradients[v][k]) <= 3e-3 * Math.Max(1, Math.Abs(numeric)),
                                $"{name} sequence {v} token {k}: numeric {numeric} vs analytic {(float)gradients[v][k]}");
                }
            }
        }

        /// <summary>
        /// A policy that is never sampled or trained, for the tests of the losses
        /// </summary>
        private static ISequencePolicy Unused() =>
            new VectorSequencePolicy(new CategoricalPolicy(Networks.Matrix(2, 2, 3, seed: 1, rate: 0, softMax: true)), (_, _) => V(0, 0));

        private static Quad NoReward(int[] prompt, int[] completion) => 0;

        /// <summary>
        /// Three completions of lengths 2, 3 and 1, the first with a token whose ratio 1.5 is clipped (A &gt; 0)
        /// </summary>
        private static List<GroupSample> Samples(bool reference) => new List<GroupSample>
        {
            new GroupSample { Prompt = new[] { 1 }, Completion = new[] { 0, 2 }, OldLogProbabilities = Log(0.4, 0.5), Advantage = (Quad)1.2,
                              ReferenceLogProbabilities = reference ? Log(0.5, 0.3) : null },
            new GroupSample { Prompt = new[] { 1 }, Completion = new[] { 1, 1, 0 }, OldLogProbabilities = Log(0.2, 0.6, 0.3), Advantage = (Quad)(-0.7),
                              ReferenceLogProbabilities = reference ? Log(0.25, 0.5, 0.35) : null },
            new GroupSample { Prompt = new[] { 2 }, Completion = new[] { 2 }, OldLogProbabilities = Log(0.7), Advantage = (Quad)0.4,
                              ReferenceLogProbabilities = reference ? Log(0.6) : null }
        };

        private static List<Quad[]> Current() => new List<Quad[]> { Log(0.6, 0.45), Log(0.25, 0.5, 0.33), Log(0.65) };

        [Fact]
        public void GroupAdvantages_ByHand()
        {
            Quad[] advantages = GroupPolicyOptimization.GroupAdvantages(V(3, 1, 2), 0);
            double deviation = Math.Sqrt(2 / 3.0);
            Assert.Equal(new[] { 1 / deviation, -1 / deviation, 0 }, advantages.Select(x => (double)x), new ToleranceComparer(1e-5));

            Assert.Equal(new[] { 0.5 / (0.5 + 1e-4), -0.5 / (0.5 + 1e-4) }, GroupPolicyOptimization.GroupAdvantages(V(1, 0)).Select(x => (double)x), new ToleranceComparer(1e-5));
            Assert.All(GroupPolicyOptimization.GroupAdvantages(V(2, 2, 2)), x => Assert.Equal(0, x));
            Assert.Equal(new[] { 1.0, -1, 0 }, GroupPolicyOptimization.GroupAdvantages(V(3, 1, 2), scale: false).Select(x => (double)x), new ToleranceComparer(1e-6));
        }

        [Fact]
        public void SequenceRatio_IsTheGeometricMeanOfTheTokenRatios()
        {
            Assert.Equal(Math.Sqrt(2), GroupSequencePolicyOptimization.SequenceRatio(Log(0.5, 0.25), Log(0.25, 0.25)), 5);
            Assert.Equal(1, GroupSequencePolicyOptimization.SequenceRatio(Log(0.3, 0.2, 0.9), Log(0.3, 0.2, 0.9)), 6);
        }

        [Theory]
        [InlineData(GroupLossNormalization.SequenceMean, 0f)]
        [InlineData(GroupLossNormalization.SequenceMean, 0.1f)]
        [InlineData(GroupLossNormalization.TokenMean, 0.1f)]
        public void Grpo_LossGradientMatchesFiniteDifferences(GroupLossNormalization normalization, float beta)
        {
            var grpo = new GroupRelativePolicyOptimization(Unused(), NoReward,
                                                           new GroupRelativePolicyOptions { LossNormalization = normalization, KullbackLeiblerCoefficient = beta },
                                                           beta > 0 ? Unused() : null);
            List<GroupSample> samples = Samples(beta > 0);
            List<Quad[]> current = Current();

            var gradients = new Quad[3][];
            grpo.Loss(samples, current, gradients);
            AssertGradient(() => grpo.Loss(samples, current), current, gradients, normalization.ToString());

            // ratio 0.6 / 0.4 = 1.5 > 1.2 with A > 0: clipped, only the KL term is left
            double weight = normalization == GroupLossNormalization.SequenceMean ? 1 / 6.0 : 1 / 6.0;
            double kullback = beta * (1 - (0.5 / 0.6));
            Assert.Equal(weight * kullback, gradients[0][0], 5);
        }

        [Fact]
        public void Grpo_LossByHand()
        {
            var grpo = new GroupRelativePolicyOptimization(Unused(), NoReward, new GroupRelativePolicyOptions { KullbackLeiblerCoefficient = 0 });
            List<GroupSample> samples = Samples(false).Take(1).ToList();

            // tokens: ratio 1.5 clipped to 1.2, ratio 0.9; A = 1.2; mean over the two tokens
            double expected = -((1.2 * 1.2) + (0.9 * 1.2)) / 2;
            Assert.Equal(expected, grpo.Loss(samples, Current().Take(1).ToList()), 5);
        }

        [Fact]
        public void Gspo_LossGradientMatchesFiniteDifferences()
        {
            var options = new GroupSequencePolicyOptions { ClipRangeLow = 0.2f, ClipRangeHigh = 0.25f, KullbackLeiblerCoefficient = 0.05f };
            var gspo = new GroupSequencePolicyOptimization(Unused(), NoReward, options, Unused());
            List<GroupSample> samples = Samples(true);
            List<Quad[]> current = Current();

            var gradients = new Quad[3][];
            gspo.Loss(samples, current, gradients);
            AssertGradient(() => gspo.Loss(samples, current), current, gradients, "gspo");

            // sequence 0: s = sqrt(1.5 · 0.9) = 1.162 < 1.25, not clipped: -s A / (N |y|) plus the KL term
            double ratio = Math.Sqrt(1.5 * 0.9);
            Assert.Equal((-ratio * 1.2 / (3 * 2)) + (0.05 * (1 - (0.5 / 0.6)) / (3 * 2)), gradients[0][0], 5);
        }

        [Fact]
        public void Gspo_ClipsWholeSequences()
        {
            var gspo = new GroupSequencePolicyOptimization(Unused(), NoReward);
            List<GroupSample> samples = Samples(false);
            List<Quad[]> current = Current();

            var gradients = new Quad[3][];
            gspo.Loss(samples, current, gradients);

            // s of sequence 0 is 1.16 > 1 + 4e-4 with A > 0: every token of it is clipped
            Assert.All(gradients[0], x => Assert.Equal(0, x));

            // sequence 2: s = 0.65 / 0.7 < 1 - 3e-4 with A > 0: the unclipped term counts
            Assert.Equal(-(0.65 / 0.7) * 0.4 / 3, gradients[2][0], 5);
        }

        /// <summary>
        /// At π_θ = π_old nothing is clipped and both losses give the advantage-weighted policy gradient
        /// -A_i / (N |y_i|) per token: GRPO's token ratios and GSPO's sequence ratio are all 1
        /// </summary>
        [Fact]
        public void OnPolicy_GrpoAndGspoReduceToThePolicyGradient()
        {
            var grpo = new GroupRelativePolicyOptimization(Unused(), NoReward, new GroupRelativePolicyOptions { KullbackLeiblerCoefficient = 0 });
            var tokenMean = new GroupRelativePolicyOptimization(Unused(), NoReward,
                                                                new GroupRelativePolicyOptions { KullbackLeiblerCoefficient = 0, LossNormalization = GroupLossNormalization.TokenMean });
            var gspo = new GroupSequencePolicyOptimization(Unused(), NoReward);
            List<GroupSample> samples = Samples(false);
            List<Quad[]> current = samples.Select(x => (Quad[])x.OldLogProbabilities.Clone()).ToList();

            var grpoGradients = new Quad[3][];
            var tokenGradients = new Quad[3][];
            var gspoGradients = new Quad[3][];
            Quad grpoLoss = grpo.Loss(samples, current, grpoGradients);
            tokenMean.Loss(samples, current, tokenGradients);
            Quad gspoLoss = gspo.Loss(samples, current, gspoGradients);

            for (int i = 0; i < samples.Count; i++)
            {
                int length = samples[i].Completion.Length;
                for (int t = 0; t < length; t++)
                {
                    Assert.Equal(-samples[i].Advantage / (3.0 * length), grpoGradients[i][t], 6);
                    Assert.Equal(grpoGradients[i][t], gspoGradients[i][t], 6);
                    Assert.Equal(-samples[i].Advantage / 6.0, tokenGradients[i][t], 6);
                }
            }

            // both losses are -mean(A) at the old policy
            Assert.Equal(-(1.2 - 0.7 + 0.4) / 3, grpoLoss, 5);
            Assert.Equal(grpoLoss, gspoLoss, 5);
        }

        private static TransformerSettings Transformer(int seed) => new TransformerSettings
        {
            InputDimension = 6, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 16, LayersCount = 1, OutputDimension = 6, MaxSequenceLength = 8,
            UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, InitializationType = WeightInitType.Xavier, Seed = seed
        };

        private static ILanguageModel Model(int seed, float rate, OptimizerTypes optimizer = OptimizerTypes.Adam)
        {
            using (Utils.NetworkUtils.SeedRandom(seed))
            {
                TransformerSettings settings = Transformer(seed);
                settings.OptimizerType = optimizer;
                ISequenceNetwork network = NetworkFactory.BuildTransformer(settings);
                foreach (LearningRateOptimizer state in network.Optimizers) state.LearningRate = rate;
                return NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 8, ShuffleWindows = false, Seed = 1 }, new WordTokenizer(), network);
            }
        }

        [Fact]
        public void LanguageModelPolicy_LogProbabilitiesAreThoseOfTheModel()
        {
            ILanguageModel model = Model(3, 0);
            var policy = new LanguageModelPolicy(model);
            Assert.Equal(WordTokenizer.BOS, policy.BeginToken);
            Assert.Equal(WordTokenizer.EOS, policy.StopToken);

            int[] prompt = { WordTokenizer.B };
            var random = new Random(4);
            for (int n = 0; n < 5; n++)
            {
                SequenceSample sample = policy.Sample(prompt, 5, random);
                Assert.InRange(sample.Tokens.Length, 1, 5);
                Assert.True(sample.Tokens.Length == 5 || sample.Tokens[^1] == WordTokenizer.EOS);
                Assert.DoesNotContain(WordTokenizer.EOS, sample.Tokens.Take(sample.Tokens.Length - 1));

                Quad[] logProbabilities = policy.LogProbabilities(prompt, sample.Tokens);
                for (int t = 0; t < sample.Tokens.Length; t++)
                {
                    Quad[] next = model.PredictNext(prompt.Concat(sample.Tokens.Take(t)).ToArray());
                    Assert.Equal(Math.Log(next[sample.Tokens[t]]), logProbabilities[t], 4);
                    Assert.Equal(sample.LogProbabilities[t], logProbabilities[t], 4);
                }
            }

            Assert.Throws<ArgumentException>(() => policy.Sample(prompt, 8, random));
        }

        /// <summary>
        /// A network without the batch training of transformers and recurrent networks goes through targets; with plain
        /// gradient descent and one completion it takes the same step as the transformer
        /// </summary>
        [Fact]
        public void LanguageModelPolicy_TrainingRaisesTheLogProbabilityOnEveryRoute()
        {
            ILanguageModel transformer = Model(5, 0.05f, OptimizerTypes.Normal);
            ILanguageModel wrapped = Model(5, 0.05f, OptimizerTypes.Normal);
            wrapped = NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 8, ShuffleWindows = false, Seed = 1 }, new WordTokenizer(),
                                                        new PlainSequenceNetwork(wrapped.Network));
            ISequenceNetwork lstm = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
            {
                InputDimension = 6, HiddenDimension = 8, OutputDimension = 6, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Normal,
                InitializationType = WeightInitType.Xavier, Seed = 3
            });
            foreach (LearningRateOptimizer state in lstm.Optimizers) state.LearningRate = 0.1f;
            ILanguageModel recurrent = NetworkFactory.BuildLanguageModel(new LanguageModelSettings { ContextLength = 8, ShuffleWindows = false, Seed = 1 }, new WordTokenizer(), lstm);
            int[] prompt = { WordTokenizer.C };
            int[] completion = { WordTokenizer.A, WordTokenizer.D, WordTokenizer.EOS };

            foreach (ILanguageModel model in new[] { transformer, wrapped, recurrent })
            {
                var policy = new LanguageModelPolicy(model);
                double before = policy.LogProbabilities(prompt, completion).Sum(x => (double)x);
                Quad[][] trained = policy.Train(new[] { prompt }, new[] { completion }, x => x.Select(c => c.Select(_ => (Quad)(-1)).ToArray()).ToArray());
                Assert.Equal(before, trained[0].Sum(x => (double)x), 4);
                Assert.True(policy.LogProbabilities(prompt, completion).Sum(x => (double)x) > before + 0.01);
            }

            Assert.Equal(new LanguageModelPolicy(transformer).LogProbabilities(prompt, completion), new LanguageModelPolicy(wrapped).LogProbabilities(prompt, completion),
                         new ToleranceComparer(1e-4));
        }

        /// <summary>
        /// Reward: the share of "a" among the four tokens a completion may have. The untrained model says "a" about
        /// one time in six
        /// </summary>
        private static Quad ShareOfA(int[] prompt, int[] completion) => (Quad)(completion.Count(x => x == WordTokenizer.A) / 4.0);

        private static double ExpectedReward(ISequencePolicy policy, int[][] prompts)
        {
            var random = new Random(99);
            double sum = 0;
            for (int n = 0; n < 60; n++)
            {
                int[] prompt = prompts[n % prompts.Length];
                sum += ShareOfA(prompt, policy.Sample(prompt, 4, random).Tokens);
            }

            return sum / 60;
        }

        [Fact]
        public void Grpo_RaisesTheRewardOfALanguageModel()
        {
            var policy = new LanguageModelPolicy(Model(7, 0.02f));
            var reference = new LanguageModelPolicy(Model(7, 0));
            int[][] prompts = { new[] { WordTokenizer.B }, new[] { WordTokenizer.C } };
            var grpo = new GroupRelativePolicyOptimization(policy, ShareOfA,
                                                           new GroupRelativePolicyOptions { GroupSize = 8, MaxCompletionLength = 4, Iterations = 2, MinibatchSize = 8, Seed = 1 },
                                                           reference);

            double before = ExpectedReward(policy, prompts);
            GroupStepStatistics last = null;
            for (int step = 0; step < 25; step++) last = grpo.Step(prompts);
            double after = ExpectedReward(policy, prompts);

            Assert.True(before < 0.35, $"before {before}");
            Assert.True(after > before + 0.3, $"before {before}, after {after}");
            Assert.True(last.KullbackLeibler > 0);
            Assert.Equal(16, last.Completions);
        }

        [Fact]
        public void Gspo_RaisesTheRewardOfALanguageModel()
        {
            var policy = new LanguageModelPolicy(Model(7, 0.02f));
            int[][] prompts = { new[] { WordTokenizer.B }, new[] { WordTokenizer.C } };
            var gspo = new GroupSequencePolicyOptimization(policy, ShareOfA, new GroupSequencePolicyOptions { GroupSize = 8, MaxCompletionLength = 4, Seed = 1 });

            double before = ExpectedReward(policy, prompts);
            for (int step = 0; step < 25; step++) gspo.Step(prompts);
            double after = ExpectedReward(policy, prompts);

            Assert.True(after > before + 0.3, $"before {before}, after {after}");
        }

        [Fact]
        public void Grpo_TrainsAVectorSequencePolicy()
        {
            // the state is the one-hot last token (the prompt's when the completion is empty); tokens 0, 1 and 2, 2 stops
            IVectorNetwork network = Networks.Matrix(3, 6, 3, seed: 2, rate: 0.05f);
            var policy = new VectorSequencePolicy(new CategoricalPolicy(network, PolicyOutputs.Logits),
                                                  (prompt, completion) => Enumerable.Range(0, 3).Select(i => (Quad)(i == (completion.Count == 0 ? prompt[^1] : completion[^1]) ? 1 : 0)).ToArray(),
                                                  stopToken: 2);
            Quad Reward(int[] prompt, int[] completion) => (Quad)(completion.Count(x => x == 0) / 3.0);
            var grpo = new GroupRelativePolicyOptimization(policy, Reward, new GroupRelativePolicyOptions { GroupSize = 8, MaxCompletionLength = 3, KullbackLeiblerCoefficient = 0, Seed = 3 });

            double before = grpo.SampleGroups(new[] { new[] { 1 } }).Average(x => (double)x.Reward);
            for (int step = 0; step < 40; step++) grpo.Step(new[] { new[] { 1 } });
            double after = grpo.SampleGroups(new[] { new[] { 1 } }).Average(x => (double)x.Reward);

            Assert.True(after > before + 0.3, $"before {before}, after {after}");
        }

        private sealed class ToleranceComparer : IEqualityComparer<double>, IEqualityComparer<Quad>
        {
            private readonly double tolerance;

            public ToleranceComparer(double tolerance)
            {
                this.tolerance = tolerance;
            }

            public bool Equals(double x, double y) => Math.Abs(x - y) <= tolerance;

            public int GetHashCode(double obj) => 0;

            public bool Equals(Quad x, Quad y) => Math.Abs((double)x - y) <= tolerance;

            public int GetHashCode(Quad obj) => 0;
        }

        /// <summary>
        /// A sequence network that only passes on Propagate and Backpropagate, so the policy cannot use the
        /// transformer's batch training
        /// </summary>
        private sealed class PlainSequenceNetwork : ISequenceNetwork
        {
            private readonly ISequenceNetwork inner;

            public PlainSequenceNetwork(ISequenceNetwork inner)
            {
                this.inner = inner;
            }

            public Quad[][] Values => inner.Values;

            public Quad[][] Errors => inner.Errors;

            public ICollection<LearningRateOptimizer> Optimizers => inner.Optimizers;

            public int InputDimension => inner.InputDimension;

            public int OutputDimension => inner.OutputDimension;

            public int MaxSequenceLength => inner.MaxSequenceLength;

            public bool OutputApplySoftMax => inner.OutputApplySoftMax;

            public Quad[][] Propagate(Quad[][] sequence) => inner.Propagate(sequence);

            public Quad Backpropagate(Quad[][] targets) => inner.Backpropagate(targets);
        }
    }
}
