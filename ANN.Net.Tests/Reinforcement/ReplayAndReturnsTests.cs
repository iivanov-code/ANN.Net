using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.LossFunctions;
using ANN.Net.Reinforcement;
using Xunit;

namespace ANN.Net.Tests.Reinforcement
{
    /// <summary>
    /// Replay buffers, sum trees, n-step transitions, discounted returns and generalized advantages, checked against
    /// values worked out by hand
    /// </summary>
    public class ReplayAndReturnsTests
    {
        private static Quad[] V(params double[] values) => values.Select(x => (Quad)x).ToArray();

        private static void Equal(double[] expected, IReadOnlyList<Quad> actual, int precision = 5)
        {
            Assert.Equal(expected.Length, actual.Count);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], precision);
        }

        [Fact]
        public void ReplayBuffer_WrapsAroundAndKeepsTheNewestItems()
        {
            var buffer = new ReplayBuffer<int>(3, seed: 1);

            int[] positions = Enumerable.Range(0, 5).Select(buffer.Add).ToArray();

            Assert.Equal(new[] { 0, 1, 2, 0, 1 }, positions);
            Assert.Equal(3, buffer.Count);
            Assert.Equal(new[] { 3, 4, 2 }, Enumerable.Range(0, 3).Select(i => buffer[i]).ToArray());
            Assert.All(buffer.Sample(50), x => Assert.InRange(x, 2, 4));
        }

        [Fact]
        public void ReplayBuffer_SamplesTheSameWithTheSameSeed()
        {
            var first = new ReplayBuffer<int>(10, seed: 7);
            var second = new ReplayBuffer<int>(10, seed: 7);
            first.AddRange(Enumerable.Range(0, 10));
            second.AddRange(Enumerable.Range(0, 10));

            Assert.Equal(first.Sample(20), second.Sample(20));
            Assert.Throws<InvalidOperationException>(() => new ReplayBuffer<int>(2).Sample(1));
        }

        [Fact]
        public void SumTree_KeepsPrefixSumsAndFindsTheItemOfASum()
        {
            var tree = new SumTree(5);
            double[] priorities = { 1, 2, 3, 4, 0.5 };
            for (int i = 0; i < priorities.Length; i++) tree.Update(i, priorities[i]);

            Assert.Equal(10.5, tree.Total, 10);
            Assert.Equal(new double[] { 0, 1, 3, 6, 10, 10.5 }, Enumerable.Range(0, 6).Select(tree.Prefix).ToArray());
            Assert.Equal(new[] { 0, 0, 1, 1, 2, 2, 3, 4, 4 }, new[] { 0, 0.99, 1, 2.99, 3, 5.99, 6, 10.2, 100 }.Select(tree.Find).ToArray());

            tree.Update(1, 0);
            Assert.Equal(8.5, tree.Total, 10);
            Assert.Equal(2, tree.Find(1.5));
            Assert.Equal(0, tree.Find(0.5));
        }

        [Fact]
        public void PrioritizedReplay_DrawsInProportionToThePriorities()
        {
            var buffer = new PrioritizedReplayBuffer<int>(4, alpha: 1, seed: 3);
            for (int i = 0; i < 4; i++) buffer.Add(i);
            buffer.UpdatePriorities(new[] { 0, 1, 2, 3 }, V(1, 2, 3, 4));

            var counts = new int[4];
            for (int b = 0; b < 1000; b++)
            {
                foreach (int item in buffer.Sample(10).Items) counts[item]++;
            }

            for (int i = 0; i < 4; i++) Assert.Equal((i + 1) / 10.0, counts[i] / 10000.0, 2);
            Assert.Equal(0.3, buffer.Probability(2), 5);
        }

        [Fact]
        public void PrioritizedReplay_AlphaFlattensThePriorities()
        {
            var buffer = new PrioritizedReplayBuffer<int>(2, alpha: 0.5f, seed: 1);
            buffer.Add(0);
            buffer.Add(1);
            buffer.UpdatePriorities(new[] { 0, 1 }, V(1, -4));

            // p^α = 1 and 2 (the sign of the error does not matter)
            Assert.Equal(1 / 3.0, buffer.Probability(0), 5);
            Assert.Equal(2 / 3.0, buffer.Probability(1), 5);
        }

        [Fact]
        public void PrioritizedReplay_WeightsCorrectTheBiasAndBetaGrowsToOne()
        {
            var buffer = new PrioritizedReplayBuffer<int>(2, alpha: 1, beta: 0.5f, betaSteps: 0, seed: 1);
            buffer.Add(0);
            buffer.Add(1);
            buffer.UpdatePriorities(new[] { 0, 1 }, V(1, 3));

            // P = 1/4 and 3/4; four strata of width 1 of the total 4: the first gives item 0, the others item 1.
            // w = (N P)^-β = (1/2)^-0.5 and (3/2)^-0.5, divided by the larger
            PrioritizedBatch<int> batch = buffer.Sample(4);
            Assert.Equal(new[] { 0, 1, 1, 1 }, batch.Indices);
            Assert.Equal(1, batch.Weights[0], 5);
            Assert.Equal(Math.Sqrt(1 / 3.0), batch.Weights[1], 5);

            var annealed = new PrioritizedReplayBuffer<int>(2, beta: 0.4f, betaSteps: 10, seed: 1);
            annealed.Add(0);
            Assert.Equal(0.4, annealed.Beta, 6);
            for (int i = 0; i < 5; i++) annealed.Sample(1);
            Assert.Equal(0.7, annealed.Beta, 6);
            for (int i = 0; i < 10; i++) annealed.Sample(1);
            Assert.Equal(1, annealed.Beta, 6);
        }

        [Fact]
        public void PrioritizedReplay_NewItemsGetTheLargestPriority()
        {
            var buffer = new PrioritizedReplayBuffer<int>(3, alpha: 1, seed: 1);
            buffer.Add(0);
            buffer.UpdatePriorities(new[] { 0 }, V(5));
            buffer.Add(1);

            Assert.Equal(0.5, buffer.Probability(1), 4);
        }

        [Fact]
        public void NStepTransitions_SumDiscountedRewardsAndFlushAtTheEnd()
        {
            Quad[][] s = Enumerable.Range(0, 5).Select(i => V(i)).ToArray();
            var builder = new NStepTransitions(3, 0.5f);

            Assert.Empty(builder.Add(s[0], 0, 1, s[1], false));
            Assert.Empty(builder.Add(s[1], 1, 2, s[2], false));
            Transition first = Assert.Single(builder.Add(s[2], 0, 3, s[3], false));
            Assert.Equal(1 + (0.5 * 2) + (0.25 * 3), first.Reward, 6);
            Assert.Same(s[3], first.NextState);
            Assert.Equal(3, first.Steps);

            IReadOnlyList<Transition> rest = builder.Add(s[3], 1, 4, s[4], true);
            Assert.Equal(3, rest.Count);
            Equal(new[] { 2 + 1.5 + 1, 3 + 2.0, 4 }, rest.Select(x => x.Reward).ToList());
            Assert.Equal(new[] { 3, 2, 1 }, rest.Select(x => x.Steps));
            Assert.Equal(new Quad[][] { s[1], s[2], s[3] }, rest.Select(x => x.State));
            Assert.All(rest, x => Assert.Null(x.NextState));

            // a truncated episode bootstraps from its last observation
            builder.Add(s[0], 0, 1, s[1], false);
            IReadOnlyList<Transition> flushed = builder.Add(s[1], 0, 1, s[2], false, truncated: true);
            Assert.Equal(2, flushed.Count);
            Assert.All(flushed, x => Assert.Same(s[2], x.NextState));
            Assert.Equal(new[] { 2, 1 }, flushed.Select(x => x.Steps));
            Assert.Equal(1.5, flushed[0].Reward, 6);
        }

        [Fact]
        public void QValueTargets_DiscountNStepTransitionsByGammaToTheN()
        {
            IVectorNetwork network = Networks.Matrix(2, 4, 2, seed: 1, rate: 0);
            Quad[] next = V(0.5, -1);
            double best = network.Propagate(next).Max();
            var transitions = new[]
            {
                new Transition { State = V(1, 0), Action = 0, Reward = 2, NextState = next, Steps = 3 },
                new Transition { State = V(1, 0), Action = 0, Reward = 2, NextState = next }
            };

            Quad[] targets = new QValueLoss(0.5f).Targets(network, transitions);

            Assert.Equal(2 + (0.125 * best), targets[0], 5);
            Assert.Equal(2 + (0.5 * best), targets[1], 5);
            Equal(new[] { 2 + (0.125 * best), 2 + (0.5 * best) }, new DeepQLearning(network, options: new DeepQLearningOptions { Discount = 0.5f }).Targets(transitions));
        }

        [Fact]
        public void DiscountedReturns_StopAtTerminationAndBootstrapOnTruncation()
        {
            Quad[] rewards = V(1, 2, 3, 4);
            Quad[] bootstrap = V(10, 20, 30, 40);

            // the episode terminates after step 2; the sequence ends after step 3 without an end, so it bootstraps
            Equal(new[] { 2.75, 3.5, 3, 4 + (0.5 * 40) }, Returns.Discounted(rewards, new[] { false, false, true, false }, new bool[4], bootstrap, 0.5f));

            // truncated after step 1: 2 + γ V(s_2); terminated at the end
            bool[] terminated = { false, false, false, true };
            bool[] truncated = { false, true, false, false };
            Equal(new[] { 1 + (0.5 * 12), 12, 5, 4 }, Returns.Discounted(rewards, terminated, truncated, bootstrap, 0.5f));
            Equal(new[] { 2.0, 2, 5, 4 }, Returns.Discounted(rewards, terminated, truncated, null, 0.5f));
        }

        [Fact]
        public void GeneralizedAdvantages_ByHand()
        {
            Quad[] rewards = V(1, 0, 2);
            Quad[] values = V(0.5, 1, 1.5);
            Quad[] nextValues = V(1, 4, 3);
            bool[] truncated = { false, true, false };

            // δ = 1 + 0.9 - 0.5, 0 + 0.9 · 4 - 1 (truncated: bootstraps, cuts the chain), 2 + 0.9 · 3 - 1.5 (end)
            AdvantageEstimate estimate = Returns.GeneralizedAdvantages(rewards, values, nextValues, new bool[3], truncated, 0.9f, 0.8f);
            Equal(new[] { 1.4 + (0.72 * 2.6), 2.6, 3.2 }, estimate.Advantages);
            Equal(new[] { 1.4 + (0.72 * 2.6) + 0.5, 3.6, 4.7 }, estimate.Returns);

            // terminated at the end: nothing after it
            AdvantageEstimate terminated = Returns.GeneralizedAdvantages(rewards, values, nextValues, new[] { false, false, true }, truncated, 0.9f, 0.8f);
            Assert.Equal(0.5, terminated.Advantages[2], 5);

            // λ = 0 is the TD error, λ = 1 the discounted return minus the value
            Equal(new[] { 1.4, 2.6, 3.2 }, Returns.GeneralizedAdvantages(rewards, values, nextValues, new bool[3], new bool[3], 0.9f, 0).Advantages);
            Quad[] monteCarlo = Returns.Discounted(rewards, new bool[3], truncated, nextValues, 0.9f);
            Equal(monteCarlo.Select((g, i) => (double)g - values[i]).ToArray(),
                  Returns.GeneralizedAdvantages(rewards, values, nextValues, new bool[3], truncated, 0.9f, 1).Advantages);
        }

        [Fact]
        public void Rollout_RecordsEpisodesAndTruncatesWithATimeLimit()
        {
            var corridor = new Corridor(3);
            var environment = new TimeLimit<int>(corridor, 3);
            IVectorNetwork network = Networks.Matrix(3, 4, 2, seed: 3, rate: 0, softMax: true);
            var collector = new RolloutCollector<int>(environment, new CategoricalPolicy(network), seed: 1);

            Rollout<int> rollout = collector.Collect(40);

            Assert.Equal(40, rollout.Steps.Count);
            Assert.Equal(collector.Episodes, rollout.EpisodeReturns.Count);
            for (int t = 0; t < rollout.Steps.Count; t++)
            {
                RolloutStep<int> step = rollout.Steps[t];
                Assert.False(step.Terminated && step.Truncated);
                Assert.Equal(step.Terminated, step.Reward == 1);
                if (t > 0 && (rollout.Steps[t - 1].Terminated || rollout.Steps[t - 1].Truncated)) Assert.Equal(corridor.Cell(0), step.State);
                Assert.Equal(new CategoricalPolicy(network).LogProbability(network.Propagate(step.State), step.Action), step.LogProbability, 5);
            }

            Assert.Contains(rollout.Steps, x => x.Truncated);
            Assert.Contains(rollout.Steps, x => x.Terminated);
        }

        [Fact]
        public void NetworkParameters_CopyAndBlendTargetNetworks()
        {
            IVectorNetwork source = Networks.Matrix(3, 4, 2, seed: 1, rate: 0);
            IVectorNetwork target = Networks.Matrix(3, 4, 2, seed: 2, rate: 0);
            Quad[] before = NetworkParameters.Get(target);
            Quad[] values = NetworkParameters.Get(source);
            Assert.Equal(source.ParameterCount, values.Length);

            NetworkParameters.Blend(source, target, 0.25f);
            Quad[] blended = NetworkParameters.Get(target);
            for (int i = 0; i < values.Length; i++) Assert.Equal((0.25 * values[i]) + (0.75 * before[i]), blended[i], 5);

            NetworkParameters.Copy(source, target);
            Quad[] input = V(0.3, -0.2, 0.9);
            Assert.Equal(source.Propagate(input), target.Propagate(input));
            Assert.Throws<ArgumentException>(() => NetworkParameters.Copy(source, Networks.Matrix(3, 5, 2, seed: 1, rate: 0)));

            ISequenceNetwork first = NetworkFactory.BuildTransformer(new Abstractions.Settings.TransformerSettings
            {
                InputDimension = 3, ModelDimension = 4, HeadsCount = 2, FeedForwardDimension = 8, LayersCount = 1, OutputDimension = 2, MaxSequenceLength = 4, Seed = 1
            });
            ISequenceNetwork second = NetworkFactory.BuildTransformer(new Abstractions.Settings.TransformerSettings
            {
                InputDimension = 3, ModelDimension = 4, HeadsCount = 2, FeedForwardDimension = 8, LayersCount = 1, OutputDimension = 2, MaxSequenceLength = 4, Seed = 2
            });
            NetworkParameters.Copy(first, second);
            Assert.Equal(NetworkParameters.Get(first), NetworkParameters.Get(second));
            Assert.Equal(first.Propagate(new[] { input })[0], second.Propagate(new[] { input })[0]);
        }

        [Fact]
        public void ExplorationSchedule_DecaysLinearlyOrExponentially()
        {
            var linear = new ExplorationSchedule(1, 0.1f, 10);
            Assert.Equal(1, linear.Epsilon(0), 6);
            Assert.Equal(0.55, linear.Epsilon(5), 6);
            Assert.Equal(0.1, linear.Epsilon(10), 6);
            Assert.Equal(0.1, linear.Epsilon(100), 6);

            var exponential = new ExplorationSchedule(1, 0.1f, 0.5, DecayType.Exponential);
            Assert.Equal(0.1 + (0.9 * 0.125), exponential.Epsilon(3), 6);

            var random = new Random(1);
            Assert.Equal(2, ExplorationSchedule.EpsilonGreedy(V(0, 1, 3, 2), 0, random));
            int[] counts = new int[4];
            for (int i = 0; i < 4000; i++) counts[ExplorationSchedule.EpsilonGreedy(V(0, 1, 3, 2), 1, random)]++;
            Assert.All(counts, x => Assert.InRange(x, 850, 1150));
        }
    }
}
