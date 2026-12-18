using System;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Reinforcement;
using Xunit;

namespace ANN.Net.Tests.Reinforcement
{
    /// <summary>
    /// DQN, actor-critic and PPO learn small tasks: a corridor, a contextual bandit and a continuous target
    /// </summary>
    public class LearningTests
    {
        private static void AssertGoesRight(IVectorNetwork network, Corridor corridor, Func<Quad[], int> greedy)
        {
            for (int cell = 0; cell < corridor.Length - 1; cell++) Assert.True(greedy(corridor.Cell(cell)) == 1, $"cell {cell}: {string.Join(", ", network.Propagate(corridor.Cell(cell)))}");
        }

        private static void RunDeepQLearning(DeepQLearning dqn, IEnvironment<int> environment, int steps, Action<Quad[], int, EnvironmentStep> store, Action train)
        {
            var schedule = new ExplorationSchedule(1, 0.05f, steps / 2);
            var random = new Random(2);
            Quad[] state = environment.Reset();
            for (int step = 0; step < steps; step++)
            {
                int action = dqn.Act(state, schedule.Epsilon(step), random);
                EnvironmentStep result = environment.Step(action);
                store(state, action, result);
                state = result.Done ? environment.Reset() : result.Observation;
                train();
            }
        }

        [Fact]
        public void Dqn_WithPrioritizedNStepReplay_SolvesACorridor()
        {
            var corridor = new Corridor(6);
            var environment = new TimeLimit<int>(corridor, 20);
            IVectorNetwork online = Networks.Matrix(6, 16, 2, seed: 3, rate: 0.01f);
            var dqn = new DeepQLearning(online, Networks.Matrix(6, 16, 2, seed: 4, rate: 0),
                                        new DeepQLearningOptions { Discount = 0.9f, DoubleQ = true, HuberDelta = 1, TargetUpdateRate = 0.05f });
            var buffer = new PrioritizedReplayBuffer<Transition>(2000, betaSteps: 1000, seed: 1);
            var nStep = new NStepTransitions(2, 0.9f);

            RunDeepQLearning(dqn, environment, 1200, (state, action, result) =>
            {
                foreach (Transition transition in nStep.Add(state, action, result.Reward, result.Observation, result.Terminated, result.Truncated)) buffer.Add(transition);
            }, () =>
            {
                if (buffer.Count >= 32) dqn.Train(buffer, 32);
            });

            AssertGoesRight(online, corridor, x => dqn.Act(x, 0, new Random(0)));
            Assert.InRange((double)online.Propagate(corridor.Cell(4))[1], 0.9, 1.1);
        }

        [Fact]
        public void Dqn_WithUniformReplayAndHardTargetUpdates_SolvesACorridor()
        {
            var corridor = new Corridor(5);
            var environment = new TimeLimit<int>(corridor, 20);
            IVectorNetwork online = Networks.Matrix(5, 16, 2, seed: 5, rate: 0.01f);
            var dqn = new DeepQLearning(online, Networks.Matrix(5, 16, 2, seed: 6, rate: 0), new DeepQLearningOptions { Discount = 0.9f, TargetUpdateInterval = 50 });
            var buffer = new ReplayBuffer<Transition>(1000, seed: 1);

            RunDeepQLearning(dqn, environment, 1000, (state, action, result) => buffer.Add(new Transition
            {
                State = state, Action = action, Reward = result.Reward, NextState = result.Terminated ? null : result.Observation
            }), () =>
            {
                if (buffer.Count >= 32) dqn.Train(buffer.Sample(32));
            });

            AssertGoesRight(online, corridor, x => dqn.Act(x, 0, new Random(0)));
            for (int cell = 0; cell < 4; cell++) Assert.InRange(online.Propagate(corridor.Cell(cell))[1] - Math.Pow(0.9, 3 - cell), -0.05, 0.05);
        }

        [Fact]
        public void A2c_LearnsTheBestActionOfEverySituation()
        {
            var bandit = new ContextualBandit(new[] { 2, 0 }, seed: 5);
            IVectorNetwork actor = Networks.Matrix(2, 8, 3, seed: 1, rate: 0.02f, softMax: true);
            IVectorNetwork critic = Networks.Matrix(2, 8, 1, seed: 2, rate: 0.02f);
            var policy = new CategoricalPolicy(actor);
            var a2c = new ActorCritic<int>(policy, critic, new ActorCriticOptions { EntropyCoefficient = 0.01f, BatchOptions = new Abstractions.Settings.BatchOptions { MaxGradientNorm = 5 } });
            var collector = new RolloutCollector<int>(bandit, policy, critic, seed: 3);

            for (int update = 0; update < 150; update++) a2c.Update(collector.Collect(16));

            Assert.True(actor.Propagate(bandit.State(0))[2] > 0.9);
            Assert.True(actor.Propagate(bandit.State(1))[0] > 0.9);
            Assert.InRange((double)critic.Propagate(bandit.State(0))[0], 0.7, 1.2);
        }

        [Fact]
        public void Ppo_LearnsTheBestActionOfEverySituation()
        {
            var bandit = new ContextualBandit(new[] { 1, 2, 0 }, seed: 7);
            IVectorNetwork actor = Networks.Matrix(3, 8, 3, seed: 1, rate: 0.01f);
            IVectorNetwork critic = Networks.Matrix(3, 8, 1, seed: 2, rate: 0.01f);
            var policy = new CategoricalPolicy(actor, PolicyOutputs.Logits);
            var ppo = new ProximalPolicyOptimization<int>(policy, critic, new ProximalPolicyOptions { MinibatchSize = 16, Seed = 1, TargetKullbackLeibler = 0.05f });
            var collector = new RolloutCollector<int>(bandit, policy, critic, seed: 3);

            PolicyUpdateStatistics statistics = null;
            for (int update = 0; update < 40; update++) statistics = ppo.Update(collector.Collect(32));

            for (int situation = 0; situation < 3; situation++) Assert.True(policy.Probabilities(actor.Propagate(bandit.State(situation)))[(situation + 1) % 3] > 0.9);
            Assert.InRange((double)statistics.ClipFraction, 0, 1);
            Assert.True(statistics.ApproximateKullbackLeibler >= 0);
            Assert.True(statistics.Minibatches >= 2);
        }

        [Fact]
        public void Ppo_LearnsACorridorWithTruncatedEpisodes()
        {
            var corridor = new Corridor(5);
            IVectorNetwork actor = Networks.Matrix(5, 8, 2, seed: 3, rate: 0.01f);
            IVectorNetwork critic = Networks.Matrix(5, 8, 1, seed: 4, rate: 0.01f);
            var policy = new CategoricalPolicy(actor, PolicyOutputs.Logits);
            var ppo = new ProximalPolicyOptimization<int>(policy, critic, new ProximalPolicyOptions { Discount = 0.95f, MinibatchSize = 32, Seed = 2 });
            var collector = new RolloutCollector<int>(new TimeLimit<int>(corridor, 12), policy, critic, seed: 5);

            for (int update = 0; update < 40; update++) ppo.Update(collector.Collect(64));

            AssertGoesRight(actor, corridor, x => policy.Greedy(x));
            Assert.All(collector.Collect(64).EpisodeReturns, x => Assert.Equal(1, x));
        }

        [Fact]
        public void Ppo_LearnsAContinuousAction()
        {
            var environment = new ContinuousTarget(seed: 1);
            IVectorNetwork actor = Networks.Matrix(1, 8, 1, seed: 5, rate: 0.01f);
            IVectorNetwork critic = Networks.Matrix(1, 8, 1, seed: 6, rate: 0.01f);
            var policy = new GaussianPolicy(actor, 0, 0.01f);
            var ppo = new ProximalPolicyOptimization<Quad[]>(policy, critic, new ProximalPolicyOptions { MinibatchSize = 32, Seed = 3 });
            var collector = new RolloutCollector<Quad[]>(environment, policy, critic, seed: 4);

            for (int update = 0; update < 50; update++) ppo.Update(collector.Collect(64));

            Assert.InRange((double)policy.Greedy(new Quad[] { 1 })[0], 0.4, 0.6);
            Assert.InRange((double)policy.Greedy(new Quad[] { -1 })[0], -0.6, -0.4);
            Assert.True(policy.DistributionParameters[0] < -0.3, $"log std {(float)policy.DistributionParameters[0]}");
        }
    }
}
