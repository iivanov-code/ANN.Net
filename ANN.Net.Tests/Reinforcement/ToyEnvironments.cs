using System;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Reinforcement;

namespace ANN.Net.Tests.Reinforcement
{
    /// <summary>
    /// A corridor of cells, observed one-hot: action 1 moves right, action 0 left (staying put in cell 0). Reaching the
    /// last cell gives reward 1 and terminates the episode; every other step gives <see cref="StepReward"/>
    /// </summary>
    internal sealed class Corridor : IEnvironment<int>
    {
        private int cell;

        public Corridor(int length, float stepReward = 0)
        {
            Length = length;
            StepReward = stepReward;
        }

        public int Length { get; }

        public float StepReward { get; }

        public Quad[] Cell(int index) => Enumerable.Range(0, Length).Select(i => (Quad)(i == index ? 1 : 0)).ToArray();

        public Quad[] Reset()
        {
            cell = 0;
            return Cell(cell);
        }

        public EnvironmentStep Step(int action)
        {
            cell = action == 1 ? cell + 1 : Math.Max(0, cell - 1);
            bool goal = cell == Length - 1;
            return new EnvironmentStep(Cell(cell), goal ? 1 : StepReward, goal);
        }
    }

    /// <summary>
    /// One-step episodes: a situation of <see cref="Situations"/>, observed one-hot and drawn from seeded random numbers,
    /// in which only one of the actions pays 1
    /// </summary>
    internal sealed class ContextualBandit : IEnvironment<int>
    {
        private readonly Random random;
        private readonly int[] best;
        private int situation;

        public ContextualBandit(int[] best, int seed)
        {
            this.best = best;
            random = new Random(seed);
        }

        public int Situations => best.Length;

        public Quad[] State(int index) => Enumerable.Range(0, best.Length).Select(i => (Quad)(i == index ? 1 : 0)).ToArray();

        public Quad[] Reset()
        {
            situation = random.Next(best.Length);
            return State(situation);
        }

        public EnvironmentStep Step(int action) => new EnvironmentStep(State(situation), action == best[situation] ? 1 : 0, true);
    }

    /// <summary>
    /// One-step episodes with a continuous action: the state is x = ±1 and the reward -(a - x / 2)², best at a = x / 2
    /// </summary>
    internal sealed class ContinuousTarget : IEnvironment<Quad[]>
    {
        private readonly Random random;
        private double x;

        public ContinuousTarget(int seed)
        {
            random = new Random(seed);
        }

        public Quad[] Reset()
        {
            x = random.Next(2) == 0 ? -1 : 1;
            return new[] { (Quad)x };
        }

        public EnvironmentStep Step(Quad[] action)
        {
            double error = action[0] - (x / 2);
            return new EnvironmentStep(new[] { (Quad)x }, (Quad)(-error * error), true);
        }
    }

    internal static class Networks
    {
        public static IMatrixNetwork Matrix(ushort inputs, ushort hidden, ushort outputs, int seed, float rate, bool softMax = false,
                                            OptimizerTypes optimizer = OptimizerTypes.Adam, ActivationTypes outputActivation = ActivationTypes.Identity)
        {
            using (Utils.NetworkUtils.SeedRandom(seed))
            {
                IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(new NetworkSettings
                {
                    Seed = seed, LossType = LossFunctionTypes.Squared, OutputApplySoftMax = softMax, SoftMaxType = SoftMaxType.Exponential,
                    InputSettings = new InputLayerSettings { NeuronsCount = inputs, ActivationType = ActivationTypes.Identity, HasBiasNeuron = true },
                    OutputSettings = new OutputLayerSettings { NeuronsCount = outputs, ActivationType = outputActivation, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier }
                }, new RecurrentLayerSettings
                {
                    NeuronsCount = hidden, LayersCount = 1, ActivationType = ActivationTypes.HyperbolicTangens, PrevLayerConnectionType = LayerConnectionType.FullyConnected,
                    HasBiasNeuron = true, OptimizerType = optimizer, InitializationType = WeightInitType.Xavier
                });
                foreach (LearningRateOptimizer optimizerState in network.Optimizers) optimizerState.LearningRate = rate;
                return network;
            }
        }
    }
}
