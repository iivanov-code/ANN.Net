using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.Experts
{
    /// <summary>
    /// Feed-forward sub-layer of a transformer made of experts: a linear router scores the experts for every token (see
    /// <see cref="ExpertRouting"/>), the tokens are grouped by the experts they go to, and every chosen expert runs once
    /// over its group. The token's output is the gate-weighted sum of its experts' outputs, added in expert order. The
    /// load balancing loss is computed over the tokens of the sequence. Experts that no token chose neither run nor
    /// learn for that sequence
    /// </summary>
    [Serializable]
    internal sealed class MixtureOfExpertsFeedForward : IFeedForwardNetwork
    {
        private readonly LinearProjection router;
        private readonly FeedForwardNetwork[] experts;
        private readonly long[] usage;
        private Route[] routes;
        private List<int>[] tokens;
        private Quad[][][] expertOutputs;

        public MixtureOfExpertsFeedForward(int modelDimension, int hiddenDimension, int expertsCount, int expertsPerToken, float loadBalancingWeight,
                                           ActivationTypes activationType, OptimizerTypes optimizerType, WeightInitType initializationType,
                                           ICollection<LearningRateOptimizer> optimizers)
        {
            if (expertsCount < 1) throw new ArgumentOutOfRangeException(nameof(expertsCount), "At least one expert is required");
            if (expertsPerToken < 1 || expertsPerToken > expertsCount)
                throw new ArgumentOutOfRangeException(nameof(expertsPerToken), $"Between 1 and {expertsCount} experts can process a token");
            if (!float.IsFinite(loadBalancingWeight) || loadBalancingWeight < 0)
                throw new ArgumentOutOfRangeException(nameof(loadBalancingWeight), "The weight must be finite and not negative");

            router = new LinearProjection(modelDimension, expertsCount, optimizerType, initializationType, optimizers);
            experts = Enumerable.Range(0, expertsCount)
                                .Select(_ => new FeedForwardNetwork(modelDimension, hiddenDimension, activationType, optimizerType, initializationType, optimizers))
                                .ToArray();
            ExpertsPerToken = expertsPerToken;
            LoadBalancingWeight = loadBalancingWeight;
            usage = new long[expertsCount];
        }

        private MixtureOfExpertsFeedForward(MixtureOfExpertsFeedForward master, ReplicaContext context)
        {
            router = context.Named("router", () => master.router.Replicate(context));
            experts = master.experts.Select((x, e) => context.Named("experts", () => context.Named(e.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                                                                                    () => (FeedForwardNetwork)x.Replicate(context)))).ToArray();
            ExpertsPerToken = master.ExpertsPerToken;
            LoadBalancingWeight = master.LoadBalancingWeight;
            usage = new long[experts.Length];
        }

        public IFeedForwardNetwork Replicate(ReplicaContext context) => new MixtureOfExpertsFeedForward(this, context);

        internal LinearProjection Router => router;

        internal IReadOnlyList<FeedForwardNetwork> Experts => experts;

        internal int ExpertsPerToken { get; }

        internal float LoadBalancingWeight { get; }

        /// <summary>
        /// Tokens every expert processed since the network was built
        /// </summary>
        internal IReadOnlyList<long> Usage => usage;

        internal IReadOnlyList<Route> LastRoutes => routes;

        internal Quad LastLoadBalancingLoss { get; private set; }

        public Quad[][] Propagate(Quad[][] inputs)
        {
            ArgumentNullException.ThrowIfNull(inputs);

            Quad[][] logits = router.Propagate(inputs);
            routes = logits.Select(x => ExpertRouting.Choose(x, ExpertsPerToken)).ToArray();

            tokens = new List<int>[experts.Length];
            for (int t = 0; t < routes.Length; t++)
            {
                foreach (int e in routes[t].Experts) (tokens[e] ??= new List<int>()).Add(t);
            }

            int d = inputs.Length == 0 ? 0 : inputs[0].Length;
            Quad[][] outputs = TransformerUtils.CreateSequence(inputs.Length, d);
            expertOutputs = new Quad[experts.Length][][];
            for (int e = 0; e < experts.Length; e++)
            {
                if (tokens[e] == null) continue;

                usage[e] += tokens[e].Count;
                expertOutputs[e] = experts[e].Propagate(tokens[e].Select(t => inputs[t]).ToArray());
                for (int n = 0; n < tokens[e].Count; n++)
                {
                    int t = tokens[e][n];
                    Quad gate = GateOf(routes[t], e);
                    for (int i = 0; i < d; i++) outputs[t][i] += gate * expertOutputs[e][n][i];
                }
            }

            return outputs;
        }

        public Quad[][] Backpropagate(Quad[][] outputGradients)
        {
            ArgumentNullException.ThrowIfNull(outputGradients);
            if (routes == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (outputGradients.Length != routes.Length)
                throw new ArgumentException("Gradient sequence length differs from the propagated sequence length", nameof(outputGradients));

            int d = outputGradients.Length == 0 ? 0 : outputGradients[0].Length;
            Quad[][] inputGradients = TransformerUtils.CreateSequence(routes.Length, d);
            double[][] gateGradients = routes.Select(x => new double[x.Experts.Length]).ToArray();

            for (int e = 0; e < experts.Length; e++)
            {
                if (tokens[e] == null) continue;

                // every token of the group sends the expert its output gradient times its gate
                var scaled = new Quad[tokens[e].Count][];
                for (int n = 0; n < scaled.Length; n++)
                {
                    int t = tokens[e][n];
                    int slot = Array.IndexOf(routes[t].Experts, e);
                    Quad gate = routes[t].Gates[slot];
                    scaled[n] = new Quad[d];
                    double dot = 0;
                    for (int i = 0; i < d; i++)
                    {
                        dot += (double)outputGradients[t][i] * expertOutputs[e][n][i];
                        scaled[n][i] = outputGradients[t][i] * gate;
                    }

                    gateGradients[t][slot] = dot;
                }

                Quad[][] expertInputGradients = experts[e].Backpropagate(scaled);
                for (int n = 0; n < scaled.Length; n++)
                {
                    Quad[] target = inputGradients[tokens[e][n]];
                    for (int i = 0; i < d; i++) target[i] += expertInputGradients[n][i];
                }
            }

            Quad[][] logitGradients = TransformerUtils.CreateSequence(routes.Length, experts.Length);
            for (int t = 0; t < routes.Length; t++) ExpertRouting.AddGateGradients(routes[t], gateGradients[t], logitGradients[t]);
            LastLoadBalancingLoss = (Quad)ExpertRouting.AddBalancingGradients(routes, experts.Length, LoadBalancingWeight, logitGradients);

            Quad[][] routerGradients = router.Backpropagate(logitGradients);
            for (int t = 0; t < routes.Length; t++)
            {
                for (int i = 0; i < d; i++) inputGradients[t][i] += routerGradients[t][i];
            }

            return inputGradients;
        }

        private static Quad GateOf(Route route, int expert) => route.Gates[Array.IndexOf(route.Experts, expert)];
    }
}
