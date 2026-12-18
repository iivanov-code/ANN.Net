using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Utils;

namespace ANN.Net.Experts
{
    /// <summary>
    /// Mixture of vector networks with top-k routing (see <see cref="ExpertRouting"/>). Backpropagation sends every
    /// chosen expert the output gradient times its gate, the gate the gradient of its logits through the routing and
    /// the load balancing loss, and returns the sum of their input gradients
    /// </summary>
    internal sealed class MixtureOfExpertsNetwork : ANNetwork, IMixtureOfExpertsNetwork
    {
        /// <summary>
        /// Weight of the newest input in the running shares of the experts, about the last 100 inputs
        /// </summary>
        internal const double ShareRate = 0.01;

        private readonly IVectorNetwork gate;
        private readonly IVectorNetwork[] experts;
        private readonly ILossFunction lossFunction;
        private readonly List<LearningRateOptimizer> optimizers;
        private readonly double[] runningShares;
        private readonly long[] usage;
        private float loadBalancingWeight;
        private Route route;
        private Quad[][] expertOutputs;

        private MixtureOfExpertsNetwork(IVectorNetwork gate, IVectorNetwork[] experts, int expertsPerInput, float loadBalancingWeight,
                                        LossFunctionTypes lossType, LossOptions lossOptions)
        {
            this.gate = gate;
            this.experts = experts;
            ExpertsPerInput = expertsPerInput;
            LoadBalancingWeight = loadBalancingWeight;
            LossType = lossType;
            LossOptions = lossOptions;
            lossFunction = NetworkUtils.GetLossFunction(lossType, lossOptions);
            optimizers = gate.Optimizers.Concat(experts.SelectMany(x => x.Optimizers)).ToList();
            runningShares = Enumerable.Repeat(1.0 / experts.Length, experts.Length).ToArray();
            usage = new long[experts.Length];
            Errors = new Quad[OutputSize];
        }

        public static MixtureOfExpertsNetwork Build(MixtureOfExpertsSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.Gate == null) throw new ArgumentException("A gate network is required", nameof(settings));
            if (settings.Experts == null || settings.Experts.Count == 0) throw new ArgumentException("At least one expert is required", nameof(settings));
            if (settings.Experts.Any(x => x == null)) throw new ArgumentException("Experts must not contain null", nameof(settings));

            var networks = new HashSet<IVectorNetwork>(ReferenceEqualityComparer.Instance) { settings.Gate };
            foreach (IVectorNetwork expert in settings.Experts)
            {
                if (!networks.Add(expert)) throw new ArgumentException("Every expert must be its own network, separate from the gate", nameof(settings));
            }

            IVectorNetwork first = settings.Experts[0];
            if (settings.Experts.Any(x => x.InputSize != first.InputSize || x.OutputSize != first.OutputSize))
                throw new ArgumentException("All experts need the same input and output sizes", nameof(settings));
            if (settings.Gate.InputSize != first.InputSize)
                throw new ArgumentException($"The gate takes {settings.Gate.InputSize} values but the experts take {first.InputSize}", nameof(settings));
            if (settings.Gate.OutputSize != settings.Experts.Count)
                throw new ArgumentException($"The gate gives {settings.Gate.OutputSize} scores for {settings.Experts.Count} experts", nameof(settings));
            if (settings.ExpertsPerInput < 1 || settings.ExpertsPerInput > settings.Experts.Count)
                throw new ArgumentException($"Between 1 and {settings.Experts.Count} experts can run per input", nameof(settings));

            return new MixtureOfExpertsNetwork(settings.Gate, settings.Experts.ToArray(), settings.ExpertsPerInput, settings.LoadBalancingWeight,
                                               settings.LossType, settings.LossOptions);
        }

        /// <summary>
        /// A network rebuilt from a file, with the running shares it was saved with
        /// </summary>
        internal static MixtureOfExpertsNetwork Restore(MixtureOfExpertsSettings settings, IReadOnlyList<double> runningShares)
        {
            MixtureOfExpertsNetwork network = Build(settings);
            if (runningShares != null)
            {
                if (runningShares.Count != network.experts.Length) throw new ArgumentException("One running share is needed per expert", nameof(runningShares));
                for (int i = 0; i < runningShares.Count; i++) network.runningShares[i] = runningShares[i];
            }

            return network;
        }

        internal LossFunctionTypes LossType { get; }

        internal LossOptions LossOptions { get; }

        internal IReadOnlyList<double> RunningShares => runningShares;

        public IVectorNetwork Gate => gate;

        public IReadOnlyList<IVectorNetwork> Experts => experts;

        public int ExpertsPerInput { get; }

        public float LoadBalancingWeight
        {
            get => loadBalancingWeight;
            set
            {
                if (!float.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(nameof(value), "The weight must be finite and not negative");
                loadBalancingWeight = value;
            }
        }

        public IReadOnlyList<int> LastExperts => route?.Experts ?? Array.Empty<int>();

        public IReadOnlyList<Quad> LastGates => route?.Gates ?? Array.Empty<Quad>();

        public Quad LastLoadBalancingLoss { get; private set; }

        public IReadOnlyList<long> ExpertUsage => usage;

        public void ResetUsage() => Array.Clear(usage);

        public int InputSize => experts[0].InputSize;

        public int OutputSize => experts[0].OutputSize;

        public long ParameterCount => gate.ParameterCount + experts.Sum(x => x.ParameterCount);

        /// <summary>
        /// The tensors of the gate and the experts that can be frozen, named "gate..." and "experts.i..."
        /// </summary>
        public IReadOnlyList<INetworkTensor> Tensors =>
            FineTuning.NetworkTensor.Prefixed("gate", gate)
                      .Concat(experts.SelectMany((x, i) => FineTuning.NetworkTensor.Prefixed("experts." + i.ToString(System.Globalization.CultureInfo.InvariantCulture), x)))
                      .ToList();

        public ICollection<LearningRateOptimizer> Optimizers => optimizers;

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors { get; }

        public Quad[] InputGradients { get; private set; } = Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        public Quad[] Propagate(params Quad[] values)
        {
            GradientUtils.CheckLength(values, InputSize, nameof(values));

            Quad[] logits = (Quad[])gate.Propagate(values).Clone();
            route = ExpertRouting.Choose(logits, ExpertsPerInput);

            var output = new Quad[OutputSize];
            expertOutputs = new Quad[route.Experts.Length][];
            for (int n = 0; n < route.Experts.Length; n++)
            {
                int expert = route.Experts[n];
                usage[expert]++;
                expertOutputs[n] = (Quad[])experts[expert].Propagate(values).Clone();
                for (int i = 0; i < output.Length; i++) output[i] += route.Gates[n] * expertOutputs[n][i];
            }

            Values = output;
            return (Quad[])output.Clone();
        }

        public Quad Backpropagate(params Quad[] targets)
        {
            GradientUtils.CheckLength(targets, OutputSize, nameof(targets));
            if (route == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            var results = new List<ErrorResult>(OutputSize);
            for (int i = 0; i < OutputSize; i++) results.Add(new ErrorResult { Target = targets[i], Predicted = Values[i] });

            BackpropagateGradient(lossFunction.CalculateGradient(results));
            return lossFunction.CalculateLoss(results);
        }

        public Quad Loss(params Quad[] targets)
        {
            GradientUtils.CheckLength(targets, OutputSize, nameof(targets));
            if (route == null) throw new InvalidOperationException("Propagate must be called first");

            var results = new List<ErrorResult>(OutputSize);
            for (int i = 0; i < OutputSize; i++) results.Add(new ErrorResult { Target = targets[i], Predicted = Values[i] });
            return lossFunction.CalculateLoss(results);
        }

        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputSize, nameof(outputGradients));
            if (route == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            outputGradients.CopyTo(Errors, 0);
            var inputGradients = new Quad[InputSize];
            var gateGradients = new double[route.Experts.Length];

            for (int n = 0; n < route.Experts.Length; n++)
            {
                // ∂L/∂gate = ⟨∂L/∂y, expert output⟩; the expert learns from the output gradient times its gate
                double dot = 0;
                var scaled = new Quad[OutputSize];
                for (int i = 0; i < OutputSize; i++)
                {
                    dot += (double)outputGradients[i] * expertOutputs[n][i];
                    scaled[i] = outputGradients[i] * route.Gates[n];
                }

                gateGradients[n] = dot;
                Add(inputGradients, experts[route.Experts[n]].BackpropagateGradient(scaled));
            }

            var logitGradients = new Quad[experts.Length];
            ExpertRouting.AddGateGradients(route, gateGradients, logitGradients);
            AddBalancing(logitGradients);

            Add(inputGradients, gate.BackpropagateGradient(logitGradients));
            InputGradients = inputGradients;
            return (Quad[])inputGradients.Clone();
        }

        /// <summary>
        /// α E Σ fᵢ pᵢ with the running shares f, which then take in the experts of this input
        /// </summary>
        private void AddBalancing(Quad[] logitGradients)
        {
            Quad[] p = route.Probabilities;
            double expected = 0;
            for (int i = 0; i < experts.Length; i++) expected += runningShares[i] * (double)p[i];

            double scale = (double)loadBalancingWeight * experts.Length;
            LastLoadBalancingLoss = (Quad)(scale * expected);
            if (loadBalancingWeight > 0)
            {
                for (int j = 0; j < experts.Length; j++) logitGradients[j] += (Quad)(scale * (double)p[j] * (runningShares[j] - expected));
            }

            for (int i = 0; i < experts.Length; i++) runningShares[i] *= 1 - ShareRate;
            foreach (int i in route.Experts) runningShares[i] += ShareRate / route.Experts.Length;
        }

        private static void Add(Quad[] target, Quad[] values)
        {
            for (int i = 0; i < target.Length; i++) target[i] += values[i];
        }
    }
}
