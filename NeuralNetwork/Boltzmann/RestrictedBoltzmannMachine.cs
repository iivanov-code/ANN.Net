using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Boltzmann
{
    /// <summary>
    /// Restricted Boltzmann machine with binary hidden units and binary or Gaussian (variance 1) visible units. The weights
    /// are kept visible by visible, W[i · H + j], so the up pass adds weight rows and the down pass takes dot products.
    /// Contrastive divergence follows Hinton's practical guide: the negative phase of CD-k uses visible probabilities
    /// (means) and sampled hidden states, the statistics use hidden probabilities; persistent chains sample both layers
    /// </summary>
    internal sealed class RestrictedBoltzmannMachine : ANNetwork, IRestrictedBoltzmannMachine
    {
        private readonly Quad[] weights;
        private readonly Quad[] visibleBias;
        private readonly Quad[] hiddenBias;
        private readonly ArrayOptimizer weightOptimizer, visibleOptimizer, hiddenOptimizer;
        private readonly List<LearningRateOptimizer> optimizers = new List<LearningRateOptimizer>();
        private readonly ILossFunction lossFunction;
        private readonly Random random;
        private Quad[][] chains;
        private Quad[] lastVisible;

        private RestrictedBoltzmannMachine(RestrictedBoltzmannMachineSettings settings)
        {
            VisibleCount = settings.VisibleCount;
            HiddenCount = settings.HiddenCount;
            VisibleType = settings.VisibleType;
            GibbsSteps = settings.GibbsSteps;
            PersistentChains = settings.PersistentChains;
            LossType = settings.LossType;
            LossOptions = settings.LossOptions;
            lossFunction = NetworkUtils.GetLossFunction(settings.LossType, settings.LossOptions);
            random = settings.Seed.HasValue ? new Random(settings.Seed.Value) : new Random(NetworkUtils.Rand.Next());

            weights = new Quad[VisibleCount * HiddenCount];
            for (int i = 0; i < weights.Length; i++) weights[i] = (Quad)(settings.InitialWeightScale * Normal());
            visibleBias = new Quad[VisibleCount];
            hiddenBias = new Quad[HiddenCount];
            weightOptimizer = ArrayOptimizer.Create(settings.OptimizerType, weights.Length, optimizers);
            visibleOptimizer = ArrayOptimizer.Create(settings.OptimizerType, VisibleCount, optimizers);
            hiddenOptimizer = ArrayOptimizer.Create(settings.OptimizerType, HiddenCount, optimizers);
            Errors = new Quad[HiddenCount];
        }

        public static RestrictedBoltzmannMachine Build(RestrictedBoltzmannMachineSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.VisibleCount < 1 || settings.HiddenCount < 1) throw new ArgumentException("At least one visible and one hidden unit are required", nameof(settings));
            if (!Enum.IsDefined(settings.VisibleType)) throw new ArgumentException($"Unknown visible unit type {settings.VisibleType}", nameof(settings));
            if (settings.GibbsSteps < 1) throw new ArgumentException("At least one Gibbs step is required", nameof(settings));
            if (settings.PersistentChains < 0) throw new ArgumentException("The number of persistent chains must not be negative", nameof(settings));
            if (!float.IsFinite(settings.InitialWeightScale) || settings.InitialWeightScale < 0)
                throw new ArgumentException("The starting weight scale must be finite and not negative", nameof(settings));

            return new RestrictedBoltzmannMachine(settings);
        }

        internal Quad[] Weights => weights;

        internal Quad[] VisibleBias => visibleBias;

        internal Quad[] HiddenBias => hiddenBias;

        internal int GibbsSteps { get; }

        internal int PersistentChains { get; }

        internal LossFunctionTypes LossType { get; }

        internal LossOptions LossOptions { get; }

        internal OptimizerTypes OptimizerType => weightOptimizer.Type;

        public int VisibleCount { get; }

        public int HiddenCount { get; }

        public VisibleUnitType VisibleType { get; }

        public int InputSize => VisibleCount;

        public int OutputSize => HiddenCount;

        public long ParameterCount => weights.Length + VisibleCount + HiddenCount;

        public ICollection<LearningRateOptimizer> Optimizers => optimizers;

        public Quad[] Values { get; private set; } = Array.Empty<Quad>();

        public Quad[] Errors { get; }

        public Quad[] InputGradients { get; private set; } = Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        // energy model

        public Quad[] HiddenProbabilities(params Quad[] visible)
        {
            GradientUtils.CheckLength(visible, VisibleCount, nameof(visible));
            return Up(visible);
        }

        public Quad[] VisibleMeans(params Quad[] hidden)
        {
            GradientUtils.CheckLength(hidden, HiddenCount, nameof(hidden));
            return Down(hidden);
        }

        public Quad[] Reconstruct(params Quad[] visible) => Down(HiddenProbabilities(visible));

        public Quad FreeEnergy(params Quad[] visible)
        {
            GradientUtils.CheckLength(visible, VisibleCount, nameof(visible));
            Quad[] inputs = HiddenInputs(visible);
            double energy = 0;
            for (int i = 0; i < VisibleCount; i++)
            {
                energy += VisibleType == VisibleUnitType.Binary
                    ? -(double)visibleBias[i] * visible[i]
                    : ((double)visible[i] - visibleBias[i]) * ((double)visible[i] - visibleBias[i]) / 2;
            }

            foreach (Quad x in inputs) energy -= Softplus(x);
            return (Quad)energy;
        }

        /// <summary>
        /// c + Wᵀ v
        /// </summary>
        private Quad[] HiddenInputs(ReadOnlySpan<Quad> visible)
        {
            var inputs = (Quad[])hiddenBias.Clone();
            for (int i = 0; i < VisibleCount; i++) VectorMath.Axpy(visible[i], weights.AsSpan(i * HiddenCount, HiddenCount), inputs);
            return inputs;
        }

        private Quad[] Up(ReadOnlySpan<Quad> visible)
        {
            Quad[] p = HiddenInputs(visible);
            for (int j = 0; j < p.Length; j++) p[j] = Sigmoid(p[j]);
            return p;
        }

        private Quad[] Down(ReadOnlySpan<Quad> hidden)
        {
            var means = new Quad[VisibleCount];
            for (int i = 0; i < VisibleCount; i++)
            {
                double sum = visibleBias[i];
                ReadOnlySpan<Quad> row = weights.AsSpan(i * HiddenCount, HiddenCount);
                for (int j = 0; j < HiddenCount; j++) sum += (double)row[j] * hidden[j];
                means[i] = VisibleType == VisibleUnitType.Binary ? Sigmoid(sum) : (Quad)sum;
            }

            return means;
        }

        private Quad[] SampleBinary(Quad[] probabilities)
        {
            var states = new Quad[probabilities.Length];
            for (int i = 0; i < states.Length; i++) states[i] = random.NextDouble() < probabilities[i] ? 1 : 0;
            return states;
        }

        /// <summary>
        /// A visible sample from its means: Bernoulli for binary units, mean plus N(0, 1) noise for Gaussian ones
        /// </summary>
        private Quad[] SampleVisible(Quad[] means)
        {
            if (VisibleType == VisibleUnitType.Binary) return SampleBinary(means);
            var states = new Quad[means.Length];
            for (int i = 0; i < states.Length; i++) states[i] = (Quad)(means[i] + Normal());
            return states;
        }

        // training

        /// <summary>
        /// Gradient of the mean log-likelihood of the samples as contrastive divergence estimates it: ⟨v hᵀ⟩ of the data
        /// minus ⟨v hᵀ⟩ of the negative phase, for W, b and c. Advances the persistent chains when there are any
        /// </summary>
        internal (double[] Weights, double[] Visible, double[] Hidden, double Error) Gradient(IReadOnlyList<Quad[]> samples)
        {
            var dw = new double[weights.Length];
            var db = new double[VisibleCount];
            var dc = new double[HiddenCount];
            double error = 0;

            void Add(Quad[] v, Quad[] h, double sign)
            {
                for (int i = 0; i < VisibleCount; i++)
                {
                    db[i] += sign * v[i];
                    if (v[i] == 0) continue;
                    double scaled = sign * v[i];
                    for (int j = 0; j < HiddenCount; j++) dw[(i * HiddenCount) + j] += scaled * h[j];
                }

                for (int j = 0; j < HiddenCount; j++) dc[j] += sign * h[j];
            }

            foreach (Quad[] v0 in samples)
            {
                Quad[] h0 = Up(v0);
                Add(v0, h0, 1);

                Quad[] reconstruction = Down(SampleBinary(h0));
                for (int i = 0; i < VisibleCount; i++) error += ((double)reconstruction[i] - v0[i]) * ((double)reconstruction[i] - v0[i]) / VisibleCount;

                if (PersistentChains > 0) continue;

                // CD-k from the sample: visible means, sampled hidden states, hidden probabilities in the statistics
                Quad[] v = reconstruction, h = Up(v);
                for (int step = 1; step < GibbsSteps; step++)
                {
                    v = Down(SampleBinary(h));
                    h = Up(v);
                }

                Add(v, h, -1);
            }

            int count = samples.Count;
            if (PersistentChains > 0)
            {
                chains ??= Enumerable.Range(0, PersistentChains).Select(c => (Quad[])samples[c % count].Clone()).ToArray();
                for (int c = 0; c < chains.Length; c++)
                {
                    Quad[] v = chains[c];
                    for (int step = 0; step < GibbsSteps; step++) v = SampleVisible(Down(SampleBinary(Up(v))));
                    chains[c] = v;
                }

                // the negative phase of every sample is the mean over the chains
                double weight = (double)count / chains.Length;
                foreach (Quad[] v in chains) Add(v, Up(v), -weight);
            }

            for (int i = 0; i < dw.Length; i++) dw[i] /= count;
            for (int i = 0; i < db.Length; i++) db[i] /= count;
            for (int j = 0; j < dc.Length; j++) dc[j] /= count;
            return (dw, db, dc, error / count);
        }

        public Quad Train(params Quad[] visible) => TrainBatch(new[] { visible });

        public Quad TrainBatch(IReadOnlyList<Quad[]> samples)
        {
            ArgumentNullException.ThrowIfNull(samples);
            if (samples.Count == 0) throw new ArgumentException("At least one sample is required", nameof(samples));
            foreach (Quad[] sample in samples) GradientUtils.CheckLength(sample, VisibleCount, nameof(samples));

            (double[] dw, double[] db, double[] dc, double error) = Gradient(samples);

            // the optimizers descend, so they get the gradient of the negative log-likelihood
            weightOptimizer.Update(weights, Negated(dw));
            visibleOptimizer.Update(visibleBias, Negated(db));
            hiddenOptimizer.Update(hiddenBias, Negated(dc));
            return (Quad)error;
        }

        private static Quad[] Negated(double[] values) => Array.ConvertAll(values, x => (Quad)(-x));

        // sampling

        public Quad[] Generate(int steps, Quad[] start = null)
        {
            if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "At least one step is required");
            Quad[] v;
            if (start != null)
            {
                GradientUtils.CheckLength(start, VisibleCount, nameof(start));
                v = (Quad[])start.Clone();
            }
            else
            {
                v = Enumerable.Range(0, VisibleCount).Select(_ => VisibleType == VisibleUnitType.Binary ? (Quad)(random.Next(2)) : (Quad)Normal()).ToArray();
            }

            Quad[] means = null;
            for (int step = 0; step < steps; step++)
            {
                means = Down(SampleBinary(Up(v)));
                v = SampleVisible(means);
            }

            return means;
        }

        public Quad[] FillIn(Quad?[] visible, int steps = 200)
        {
            ArgumentNullException.ThrowIfNull(visible);
            if (visible.Length != VisibleCount) throw new ArgumentException($"Expected {VisibleCount} visible values (null for a missing one) but found {visible.Length}", nameof(visible));
            if (steps < 2) throw new ArgumentOutOfRangeException(nameof(steps), "At least two steps are required");

            Quad[] v = visible.Select(x => x ?? (VisibleType == VisibleUnitType.Binary ? 0.5f : 0)).ToArray();
            var sums = new double[VisibleCount];
            int kept = 0;
            for (int step = 0; step < steps; step++)
            {
                Quad[] means = Down(SampleBinary(Up(v)));
                Quad[] sample = SampleVisible(means);
                for (int i = 0; i < VisibleCount; i++)
                {
                    if (visible[i].HasValue) continue;
                    v[i] = sample[i];
                    if (step >= steps / 2) sums[i] += means[i];
                }

                if (step >= steps / 2) kept++;
            }

            return visible.Select((x, i) => x ?? (Quad)(sums[i] / kept)).ToArray();
        }

        // vector network: p(h | v) as a sigmoid layer

        public Quad[] Propagate(params Quad[] values)
        {
            GradientUtils.CheckLength(values, VisibleCount, nameof(values));
            lastVisible = (Quad[])values.Clone();
            Values = Up(values);
            return (Quad[])Values.Clone();
        }

        public Quad Backpropagate(params Quad[] targets)
        {
            GradientUtils.CheckLength(targets, HiddenCount, nameof(targets));
            if (lastVisible == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            var results = new List<ErrorResult>(HiddenCount);
            for (int j = 0; j < HiddenCount; j++) results.Add(new ErrorResult { Target = targets[j], Predicted = Values[j] });
            BackpropagateGradient(lossFunction.CalculateGradient(results));
            return lossFunction.CalculateLoss(results);
        }

        /// <summary>
        /// Through the sigmoid of the hidden units; updates W and the hidden biases (the visible biases take no part in
        /// p(h | v)) and returns the gradient of the visible values, computed with the weights before the update
        /// </summary>
        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, HiddenCount, nameof(outputGradients));
            if (lastVisible == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            outputGradients.CopyTo(Errors, 0);
            var delta = new Quad[HiddenCount];
            for (int j = 0; j < HiddenCount; j++) delta[j] = outputGradients[j] * Values[j] * (1 - Values[j]);

            var inputGradients = new Quad[VisibleCount];
            var weightGradients = new Quad[weights.Length];
            for (int i = 0; i < VisibleCount; i++)
            {
                ReadOnlySpan<Quad> row = weights.AsSpan(i * HiddenCount, HiddenCount);
                double sum = 0;
                for (int j = 0; j < HiddenCount; j++) sum += (double)row[j] * delta[j];
                inputGradients[i] = (Quad)sum;
                VectorMath.Axpy(lastVisible[i], delta, weightGradients.AsSpan(i * HiddenCount, HiddenCount));
            }

            weightOptimizer.Update(weights, weightGradients);
            hiddenOptimizer.Update(hiddenBias, delta);
            InputGradients = inputGradients;
            return (Quad[])inputGradients.Clone();
        }

        // numbers

        private static Quad Sigmoid(double x) => (Quad)(1 / (1 + Math.Exp(-x)));

        /// <summary>
        /// ln(1 + eˣ) without overflow
        /// </summary>
        internal static double Softplus(double x) => x > 0 ? x + Math.Log(1 + Math.Exp(-x)) : Math.Log(1 + Math.Exp(x));

        private double Normal()
        {
            double u = 1 - random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble());
        }

        /// <summary>
        /// A machine rebuilt from a file
        /// </summary>
        internal static RestrictedBoltzmannMachine Restore(RestrictedBoltzmannMachineSettings settings, float[] weights, float[] visibleBias, float[] hiddenBias, float? learningRate)
        {
            RestrictedBoltzmannMachine machine = Build(settings);
            if (weights?.Length != machine.weights.Length || visibleBias?.Length != machine.VisibleCount || hiddenBias?.Length != machine.HiddenCount)
                throw new ArgumentException("The saved weights do not fit the machine", nameof(weights));

            for (int i = 0; i < weights.Length; i++) machine.weights[i] = weights[i];
            for (int i = 0; i < visibleBias.Length; i++) machine.visibleBias[i] = visibleBias[i];
            for (int j = 0; j < hiddenBias.Length; j++) machine.hiddenBias[j] = hiddenBias[j];
            if (learningRate.HasValue)
            {
                foreach (LearningRateOptimizer optimizer in machine.optimizers) optimizer.LearningRate = learningRate.Value;
            }

            return machine;
        }

        internal float LearningRate => weightOptimizer.LearningRate;
    }
}
