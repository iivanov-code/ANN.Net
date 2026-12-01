using System;
using System.Collections.Generic;
using ANN.Net.Transformers;

namespace ANN.Net.Experts
{
    /// <summary>
    /// The experts one input goes to: their indexes in ascending order, their gates, and the soft-max probabilities of
    /// all experts
    /// </summary>
    internal sealed class Route
    {
        public Route(int[] experts, Quad[] gates, Quad[] probabilities)
        {
            Experts = experts;
            Gates = gates;
            Probabilities = probabilities;
        }

        public int[] Experts { get; }

        public Quad[] Gates { get; }

        public Quad[] Probabilities { get; }
    }

    /// <summary>
    /// Top-k routing of a mixture of experts. The gate's outputs (logits) go through a soft-max; the k experts with the
    /// highest probability are chosen (the lower index on a tie). With k = 1 the gate of the expert is its probability,
    /// as in Switch Transformer, so the router also learns from the task; with k &gt; 1 the chosen probabilities are
    /// divided by their sum, as in Mixtral. The load balancing loss of a group of routed inputs is α · E · Σᵢ fᵢ Pᵢ
    /// (Switch Transformer), with fᵢ the share of the routings that chose expert i and Pᵢ the mean probability of expert
    /// i; it is α when every expert gets the same share, and more when the router favours some
    /// </summary>
    internal static class ExpertRouting
    {
        public static Route Choose(ReadOnlySpan<Quad> logits, int k)
        {
            if (k < 1 || k > logits.Length) throw new ArgumentOutOfRangeException(nameof(k));

            var probabilities = logits.ToArray();
            TransformerUtils.SoftMax(probabilities);

            var chosen = new int[k];
            var taken = new bool[probabilities.Length];
            for (int n = 0; n < k; n++)
            {
                int best = -1;
                for (int i = 0; i < probabilities.Length; i++)
                {
                    if (!taken[i] && (best < 0 || probabilities[i] > probabilities[best])) best = i;
                }

                taken[best] = true;
                chosen[n] = best;
            }

            Array.Sort(chosen);
            var gates = new Quad[k];
            if (k == 1)
            {
                gates[0] = probabilities[chosen[0]];
            }
            else
            {
                double sum = 0;
                foreach (int i in chosen) sum += probabilities[i];
                for (int n = 0; n < k; n++) gates[n] = (Quad)(probabilities[chosen[n]] / sum);
            }

            return new Route(chosen, gates, probabilities);
        }

        /// <summary>
        /// Gradient of the loss with respect to the logits through the gates, given ∂L/∂gate of every chosen expert
        /// (which is ⟨∂L/∂y, output of the expert⟩), added to <paramref name="logitGradients"/>
        /// </summary>
        public static void AddGateGradients(Route route, ReadOnlySpan<double> gateGradients, Span<Quad> logitGradients)
        {
            int[] experts = route.Experts;
            if (experts.Length == 1)
            {
                // g = p_s: ∂g/∂z_j = p_s (δ_sj - p_j)
                int s = experts[0];
                double scale = gateGradients[0] * (double)route.Probabilities[s];
                for (int j = 0; j < logitGradients.Length; j++)
                {
                    logitGradients[j] += (Quad)(scale * ((j == s ? 1 : 0) - (double)route.Probabilities[j]));
                }

                return;
            }

            // the gates are the soft-max of the chosen logits: ∂L/∂z_j = g_j (a_j - Σ g_i a_i) for the chosen experts
            double mean = 0;
            for (int n = 0; n < experts.Length; n++) mean += (double)route.Gates[n] * gateGradients[n];
            for (int n = 0; n < experts.Length; n++)
            {
                logitGradients[experts[n]] += (Quad)((double)route.Gates[n] * (gateGradients[n] - mean));
            }
        }

        /// <summary>
        /// Load balancing loss of a group of routed inputs, with its gradient with respect to every input's logits added
        /// to <paramref name="logitGradients"/>: ∂L/∂z_tj = α E / T · p_tj (f_j - Σᵢ fᵢ p_ti). The shares f are counts and
        /// get no gradient, as in Switch Transformer
        /// </summary>
        public static double AddBalancingGradients(IReadOnlyList<Route> routes, int experts, float weight, IReadOnlyList<Quad[]> logitGradients)
        {
            int count = routes.Count;
            if (count == 0 || weight == 0) return 0;

            var shares = new double[experts];
            var meanProbabilities = new double[experts];
            foreach (Route route in routes)
            {
                foreach (int i in route.Experts) shares[i] += 1.0 / (count * route.Experts.Length);
                for (int i = 0; i < experts; i++) meanProbabilities[i] += (double)route.Probabilities[i] / count;
            }

            double loss = 0;
            for (int i = 0; i < experts; i++) loss += shares[i] * meanProbabilities[i];
            loss *= (double)weight * experts;

            double scale = (double)weight * experts / count;
            for (int t = 0; t < count; t++)
            {
                Quad[] p = routes[t].Probabilities;
                double expected = 0;
                for (int i = 0; i < experts; i++) expected += shares[i] * (double)p[i];
                for (int j = 0; j < experts; j++) logitGradients[t][j] += (Quad)(scale * (double)p[j] * (shares[j] - expected));
            }

            return loss;
        }
    }
}
