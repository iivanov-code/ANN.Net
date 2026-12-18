using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using static ANN.Net.Recurrent.RecurrentMath;

namespace ANN.Net.Recurrent
{
    /// <summary>
    /// Gated recurrent unit (Cho et al. 2014): r = σ(W_r [x, h(t-1)] + b_r), u = σ(W_u [x, h(t-1)] + b_u),
    /// n = tanh(W_n [x, r ⊙ h(t-1)] + b_n) and h(t) = (1 - u) ⊙ n + u ⊙ h(t-1). The gate columns are r, u, n.
    /// With the reset gate after the recurrent weights (PyTorch, Keras with reset_after, ONNX linear_before_reset 1)
    /// the candidate is n = tanh(W_n x + b_in + r ⊙ (U_n h(t-1) + b_hn)): b_in is the bias of column n and b_hn,
    /// <see cref="RecurrentBias"/>, a tensor of its own
    /// </summary>
    internal sealed class GruLayer : RecurrentLayer
    {
        private readonly float[] dReset;
        private readonly RecurrentTensor recurrentBias;
        private readonly float[] recurrentDeltas;

        /// <param name="updateGateBias">Initial bias of the update gates; a positive bias keeps the state from the start</param>
        /// <param name="resetAfter">Whether the reset gate scales U_n h(t-1) + b_hn instead of h(t-1)</param>
        public GruLayer(int inputSize, int hiddenSize, float updateGateBias, bool resetAfter, OptimizerTypes optimizerType, ICollection<LearningRateOptimizer> optimizers)
            : base(inputSize, hiddenSize, 3, false, optimizerType, optimizers)
        {
            dReset = new float[hiddenSize];
            Biases.Weights.Slice(hiddenSize, hiddenSize).Fill(updateGateBias);
            if (resetAfter)
            {
                recurrentBias = new RecurrentTensor(hiddenSize, optimizerType, optimizers);
                recurrentDeltas = new float[Columns];
            }
        }

        private GruLayer(GruLayer master, ReplicaContext context)
            : base(master, context)
        {
            dReset = new float[master.HiddenSize];
            if (master.ResetAfter)
            {
                recurrentBias = master.recurrentBias.Replicate(context, "recurrentBiases");
                recurrentDeltas = new float[master.Columns];
            }
        }

        public override RecurrentLayer Replicate(ReplicaContext context) => new GruLayer(this, context);

        /// <summary>
        /// Whether the reset gate is applied after the recurrent weights of the candidate
        /// </summary>
        public bool ResetAfter => recurrentBias != null;

        /// <summary>
        /// b_hn, the bias added to U_n h(t-1) before the reset gate scales it; null when the reset gate comes first
        /// </summary>
        public RecurrentTensor RecurrentBias => recurrentBias;

        public override IEnumerable<RecurrentTensor> Tensors => ResetAfter ? new[] { Weights, Biases, recurrentBias } : base.Tensors;

        protected override void Forward(ReadOnlySpan<float> x, ReadOnlySpan<float> hPrevious, ReadOnlySpan<float> cPrevious,
                                        Span<float> gate, Span<float> extra, Span<float> h, Span<float> c)
        {
            int n = HiddenSize;
            ReadOnlySpan<float> weights = Weights.Weights;
            Biases.Weights.CopyTo(gate);
            Affine(x, weights, 0, Columns, 0, gate);
            Affine(hPrevious, weights, InputSize, Columns, 0, gate.Slice(0, 2 * n));

            if (ResetAfter)
            {
                // extra keeps U_n h(t-1) + b_hn, which the reset gate scales
                recurrentBias.Weights.CopyTo(extra);
                Affine(hPrevious, weights, InputSize, Columns, 2 * n, extra.Slice(0, n));
                for (int j = 0; j < n; j++)
                {
                    float reset = Sigmoid(gate[j]);
                    gate[j] = reset;
                    gate[n + j] = Sigmoid(gate[n + j]);
                    gate[(2 * n) + j] += reset * extra[j];
                }
            }
            else
            {
                for (int j = 0; j < n; j++)
                {
                    gate[j] = Sigmoid(gate[j]);
                    gate[n + j] = Sigmoid(gate[n + j]);
                    extra[j] = gate[j] * hPrevious[j];
                }

                // the candidate reads the previous hidden vector through the reset gate
                Affine(extra, weights, InputSize, Columns, 2 * n, gate.Slice(2 * n, n));
            }

            for (int j = 0; j < n; j++)
            {
                float candidate = MathF.Tanh(gate[(2 * n) + j]), update = gate[n + j];
                gate[(2 * n) + j] = candidate;
                h[j] = ((1 - update) * candidate) + (update * hPrevious[j]);
            }
        }

        protected override void Backward(int t, ReadOnlySpan<float> dh, Span<float> dc, Span<float> deltas, Span<float> dhPrevious, Span<float> dx)
        {
            int n = HiddenSize;
            ReadOnlySpan<float> gate = Gates(t), extra = Extra(t), hPrevious = H(t - 1);
            ReadOnlySpan<float> weights = Weights.Weights;
            Span<float> gradients = Weights.Gradients;

            for (int j = 0; j < n; j++)
            {
                float update = gate[n + j], candidate = gate[(2 * n) + j];
                dhPrevious[j] += dh[j] * update;
                deltas[n + j] = dh[j] * (hPrevious[j] - candidate) * update * (1 - update);
                deltas[(2 * n) + j] = dh[j] * (1 - update) * (1 - (candidate * candidate));
            }

            if (ResetAfter)
            {
                // the candidate sum gets r ⊙ (U_n h(t-1) + b_hn): its gradient reaches r through the recurrent part,
                // and U_n and b_hn through r
                Span<float> recurrentGradients = recurrentBias.Gradients;
                for (int j = 0; j < n; j++)
                {
                    float reset = gate[j], dCandidate = deltas[(2 * n) + j], dRecurrent = dCandidate * reset;
                    deltas[j] = dCandidate * extra[j] * reset * (1 - reset);
                    recurrentDeltas[j] = deltas[j];
                    recurrentDeltas[n + j] = deltas[n + j];
                    recurrentDeltas[(2 * n) + j] = dRecurrent;
                    recurrentGradients[j] += dRecurrent;
                }

                Axpy(1, deltas, Biases.Gradients);
                AffineBackward(X(t), weights, gradients, 0, Columns, 0, deltas, dx);
                if (t > 0) AffineBackward(hPrevious, weights, gradients, InputSize, Columns, 0, recurrentDeltas, dhPrevious);
                return;
            }

            Span<float> candidateDeltas = deltas.Slice(2 * n, n);
            Array.Clear(dReset);
            AffineBackward(extra, weights, gradients, InputSize, Columns, 2 * n, candidateDeltas, dReset);

            for (int j = 0; j < n; j++)
            {
                float reset = gate[j];
                dhPrevious[j] += dReset[j] * reset;
                deltas[j] = dReset[j] * hPrevious[j] * reset * (1 - reset);
            }

            Axpy(1, deltas, Biases.Gradients);
            AffineBackward(X(t), weights, gradients, 0, Columns, 0, deltas, dx);
            if (t > 0) AffineBackward(hPrevious, weights, gradients, InputSize, Columns, 0, deltas.Slice(0, 2 * n), dhPrevious);
        }
    }
}
