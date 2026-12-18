using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using static System.Math;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// One optimizer for a whole array of trainable values that are always updated together (a weight matrix, a bias
    /// vector, an embedding row). Its state lives in arrays, one entry per value, and the step count is shared, so it
    /// replaces one optimizer object per value. Every update rule is the same as in the per-value optimizer of the type
    /// (<see cref="Adam"/>, <see cref="RMSprop"/>, ...), so the values change exactly as they would there
    /// </summary>
    [Serializable]
    internal sealed class ArrayOptimizer : LearningRateOptimizer, IStatefulOptimizer
    {
        private const float Epsilon = 1e-8f;

        private static readonly Quad Beta1 = 0.9f;
        private static readonly Quad Beta2 = 0.999f;
        private static readonly Quad Beta = 0.9f;

        private readonly Quad[] m;
        private readonly Quad[] v;
        private readonly Quad[] vHat;
        private readonly Quad[] collected;
        private bool received;
        private bool frozen;
        private uint t = 1;

        // Lookahead: the slow values, and the steps taken in the current cycle, as LearningRateOptimizer.LookAhead
        // keeps them for one value
        private Quad[] slow;
        private int lookaheadPosition;

        // LAMB: the step of every value before the trust ratio, and whether the step came in pieces, so that Advance
        // applies it to the whole tensor
        [NonSerialized]
        private Quad[] pending;

        [NonSerialized]
        private bool deferred;
        private Quad correction1, correction2, nextCorrection1;

        /// <summary>
        /// The update rule: <see cref="Type"/>, except Adam for AdamW, which is Adam with weight decay
        /// </summary>
        private readonly OptimizerTypes rule;

        // quantization-aware training: the tensor the optimizer updates, how its int8 scales are grouped, and the
        // full-precision values the steps change while the tensor holds them rounded
        [NonSerialized]
        private TensorValues quantizable;

        [NonSerialized]
        private int quantizationChannels, quantizationStride;

        [NonSerialized]
        private Quad[] master;

        [NonSerialized]
        private QuantizationFormat quantization;

        public ArrayOptimizer(OptimizerTypes type, int length)
        {
            if (length < 0) throw new ArgumentOutOfRangeException(nameof(length), length, "Must not be negative");

            Type = type;
            Length = length;
            rule = type == OptimizerTypes.AdamW ? OptimizerTypes.Adam : type;
            if (type == OptimizerTypes.AdamW) WeightDecay = AdamW.DefaultWeightDecay;

            switch (rule)
            {
                case OptimizerTypes.Normal:
                    break;
                case OptimizerTypes.Momentum:
                case OptimizerTypes.Nesterov:
                case OptimizerTypes.RMSprop:
                case OptimizerTypes.Adagrad:
                    v = new Quad[length];
                    break;
                case OptimizerTypes.Lion:
                    m = new Quad[length];
                    break;
                case OptimizerTypes.Adam:
                case OptimizerTypes.AdaMax:
                case OptimizerTypes.Nadam:
                case OptimizerTypes.Adadelta:
                case OptimizerTypes.Lamb:
                    m = new Quad[length];
                    v = new Quad[length];
                    break;
                case OptimizerTypes.AmsGrad:
                    m = new Quad[length];
                    v = new Quad[length];
                    vHat = new Quad[length];
                    break;
                default:
                    throw new ArgumentException("Invalid optimizer type", nameof(type));
            }

            Prepare();
        }

        /// <summary>
        /// Optimizer of a training replica: it adds up the gradients it is given and leaves the values unchanged, so
        /// that <see cref="ApplyAverage"/> can update the values of <paramref name="master"/> once for a whole batch
        /// </summary>
        private ArrayOptimizer(ArrayOptimizer master)
        {
            owner = master;
            Type = master.Type;
            rule = master.rule;
            Length = master.Length;
            collected = new Quad[Length];
        }

        /// <summary>
        /// The optimizer a collector gathers gradients for; null for an optimizer that updates its values itself
        /// </summary>
        [NonSerialized]
        private readonly ArrayOptimizer owner;

        /// <summary>
        /// Whether the values are frozen (fine-tuning): a frozen tensor takes no steps, keeps its optimizer state as it
        /// is, gets no weight decay and contributes nothing to gradient clipping, while the layers still pass gradients
        /// through it to the layers before. The collector of a training replica follows the optimizer it collects for
        /// </summary>
        public bool Frozen
        {
            get => owner?.Frozen ?? frozen;
            set
            {
                if (owner != null) throw new InvalidOperationException("Freeze the tensor of the network, not that of a training replica");
                frozen = value;
            }
        }

        public static ArrayOptimizer Collector(ArrayOptimizer master) => new ArrayOptimizer(master ?? throw new ArgumentNullException(nameof(master)));

        public bool IsCollector => collected != null;

        public void ClearCollected()
        {
            if (collected == null) return;
            Array.Clear(collected);
            received = false;
        }

        /// <summary>
        /// Updates <paramref name="values"/> with the mean of the gradients the collectors added up, summed in the order
        /// of the collectors, as one step of this optimizer
        /// </summary>
        public void ApplyAverage(Span<Quad> values, IReadOnlyList<ArrayOptimizer> collectors, int samples, float scale = 1)
        {
            // values that no sample of the batch used (an expert no token chose) take no step, exactly as when the
            // samples are trained one at a time
            bool used = false;
            foreach (ArrayOptimizer collector in collectors) used |= collector.received;
            if (!used || Frozen) return;

            var means = (Quad[])collectors[0].collected.Clone();
            for (int c = 1; c < collectors.Count; c++) Add(collectors[c].collected, means);

            Quad divisor = samples;
            for (int i = 0; i < means.Length; i++) means[i] /= divisor;
            if (scale != 1)
            {
                for (int i = 0; i < means.Length; i++) means[i] *= scale;
            }

            Step(values.Slice(0, Length), means, 0);
            Advance();
        }

        /// <summary>
        /// Squared L2 norm of the mean of the gradients the collectors added up
        /// </summary>
        public static double SquaredAverageNorm(IReadOnlyList<ArrayOptimizer> collectors, int samples)
        {
            double sum = 0;
            int length = collectors[0].Length;
            for (int i = 0; i < length; i++)
            {
                double total = 0;
                foreach (ArrayOptimizer collector in collectors) total += collector.collected[i];
                total /= samples;
                sum += total * total;
            }

            return sum;
        }

        public OptimizerTypes Type { get; }

        /// <summary>
        /// Marks the optimizer's tensor as weights that quantization-aware training rounds: element k has the int8 scale
        /// of channel (k / <paramref name="stride"/>) % <paramref name="channels"/>, as in compact networks
        /// </summary>
        public ArrayOptimizer Quantizable(Quad[] values, int channels, int stride = 1) => Quantizable(() => values, channels, stride);

        public ArrayOptimizer Quantizable(Quad[,] values, int channels, int stride = 1) =>
            Quantizable(() => MemoryMarshal.CreateSpan(ref System.Runtime.CompilerServices.Unsafe.As<byte, Quad>(ref MemoryMarshal.GetArrayDataReference(values)), values.Length), channels, stride);

        private ArrayOptimizer Quantizable(TensorValues values, int channels, int stride)
        {
            if (channels < 1) throw new ArgumentOutOfRangeException(nameof(channels), channels, "Must be at least 1");
            if (stride < 1) throw new ArgumentOutOfRangeException(nameof(stride), stride, "Must be at least 1");

            quantizable = values;
            quantizationChannels = channels;
            quantizationStride = stride;
            return this;
        }

        public bool CanQuantize => quantizable != null;

        /// <summary>
        /// The tensor quantization-aware training rounds, with its int8 grouping
        /// </summary>
        internal Span<Quad> QuantizedValues => quantizable().Slice(0, Length);

        internal int QuantizationChannels => quantizationChannels;

        internal int QuantizationStride => quantizationStride;

        /// <summary>
        /// The format the tensor's values are rounded to, or <see cref="QuantizationFormat.None"/>
        /// </summary>
        public QuantizationFormat Quantization => quantization;

        /// <summary>
        /// From now on the tensor holds its values rounded to <paramref name="format"/>, which the network computes
        /// with, and the steps change a full-precision copy kept here: the gradients at the rounded values pass straight
        /// through to it (the straight-through estimator)
        /// </summary>
        public void Quantize(QuantizationFormat format)
        {
            if (!CanQuantize) throw new InvalidOperationException("The values of this optimizer are not quantized");
            if (collected != null) throw new InvalidOperationException("Training replicas do not quantize");
            if (format == QuantizationFormat.None)
            {
                StopQuantizing(keepQuantized: false);
                return;
            }

            if (!Enum.IsDefined(format)) throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown format");

            master ??= quantizable().Slice(0, Length).ToArray();
            quantization = format;
            Round();
        }

        /// <summary>
        /// Ends quantization-aware training: the tensor keeps the rounded values it computes with, or takes back the
        /// full-precision ones
        /// </summary>
        public void StopQuantizing(bool keepQuantized)
        {
            if (master != null && !keepQuantized) master.CopyTo(quantizable());
            master = null;
            quantization = QuantizationFormat.None;
        }

        /// <summary>
        /// The tensor's values rounded from the full-precision copy
        /// </summary>
        private void Round()
        {
            Span<Quad> values = quantizable().Slice(0, Length);
            switch (quantization)
            {
                case QuantizationFormat.Half:
                    for (int i = 0; i < master.Length; i++) values[i] = (float)(Half)(float)master[i];
                    break;
                case QuantizationFormat.BFloat16:
                    for (int i = 0; i < master.Length; i++) values[i] = Utils.LowPrecision.ToBFloat16(master[i]);
                    break;
                case QuantizationFormat.Int8:
                    float[] floats = MemoryMarshal.Cast<Quad, float>(master.AsSpan()).ToArray();
                    float[] scales = Compact.WeightMatrix.Int8Scales(floats, quantizationChannels, quantizationStride);
                    for (int i = 0; i < floats.Length; i++)
                    {
                        float scale = scales[(i / quantizationStride) % quantizationChannels];
                        values[i] = Compact.WeightMatrix.Quantize(floats[i], scale) * scale;
                    }

                    break;
            }
        }

        public int Length { get; }

        /// <summary>
        /// Values of state kept per trainable value
        /// </summary>
        public int StatePerValue => (m == null ? 0 : 1) + (v == null ? 0 : 1) + (vHat == null ? 0 : 1);

        /// <summary>
        /// Creates the optimizer and registers it, so the learning rate can be set through the collection
        /// </summary>
        public static ArrayOptimizer Create(OptimizerTypes type, int length, ICollection<LearningRateOptimizer> optimizers)
        {
            var optimizer = new ArrayOptimizer(type, length);
            optimizers.Add(optimizer);
            return optimizer;
        }

        /// <summary>
        /// One step of every value: values[i] changes by its gradient gradients[i]
        /// </summary>
        public void Update(Quad[] values, Quad[] gradients)
        {
            Step(values.AsSpan(0, Length), gradients.AsSpan(0, Length), 0);
            Advance();
        }

        /// <summary>
        /// Elements <paramref name="start"/> to start + values.Length - 1 of a step, as <see cref="Calculate"/> computes
        /// them one by one; call <see cref="Advance"/> once all elements of the step are done. The update rule is chosen
        /// once, and the rules whose operations <see cref="Vector{T}"/> has run several elements at a time with the same
        /// operations in the same order, so the values are the same as element by element. AdaMax and AMSGrad take the
        /// maximum, whose NaN handling differs between vector and scalar code, so they stay element by element
        /// </summary>
        public void Step(Span<Quad> values, ReadOnlySpan<Quad> gradients, int start)
        {
            if (gradients.Length != values.Length) throw new ArgumentException("Every value needs a gradient", nameof(gradients));
            if (start < 0 || start + values.Length > Length) throw new ArgumentOutOfRangeException(nameof(start));
            if (Frozen) return;

            if (collected != null)
            {
                Add(gradients, collected.AsSpan(start, values.Length));
                received = true;
                return;
            }

            // in quantization-aware training the steps change the full-precision values; Advance rounds them again
            if (master != null) values = master.AsSpan(start, values.Length);

            // Lookahead: a cycle starts from the values before its first step
            if (CycleStarts) values.CopyTo((slow ??= new Quad[Length]).AsSpan(start, values.Length));

            if (rule == OptimizerTypes.Lamb)
            {
                LambStep(values, gradients, start);
                return;
            }

            // decoupled weight decay: the values shrink first, then the rule updates them as without decay
            if (WeightDecay != 0) Utils.VectorMath.Scale(DecayFactor, values, values);

            int done = Vector.IsHardwareAccelerated ? VectorStep(Floats(values), Floats(gradients), start) : 0;
            for (int i = done; i < values.Length; i++)
            {
                values[i] = Rule(start + i, gradients[i], values[i]);
            }

            if (CycleEnds) Synchronize(values, start);
        }

        /// <summary>
        /// The steps of the current Lookahead cycle taken so far; 0 without Lookahead
        /// </summary>
        private int CyclePosition => LookaheadSteps > 0 && lookaheadPosition < LookaheadSteps ? lookaheadPosition : 0;

        /// <summary>
        /// Whether this step is the first of a Lookahead cycle
        /// </summary>
        private bool CycleStarts => LookaheadSteps > 0 && CyclePosition == 0;

        /// <summary>
        /// Whether this step is the last of a Lookahead cycle, after which the slow values move toward the fast ones
        /// </summary>
        private bool CycleEnds => LookaheadSteps > 0 && CyclePosition + 1 >= LookaheadSteps;

        /// <summary>
        /// The end of a Lookahead cycle: the slow values move α of the way to the values, which become them
        /// </summary>
        private void Synchronize(Span<Quad> values, int start)
        {
            float alpha = LookaheadAlpha;
            for (int i = 0; i < values.Length; i++)
            {
                Quad synchronized = LookaheadInterpolation(slow[start + i], values[i], alpha);
                slow[start + i] = synchronized;
                values[i] = synchronized;
            }
        }

        /// <summary>
        /// The LAMB step of elements <paramref name="start"/> on: the moving averages, and the step before the trust
        /// ratio. The trust ratio needs the whole tensor, so a step of the whole tensor is applied at once, and a step
        /// in pieces by <see cref="Advance"/>
        /// </summary>
        private void LambStep(Span<Quad> values, ReadOnlySpan<Quad> gradients, int start)
        {
            pending ??= new Quad[Length];
            for (int i = 0; i < values.Length; i++) pending[start + i] = LambDirection(start + i, gradients[i], values[i]);

            if (start == 0 && values.Length == Length) ApplyLamb(values);
            else deferred = true;
        }

        private Quad LambDirection(int index, Quad gradient, Quad weight)
        {
            m[index] = (Beta1 * m[index]) + ((1 - Beta1) * gradient);
            v[index] = (Beta2 * v[index]) + ((1 - Beta2) * gradient * gradient);
            Quad mHat = m[index] / correction1;
            Quad vHatValue = v[index] / correction2;
            return Lamb.Direction(mHat, vHatValue, weight, WeightDecay);
        }

        /// <summary>
        /// Applies the pending LAMB steps scaled by the trust ratio ‖values‖ / ‖steps‖ (1 when either is 0, and for a
        /// tensor of one value), then the end of a Lookahead cycle
        /// </summary>
        private void ApplyLamb(Span<Quad> values)
        {
            Quad ratio = 1;
            if (Length > 1)
            {
                double weights = 0, steps = 0;
                for (int i = 0; i < Length; i++)
                {
                    weights += (double)values[i] * values[i];
                    steps += (double)pending[i] * pending[i];
                }

                if (weights > 0 && steps > 0) ratio = (Quad)(Sqrt(weights) / Sqrt(steps));
            }

            for (int i = 0; i < Length; i++) values[i] -= LearningRate * ratio * pending[i];

            deferred = false;
            if (CycleEnds) Synchronize(values, 0);
        }

        private static Span<float> Floats(Span<Quad> values) => MemoryMarshal.Cast<Quad, float>(values);

        private static ReadOnlySpan<float> Floats(ReadOnlySpan<Quad> values) => MemoryMarshal.Cast<Quad, float>(values);

        /// <summary>
        /// target[i] += values[i]
        /// </summary>
        private static void Add(ReadOnlySpan<Quad> values, Span<Quad> target)
        {
            ReadOnlySpan<float> source = Floats(values);
            Span<float> sums = Floats(target);
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                for (; i <= source.Length - Vector<float>.Count; i += Vector<float>.Count)
                {
                    (new Vector<float>(sums.Slice(i)) + new Vector<float>(source.Slice(i))).CopyTo(sums.Slice(i));
                }
            }

            for (; i < source.Length; i++) sums[i] += source[i];
        }

        /// <summary>
        /// The whole vectors of a step; returns how many elements it did, the rest is left to <see cref="Calculate"/>.
        /// Every line is the expression of <see cref="Calculate"/> with the same order of operations
        /// </summary>
        private int VectorStep(Span<float> w, ReadOnlySpan<float> g, int start)
        {
            int width = Vector<float>.Count, length = w.Length - (w.Length % width);
            float rate = LearningRate, beta = Beta, beta1 = Beta1, beta2 = Beta2;
            float oneMinusBeta = 1 - Beta, oneMinusBeta1 = 1 - Beta1, oneMinusBeta2 = 1 - Beta2;
            Span<float> ms = m == null ? default : Floats(m.AsSpan(start, w.Length));
            Span<float> vs = v == null ? default : Floats(v.AsSpan(start, w.Length));
            var epsilon = new Vector<float>(Epsilon);

            switch (rule)
            {
                case OptimizerTypes.Normal:
                    for (int i = 0; i < length; i += width)
                    {
                        (new Vector<float>(w.Slice(i)) - (new Vector<float>(g.Slice(i)) * rate)).CopyTo(w.Slice(i));
                    }

                    return length;

                case OptimizerTypes.Momentum:
                    for (int i = 0; i < length; i += width)
                    {
                        Vector<float> velocity = (beta * new Vector<float>(vs.Slice(i))) + (rate * new Vector<float>(g.Slice(i)));
                        velocity.CopyTo(vs.Slice(i));
                        (new Vector<float>(w.Slice(i)) - velocity).CopyTo(w.Slice(i));
                    }

                    return length;

                case OptimizerTypes.Nesterov:
                    for (int i = 0; i < length; i += width)
                    {
                        var gradient = new Vector<float>(g.Slice(i));
                        Vector<float> velocity = (beta * new Vector<float>(vs.Slice(i))) + gradient;
                        velocity.CopyTo(vs.Slice(i));
                        (new Vector<float>(w.Slice(i)) - (rate * (gradient + (beta * velocity)))).CopyTo(w.Slice(i));
                    }

                    return length;

                case OptimizerTypes.RMSprop:
                    for (int i = 0; i < length; i += width)
                    {
                        var gradient = new Vector<float>(g.Slice(i));
                        Vector<float> average = (beta * new Vector<float>(vs.Slice(i))) + (oneMinusBeta * gradient * gradient);
                        average.CopyTo(vs.Slice(i));
                        (new Vector<float>(w.Slice(i)) - (rate * gradient / (Vector.SquareRoot(average) + epsilon))).CopyTo(w.Slice(i));
                    }

                    return length;

                case OptimizerTypes.Adam:
                case OptimizerTypes.Nadam:
                {
                    float correction1Value = correction1, correction2Value = correction2, next = nextCorrection1;
                    bool nadam = Type == OptimizerTypes.Nadam;
                    for (int i = 0; i < length; i += width)
                    {
                        var gradient = new Vector<float>(g.Slice(i));
                        Vector<float> first = (beta1 * new Vector<float>(ms.Slice(i))) + (oneMinusBeta1 * gradient);
                        Vector<float> second = (beta2 * new Vector<float>(vs.Slice(i))) + (oneMinusBeta2 * gradient * gradient);
                        first.CopyTo(ms.Slice(i));
                        second.CopyTo(vs.Slice(i));

                        Vector<float> mHat = nadam
                            ? (beta1 * first / next) + (oneMinusBeta1 * gradient / correction1Value)
                            : first / correction1Value;
                        Vector<float> vHatValue = second / correction2Value;
                        (new Vector<float>(w.Slice(i)) - (rate * mHat / (Vector.SquareRoot(vHatValue) + epsilon))).CopyTo(w.Slice(i));
                    }

                    return length;
                }

                default:
                    return 0;
            }
        }

        /// <summary>
        /// New value of element <paramref name="index"/>, with the weight decay; call <see cref="Advance"/> once all
        /// elements of the step are done
        /// </summary>
        public Quad Calculate(int index, Quad gradient, Quad weight)
        {
            if (Frozen) return weight;
            if (collected != null)
            {
                collected[index] += gradient;
                received = true;
                return weight;
            }

            if (CycleStarts) (slow ??= new Quad[Length])[index] = weight;
            if (rule == OptimizerTypes.Lamb)
            {
                // the trust ratio needs every value, so Advance applies the step to the tensor
                pending ??= new Quad[Length];
                pending[index] = LambDirection(index, gradient, weight);
                deferred = true;
                return weight;
            }

            Quad updated = Rule(index, gradient, Decay(weight));
            if (!CycleEnds) return updated;

            slow[index] = LookaheadInterpolation(slow[index], updated, LookaheadAlpha);
            return slow[index];
        }

        /// <summary>
        /// The update of the optimizer type alone, without the weight decay
        /// </summary>
        private Quad Rule(int index, Quad gradient, Quad weight)
        {
            switch (rule)
            {
                case OptimizerTypes.Normal:
                    return weight - (gradient * LearningRate);

                case OptimizerTypes.Momentum:
                    v[index] = (Beta * v[index]) + (LearningRate * gradient);
                    return weight - v[index];

                case OptimizerTypes.Nesterov:
                    v[index] = (Beta * v[index]) + gradient;
                    return weight - (LearningRate * (gradient + (Beta * v[index])));

                case OptimizerTypes.RMSprop:
                    v[index] = (Beta * v[index]) + ((1 - Beta) * gradient * gradient);
                    return weight - (LearningRate * gradient / ((Quad)Sqrt(v[index]) + Epsilon));

                case OptimizerTypes.Adam:
                {
                    m[index] = (Beta1 * m[index]) + ((1 - Beta1) * gradient);
                    v[index] = (Beta2 * v[index]) + ((1 - Beta2) * gradient * gradient);
                    Quad mHat = m[index] / correction1;
                    Quad vHatValue = v[index] / correction2;
                    return weight - (LearningRate * mHat / ((Quad)Sqrt(vHatValue) + Epsilon));
                }

                case OptimizerTypes.AdaMax:
                {
                    m[index] = (Beta1 * m[index]) + ((1 - Beta1) * gradient);
                    Quad mHat = m[index] / correction1;
                    v[index] = Max(Beta2 * v[index], Abs(gradient));
                    return weight - (LearningRate * mHat / (v[index] + Epsilon));
                }

                case OptimizerTypes.Nadam:
                {
                    m[index] = (Beta1 * m[index]) + ((1 - Beta1) * gradient);
                    v[index] = (Beta2 * v[index]) + ((1 - Beta2) * gradient * gradient);
                    Quad mHat = (Beta1 * m[index] / nextCorrection1) + ((1 - Beta1) * gradient / correction1);
                    Quad vHatValue = v[index] / correction2;
                    return weight - (LearningRate * mHat / ((Quad)Sqrt(vHatValue) + Epsilon));
                }

                case OptimizerTypes.AmsGrad:
                {
                    m[index] = (Beta1 * m[index]) + ((1 - Beta1) * gradient);
                    v[index] = (Beta2 * v[index]) + ((1 - Beta2) * gradient * gradient);
                    vHat[index] = Max(v[index], vHat[index]);
                    Quad mCorrected = m[index] / correction1;
                    Quad vCorrected = vHat[index] / correction2;
                    return weight - (LearningRate * mCorrected / ((Quad)Sqrt(vCorrected) + Epsilon));
                }

                case OptimizerTypes.Adagrad:
                    v[index] += gradient * gradient;
                    return weight - (LearningRate * gradient / ((Quad)Sqrt(v[index]) + Adagrad.Epsilon));

                case OptimizerTypes.Adadelta:
                {
                    m[index] = (Adadelta.Rho * m[index]) + ((1 - Adadelta.Rho) * gradient * gradient);
                    Quad delta = (Quad)Sqrt(v[index] + Adadelta.Epsilon) / (Quad)Sqrt(m[index] + Adadelta.Epsilon) * gradient;
                    v[index] = (Adadelta.Rho * v[index]) + ((1 - Adadelta.Rho) * delta * delta);
                    return weight - (LearningRate * delta);
                }

                case OptimizerTypes.Lion:
                {
                    Quad direction = Lion.Sign((Lion.Beta1 * m[index]) + ((1 - Lion.Beta1) * gradient));
                    m[index] = (Lion.Beta2 * m[index]) + ((1 - Lion.Beta2) * gradient);
                    return weight - (LearningRate * direction);
                }

                default:
                    throw new InvalidOperationException($"Unknown optimizer {Type}");
            }
        }

        /// <summary>
        /// Ends a step: a LAMB step given in pieces is applied to the tensor, the bias corrections of Adam, AdaMax, Nadam,
        /// AMSGrad and LAMB move on, and so does the Lookahead cycle
        /// </summary>
        public void Advance()
        {
            if (collected != null || Frozen) return;

            if (deferred)
            {
                if (master != null) ApplyLamb(master);
                else if (quantizable != null) ApplyLamb(quantizable().Slice(0, Length));
                else throw new InvalidOperationException("LAMB needs the whole tensor to apply a step given in pieces");
            }

            lookaheadPosition = CycleEnds ? 0 : CyclePosition + 1;
            if (LookaheadSteps == 0) lookaheadPosition = 0;
            t++;
            Prepare();
            if (master != null) Round();
        }

        /// <summary>
        /// Whether the rule counts its steps for a bias correction
        /// </summary>
        private bool HasStep => rule is OptimizerTypes.Adam or OptimizerTypes.AdaMax or OptimizerTypes.Nadam or OptimizerTypes.AmsGrad or OptimizerTypes.Lamb;

        /// <summary>
        /// Whether a Lookahead cycle is under way, whose slow values a checkpoint must keep
        /// </summary>
        private bool InCycle => CyclePosition > 0 && slow != null;

        private Quad[][] StateArrays => new[] { m, v, vHat }.Where(x => x != null).ToArray();

        public OptimizerState SaveState()
        {
            if (collected != null) throw new InvalidOperationException("A collector keeps no state");
            if (StatePerValue == 0 && !HasStep && master == null && !InCycle) return null;

            var values = new float[StatePerValue * Length];
            int offset = 0;
            foreach (Quad[] array in StateArrays)
            {
                for (int i = 0; i < Length; i++) values[offset + i] = array[i];
                offset += Length;
            }

            return new OptimizerState
            {
                Step = HasStep ? t : null,
                Values = values,
                Quantization = quantization,
                Master = master == null ? null : MemoryMarshal.Cast<Quad, float>(master.AsSpan()).ToArray(),
                LookaheadPosition = InCycle ? CyclePosition : null,
                Slow = InCycle ? MemoryMarshal.Cast<Quad, float>(slow.AsSpan()).ToArray() : null
            };
        }

        public void RestoreState(OptimizerState state)
        {
            if (collected != null) throw new InvalidOperationException("A collector keeps no state");
            float[] values = OptimizerState.Checked(state, StatePerValue * Length, HasStep);
            int offset = 0;
            foreach (Quad[] array in StateArrays)
            {
                for (int i = 0; i < Length; i++) array[i] = values[offset + i];
                offset += Length;
            }

            RestoreStep(state);
            RestoreMaster(state.Quantization, state.Master);

            lookaheadPosition = OptimizerState.CheckedLookahead(state, Length);
            if (lookaheadPosition > 0) slow = state.Slow.Select(x => (Quad)x).ToArray();
        }

        /// <summary>
        /// The full-precision master copies of quantization-aware training, or null
        /// </summary>
        internal float[] MasterValues => master == null ? null : MemoryMarshal.Cast<Quad, float>(master.AsSpan()).ToArray();

        /// <summary>
        /// Continues quantization-aware training from saved master copies: the values become them rounded to
        /// <paramref name="format"/>. With <see cref="QuantizationFormat.None"/> and no master copies nothing changes
        /// </summary>
        internal void RestoreMaster(QuantizationFormat format, float[] values)
        {
            if (format == QuantizationFormat.None && values == null) return;
            if (!Enum.IsDefined(format) || format == QuantizationFormat.None || values == null)
                throw new System.IO.InvalidDataException("Master weights need a quantization format and the other way round");
            if (!CanQuantize) throw new System.IO.InvalidDataException("The file holds master weights for values that are not quantized");
            if (values.Length != Length) throw new System.IO.InvalidDataException($"Expected {Length} master weights but found {values.Length}");
            if (Array.Exists(values, x => !float.IsFinite(x))) throw new System.IO.InvalidDataException("Invalid master weight");

            master = values.Select(x => (Quad)x).ToArray();
            quantization = format;
            Round();
        }

        /// <summary>
        /// The state of value <paramref name="index"/> alone, as the optimizer of one value keeps it
        /// </summary>
        public OptimizerState StateAt(int index)
        {
            if (StatePerValue == 0 && !HasStep && !InCycle) return null;
            return new OptimizerState
            {
                Step = HasStep ? t : null,
                Values = StateArrays.Select(x => (float)x[index]).ToArray(),
                LookaheadPosition = InCycle ? CyclePosition : null,
                Slow = InCycle ? new[] { (float)slow[index] } : null
            };
        }

        /// <summary>
        /// Restores value <paramref name="index"/> from the state of the optimizer of one value; the step is shared
        /// </summary>
        public void RestoreAt(int index, OptimizerState state)
        {
            float[] values = OptimizerState.Checked(state, StatePerValue, HasStep);
            Quad[][] arrays = StateArrays;
            for (int k = 0; k < arrays.Length; k++) arrays[k][index] = values[k];
            RestoreStep(state);

            lookaheadPosition = OptimizerState.CheckedLookahead(state, 1);
            if (lookaheadPosition > 0) (slow ??= new Quad[Length])[index] = state.Slow[0];
        }

        private void RestoreStep(OptimizerState state)
        {
            if (!state.Step.HasValue) return;

            t = state.Step.Value;
            Prepare();
        }

        private void Prepare()
        {
            correction1 = 1 - (Quad)Pow(Beta1, t);
            correction2 = 1 - (Quad)Pow(Beta2, t);
            nextCorrection1 = 1 - (Quad)Pow(Beta1, t + 1);
        }
    }
}
