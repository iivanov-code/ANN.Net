using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net
{
    /// <summary>
    /// Quantization-aware training: the network computes with its weights rounded to 16-bit floats, bfloat16 or 8-bit
    /// integers, so it learns weights that keep working in that format, while every step changes 32-bit master copies
    /// that the optimizers keep. The gradients at the rounded weights are applied to the master copies unchanged (the
    /// straight-through estimator), so steps smaller than the rounding still add up.
    /// <para>
    /// Weight matrices and filters are rounded; biases, normalization gains and offsets stay in full precision. Int8
    /// uses one scale per neuron or filter, the scheme of compact networks, so a network trained this way computes the
    /// same with <c>NetworkCompactor.Compact(network, new CompactOptions { Precision = WeightPrecision.Int8 })</c>. It
    /// works for the networks whose optimizers hold whole tensors: matrix, convolutional, transformer, encoder-decoder,
    /// recurrent and graph neural networks, and Word2Vec. A saved network holds the rounded weights it computes with;
    /// saved with <c>SaveOptions.OptimizerState</c>, the file also holds the format and the master copies, so the loaded
    /// network goes on training exactly as if it had not stopped. Saved without, training continues from the rounded
    /// weights once enabled again
    /// </para>
    /// </summary>
    public static class QuantizationAwareTraining
    {
        /// <summary>
        /// Rounds the weights of the optimizers to <paramref name="format"/> and keeps them so for every following step,
        /// for example <c>QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8)</c>. Enabling it
        /// again with another format keeps the same master copies. Returns the number of weight tensors it rounds
        /// </summary>
        public static int Enable(IEnumerable<LearningRateOptimizer> optimizers, QuantizationFormat format)
        {
            ArgumentNullException.ThrowIfNull(optimizers);
            if (format == QuantizationFormat.None || !Enum.IsDefined(format))
                throw new ArgumentOutOfRangeException(nameof(format), format, "Choose Half, BFloat16 or Int8; Disable ends quantization-aware training");

            List<ArrayOptimizer> tensors = Quantizable(optimizers);
            if (tensors.Count == 0)
                throw new NotSupportedException("None of these optimizers trains a weight tensor; neuron-graph networks can be converted with NetworkFactory.ToMatrix first");

            foreach (ArrayOptimizer tensor in tensors) tensor.Quantize(format);
            return tensors.Count;
        }

        /// <summary>
        /// Ends quantization-aware training. The weights stay rounded, as the network learned to use them, unless
        /// <paramref name="keepQuantized"/> is false, which restores the 32-bit master copies
        /// </summary>
        public static void Disable(IEnumerable<LearningRateOptimizer> optimizers, bool keepQuantized = true)
        {
            ArgumentNullException.ThrowIfNull(optimizers);
            foreach (ArrayOptimizer tensor in Quantizable(optimizers)) tensor.StopQuantizing(keepQuantized);
        }

        /// <summary>
        /// The format the weights of the optimizers are rounded to, or <see cref="QuantizationFormat.None"/>
        /// </summary>
        public static QuantizationFormat FormatOf(IEnumerable<LearningRateOptimizer> optimizers)
        {
            ArgumentNullException.ThrowIfNull(optimizers);
            return Quantizable(optimizers).Select(x => x.Quantization).FirstOrDefault(x => x != QuantizationFormat.None);
        }

        private static List<ArrayOptimizer> Quantizable(IEnumerable<LearningRateOptimizer> optimizers) =>
            optimizers.OfType<ArrayOptimizer>().Where(x => x.CanQuantize && !x.IsCollector).ToList();
    }
}
