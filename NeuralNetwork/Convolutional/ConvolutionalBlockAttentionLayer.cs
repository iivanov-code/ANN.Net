using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;
using ANN.Net.Transformers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Convolutional block attention module (CBAM). Channel attention: the average and the maximum of every channel go
    /// through a shared perceptron (W1, b1, ReLU, W2, b2), the two results are added, and their sigmoid scales the
    /// channels. Spatial attention: the average and the maximum over the channels of every position form a two-channel
    /// map, <see cref="Spatial"/> (one filter, sigmoid) turns it into one scale per position
    /// </summary>
    [Serializable]
    internal sealed class ConvolutionalBlockAttentionLayer : IConvolutionalLayer
    {
        private Quad[] lastInput, channelScaled, spatialScales;
        private double[] channelScales;
        private double[][] hiddenSums;
        private double[][] pooled;
        private int[] channelMaxima, positionMaxima;

        public ConvolutionalBlockAttentionLayer(Shape shape, int hidden, int kernelSize, OptimizerTypes optimizerType, WeightInitType initializationType,
                                                ICollection<LearningRateOptimizer> optimizers)
        {
            if (hidden < 1) throw new ArgumentOutOfRangeException(nameof(hidden), hidden, "Must be at least 1");
            if (kernelSize < 1 || kernelSize % 2 == 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), kernelSize, "Must be odd and positive");

            InputShape = shape;
            OutputShape = shape;
            KernelSize = kernelSize;
            int channels = shape.Channels;
            Weights1 = new Parameters(hidden * channels, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, channels, hidden),
                                      quantizationChannels: hidden, quantizationStride: channels);
            Biases1 = new Parameters(hidden, optimizerType, optimizers, () => 0);
            Weights2 = new Parameters(channels * hidden, optimizerType, optimizers, () => TransformerUtils.InitialWeight(initializationType, hidden, channels),
                                      quantizationChannels: channels, quantizationStride: hidden);
            Biases2 = new Parameters(channels, optimizerType, optimizers, () => 0);

            // a kernel of 1 along axes one value long, where the others would only ever meet padding
            var kernel = new Triple(shape.Depth > 1 ? kernelSize : 1, shape.Height > 1 ? kernelSize : 1, shape.Width > 1 ? kernelSize : 1);
            var padding = new Triple(kernel.Depth / 2, kernel.Height / 2, kernel.Width / 2);
            Spatial = new ConvolutionLayer(new Shape(2, shape.Depth, shape.Height, shape.Width), 1, kernel, 1, padding, 1, 1, shape.Depth != 1,
                                           ActivationTypes.Sigmoid, optimizerType, initializationType, optimizers);
        }

        private ConvolutionalBlockAttentionLayer(ConvolutionalBlockAttentionLayer master, ReplicaContext context)
        {
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            KernelSize = master.KernelSize;
            Weights1 = new Parameters(master.Weights1, context);
            Biases1 = new Parameters(master.Biases1, context);
            Weights2 = new Parameters(master.Weights2, context);
            Biases2 = new Parameters(master.Biases2, context);
            Spatial = (ConvolutionLayer)master.Spatial.Replicate(context);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new ConvolutionalBlockAttentionLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int KernelSize { get; }

        public int HiddenChannels => Biases1.Values.Length;

        /// <summary>
        /// Channels to hidden neurons, in hidden neuron, channel order (as the weights of a 1x1 convolution)
        /// </summary>
        public Parameters Weights1 { get; }

        public Parameters Biases1 { get; }

        /// <summary>
        /// Hidden neurons to channels, in channel, hidden neuron order
        /// </summary>
        public Parameters Weights2 { get; }

        /// <summary>
        /// Added once for the average and once for the maximum, as two perceptrons with biases give it
        /// </summary>
        public Parameters Biases2 { get; }

        /// <summary>
        /// The convolution of the average and the maximum over the channels, with its sigmoid
        /// </summary>
        public ConvolutionLayer Spatial { get; }

        public Quad[] Propagate(Quad[] input)
        {
            lastInput = input;
            int channels = InputShape.Channels, positions = InputShape.Positions, hidden = HiddenChannels;

            // channel attention
            pooled = new[] { new double[channels], new double[channels] };
            channelMaxima = new int[channels];
            for (int c = 0; c < channels; c++)
            {
                double sum = 0;
                int best = c * positions;
                for (int i = c * positions; i < (c + 1) * positions; i++)
                {
                    sum += (float)input[i];
                    if (input[i] > input[best]) best = i;
                }

                pooled[0][c] = sum / positions;
                pooled[1][c] = (float)input[best];
                channelMaxima[c] = best;
            }

            hiddenSums = new double[2][];
            var logits = new double[channels];
            for (int b = 0; b < 2; b++)
            {
                hiddenSums[b] = new double[hidden];
                for (int j = 0; j < hidden; j++)
                {
                    double sum = (float)Biases1.Values[j];
                    for (int c = 0; c < channels; c++) sum += (float)Weights1.Values[(j * channels) + c] * pooled[b][c];
                    hiddenSums[b][j] = sum;
                }

                for (int c = 0; c < channels; c++)
                {
                    double sum = (float)Biases2.Values[c];
                    for (int j = 0; j < hidden; j++) sum += (float)Weights2.Values[(c * hidden) + j] * Math.Max(0, hiddenSums[b][j]);
                    logits[c] += sum;
                }
            }

            channelScales = new double[channels];
            channelScaled = new Quad[input.Length];
            for (int c = 0; c < channels; c++)
            {
                channelScales[c] = 1 / (1 + Math.Exp(-logits[c]));
                for (int i = c * positions; i < (c + 1) * positions; i++) channelScaled[i] = (Quad)((float)input[i] * channelScales[c]);
            }

            // spatial attention
            var map = new Quad[2 * positions];
            positionMaxima = new int[positions];
            for (int p = 0; p < positions; p++)
            {
                double sum = 0;
                int best = p;
                for (int c = 0; c < channels; c++)
                {
                    int i = (c * positions) + p;
                    sum += (float)channelScaled[i];
                    if (channelScaled[i] > channelScaled[best]) best = i;
                }

                map[p] = (Quad)(sum / channels);
                map[positions + p] = channelScaled[best];
                positionMaxima[p] = best;
            }

            spatialScales = Spatial.Propagate(map);
            var output = new Quad[input.Length];
            for (int i = 0; i < output.Length; i++) output[i] = channelScaled[i] * spatialScales[i % positions];
            return output;
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            if (lastInput == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");

            int channels = InputShape.Channels, positions = InputShape.Positions, hidden = HiddenChannels;

            // spatial attention
            var scaledGradient = new double[lastInput.Length];
            var spatialGradient = new Quad[positions];
            for (int i = 0; i < scaledGradient.Length; i++)
            {
                int p = i % positions;
                scaledGradient[i] = (float)outputGradient[i] * (float)spatialScales[p];
                spatialGradient[p] += outputGradient[i] * channelScaled[i];
            }

            Quad[] mapGradient = Spatial.Backpropagate(spatialGradient);
            for (int p = 0; p < positions; p++)
            {
                double share = (float)mapGradient[p] / channels;
                for (int c = 0; c < channels; c++) scaledGradient[(c * positions) + p] += share;
                scaledGradient[positionMaxima[p]] += (float)mapGradient[positions + p];
            }

            // channel attention
            var inputGradient = new double[lastInput.Length];
            var logitGradients = new double[channels];
            for (int c = 0; c < channels; c++)
            {
                double sum = 0;
                for (int i = c * positions; i < (c + 1) * positions; i++)
                {
                    sum += scaledGradient[i] * (float)lastInput[i];
                    inputGradient[i] = scaledGradient[i] * channelScales[c];
                }

                logitGradients[c] = sum * channelScales[c] * (1 - channelScales[c]);
            }

            var weights1Gradients = new double[Weights1.Values.Length];
            var biases1Gradients = new double[hidden];
            var weights2Gradients = new double[Weights2.Values.Length];
            for (int b = 0; b < 2; b++)
            {
                var pooledGradient = new double[channels];
                for (int j = 0; j < hidden; j++)
                {
                    double activated = Math.Max(0, hiddenSums[b][j]), gradient = 0;
                    for (int c = 0; c < channels; c++)
                    {
                        weights2Gradients[(c * hidden) + j] += logitGradients[c] * activated;
                        gradient += logitGradients[c] * (float)Weights2.Values[(c * hidden) + j];
                    }

                    if (hiddenSums[b][j] <= 0) continue;

                    biases1Gradients[j] += gradient;
                    for (int c = 0; c < channels; c++)
                    {
                        weights1Gradients[(j * channels) + c] += gradient * pooled[b][c];
                        pooledGradient[c] += gradient * (float)Weights1.Values[(j * channels) + c];
                    }
                }

                for (int c = 0; c < channels; c++)
                {
                    if (b == 0)
                    {
                        double share = pooledGradient[c] / positions;
                        for (int i = c * positions; i < (c + 1) * positions; i++) inputGradient[i] += share;
                    }
                    else
                    {
                        inputGradient[channelMaxima[c]] += pooledGradient[c];
                    }
                }
            }

            Weights1.Update(Array.ConvertAll(weights1Gradients, x => (Quad)x));
            Biases1.Update(Array.ConvertAll(biases1Gradients, x => (Quad)x));
            Weights2.Update(Array.ConvertAll(weights2Gradients, x => (Quad)x));
            Biases2.Update(Array.ConvertAll(logitGradients, x => (Quad)(2 * x)));
            return Array.ConvertAll(inputGradient, x => (Quad)x);
        }
    }
}
