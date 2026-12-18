using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Basic residual block of ResNet-18/34: activation(main(x) + shortcut(x)) with
    /// main = conv 3x3 (stride) → batch norm → activation → conv 3x3 → batch norm, and shortcut = conv 1x1 (stride) →
    /// batch norm when the stride or the channels change, otherwise the input itself. The 3-D block has 3x3x3 and 1x1x1
    /// convolutions with a stride per axis. With a squeeze-and-excitation reduction the main branch ends with a
    /// <see cref="SqueezeExcitationLayer"/>
    /// </summary>
    [Serializable]
    internal sealed class ResidualBlockLayer : IConvolutionalLayer
    {
        private const float Momentum = 0.1f;
        private const float Epsilon = 1e-5f;

        private readonly Activation activation;

        public ResidualBlockLayer(Shape inputShape, int filters, int stride, ActivationTypes activationType, NetworkMode mode,
                                  OptimizerTypes optimizerType, WeightInitType initializationType, ICollection<LearningRateOptimizer> optimizers,
                                  int squeezeExcitationReduction = 0)
            : this(inputShape, filters, new Triple(1, stride, stride), false, activationType, mode, optimizerType, initializationType, optimizers, squeezeExcitationReduction)
        {
        }

        /// <param name="threeDimensional">Whether the block is what <c>ResidualBlock3DSettings</c> builds; a 2-D block
        /// needs an input one frame deep and a stride without depth</param>
        public ResidualBlockLayer(Shape inputShape, int filters, Triple stride, bool threeDimensional, ActivationTypes activationType, NetworkMode mode,
                                  OptimizerTypes optimizerType, WeightInitType initializationType, ICollection<LearningRateOptimizer> optimizers,
                                  int squeezeExcitationReduction = 0)
        {
            if (filters < 1) throw new ArgumentOutOfRangeException(nameof(filters), filters, "Must be at least 1");
            if (squeezeExcitationReduction < 0)
                throw new ArgumentOutOfRangeException(nameof(squeezeExcitationReduction), squeezeExcitationReduction, "Must not be negative");
            if (!threeDimensional && inputShape.Depth != 1)
                throw new ArgumentException($"Residual blocks are 2-D and need an input one frame deep, not the {inputShape} volume; use ResidualBlock3DSettings for volumes", nameof(inputShape));

            Triple kernel = threeDimensional ? 3 : new Triple(1, 3, 3), padding = threeDimensional ? 1 : new Triple(0, 1, 1);
            var first = new ConvolutionLayer(inputShape, filters, kernel, stride, padding, 1, 1, threeDimensional, ActivationTypes.Identity, optimizerType, initializationType,
                                             optimizers, useBias: false);
            var firstNormalization = new BatchNormalizationLayer(first.OutputShape, activationType, Momentum, Epsilon, mode, optimizerType, optimizers);
            var second = new ConvolutionLayer(first.OutputShape, filters, kernel, 1, padding, 1, 1, threeDimensional, ActivationTypes.Identity, optimizerType, initializationType,
                                              optimizers, useBias: false);
            var secondNormalization = new BatchNormalizationLayer(second.OutputShape, ActivationTypes.Identity, Momentum, Epsilon, mode, optimizerType, optimizers);
            var main = new List<IConvolutionalLayer> { first, firstNormalization, second, secondNormalization };
            if (squeezeExcitationReduction > 0)
            {
                int hidden = SqueezeExcitationLayer.Hidden(filters, squeezeExcitationReduction, 0);
                main.Add(new SqueezeExcitationLayer(secondNormalization.OutputShape, hidden, ActivationTypes.RELU, optimizerType, initializationType, optimizers));
            }

            Main = main;

            if (!stride.All(x => x == 1) || inputShape.Channels != filters)
            {
                var projection = new ConvolutionLayer(inputShape, filters, 1, stride, 0, 1, 1, threeDimensional, ActivationTypes.Identity, optimizerType, initializationType,
                                                      optimizers, useBias: false);
                Shortcut = new IConvolutionalLayer[] { projection, new BatchNormalizationLayer(projection.OutputShape, ActivationTypes.Identity, Momentum, Epsilon, mode, optimizerType, optimizers) };
            }
            else
            {
                Shortcut = Array.Empty<IConvolutionalLayer>();
            }

            InputShape = inputShape;
            OutputShape = secondNormalization.OutputShape;
            Filters = filters;
            Strides = stride;
            IsThreeDimensional = threeDimensional;
            SqueezeExcitationReduction = squeezeExcitationReduction;
            activation = new Activation(activationType);

            Shape shortcutShape = Shortcut.Count > 0 ? Shortcut[^1].OutputShape : inputShape;
            if (shortcutShape != OutputShape)
                throw new ArgumentException($"The shortcut gives {shortcutShape} but the block gives {OutputShape}");
        }

        private ResidualBlockLayer(ResidualBlockLayer master, ReplicaContext context)
        {
            Main = master.Main.Select((x, i) => context.Named($"main.{i}", () => x.Replicate(context))).ToArray();
            Shortcut = master.Shortcut.Select((x, i) => context.Named($"shortcut.{i}", () => x.Replicate(context))).ToArray();
            InputShape = master.InputShape;
            OutputShape = master.OutputShape;
            Filters = master.Filters;
            Strides = master.Strides;
            IsThreeDimensional = master.IsThreeDimensional;
            SqueezeExcitationReduction = master.SqueezeExcitationReduction;
            activation = new Activation(master.ActivationType);
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new ResidualBlockLayer(this, context);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public int Filters { get; }

        /// <summary>
        /// Stride of the rows (and columns) of a 2-D block
        /// </summary>
        public int Stride => Strides.Height;

        /// <summary>
        /// Stride per axis; the depth stride of a 2-D block is 1
        /// </summary>
        public Triple Strides { get; }

        /// <summary>
        /// Whether the block is what <c>ResidualBlock3DSettings</c> builds
        /// </summary>
        public bool IsThreeDimensional { get; }

        /// <summary>
        /// Reduction of the squeeze-and-excitation layer at the end of <see cref="Main"/>; 0 without one
        /// </summary>
        public int SqueezeExcitationReduction { get; }

        public ActivationTypes ActivationType => activation.Type;

        public IReadOnlyList<IConvolutionalLayer> Main { get; }

        /// <summary>
        /// Projection of the input; empty when the input is added unchanged
        /// </summary>
        public IReadOnlyList<IConvolutionalLayer> Shortcut { get; }

        public Quad[] Propagate(Quad[] input)
        {
            Quad[] main = Main.Aggregate(input, (value, layer) => layer.Propagate(value));
            Quad[] shortcut = Shortcut.Aggregate(input, (value, layer) => layer.Propagate(value));

            var sum = new Quad[main.Length];
            for (int i = 0; i < sum.Length; i++) sum[i] = main[i] + shortcut[i];
            return activation.Apply(sum);
        }

        public Quad[] Backpropagate(Quad[] outputGradient)
        {
            Quad[] gradient = activation.Backpropagate(outputGradient);
            Quad[] main = Main.Reverse().Aggregate(gradient, (value, layer) => layer.Backpropagate(value));
            Quad[] shortcut = Shortcut.Reverse().Aggregate(gradient, (value, layer) => layer.Backpropagate(value));

            var inputGradient = new Quad[main.Length];
            for (int i = 0; i < inputGradient.Length; i++) inputGradient[i] = main[i] + shortcut[i];
            return inputGradient;
        }
    }
}
