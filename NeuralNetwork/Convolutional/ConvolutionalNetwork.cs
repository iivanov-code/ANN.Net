using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Transformers;
using ANN.Net.Utils;
using ANN.Net.Optimizers;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Convolutional network: 2-D and 3-D convolution, pooling, transposed convolution and upsampling layers and dense
    /// layers, usually followed by a dense output layer; layers may save their outputs for skip merges deeper in the
    /// network (<see cref="SkipPlan"/>, <see cref="SkipMergeLayer"/>). Like the
    /// transformer it works on whole arrays, and every weight and bias array has an optimizer that is applied as soon as its
    /// gradient is known
    /// </summary>
    [Serializable]
    internal sealed partial class ConvolutionalNetwork : ANNetwork, IConvolutionalNetwork
    {
        private const double LOG_EPSILON = 1e-7;

        private readonly NetworkMode mode = new NetworkMode();

        public ConvolutionalNetwork(ConvolutionalNetworkSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            if (settings.InputChannels < 1 || settings.InputHeight < 1 || settings.InputWidth < 1)
                throw new ArgumentException("The input needs at least one channel, row and column", nameof(settings));
            if (settings.InputDepth < 1)
                throw new ArgumentException($"The input needs at least one frame, not InputDepth {settings.InputDepth} (1 for images)", nameof(settings));
            if (settings.OutputDimension < 0)
                throw new ArgumentException("The output dimension must not be negative", nameof(settings));

            Settings = settings;
            Optimizers = new List<LearningRateOptimizer>();
            using IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);

            var shape = new Shape(settings.InputChannels, settings.InputDepth, settings.InputHeight, settings.InputWidth);
            bool dense = false;
            var layers = new List<IConvolutionalLayer>();
            var skips = new SkipPlan.Builder();
            skips.Save(settings.SaveInputAs, shape, null, nameof(settings));

            foreach (ConvolutionalLayerSettings layerSettings in settings.Layers ?? Enumerable.Empty<ConvolutionalLayerSettings>())
            {
                IConvolutionalLayer layer;
                switch (layerSettings)
                {
                    case SkipMergeSettings merge:
                        (int slot, Shape saved) = skips.Find(merge.From, nameof(settings));
                        layer = new SkipMergeLayer(shape, saved, slot, merge.From, merge is ConcatenateSkipSettings, merge is ConcatenateSkipSettings { SkipFirst: true },
                                                   merge.Alignment, merge.FirstChannel, merge.Channels, merge.ActivationType);
                        break;

                    case ConvolutionLayerSettings convolution:
                        if (dense) throw new ArgumentException("Convolution layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new ConvolutionLayer(shape, convolution.Filters, convolution.KernelHeight, convolution.KernelWidth, convolution.Stride,
                                                     convolution.Padding, convolution.ActivationType, settings.OptimizerType, settings.InitializationType, Optimizers,
                                                     convolution.UseBias, convolution.Dilation, convolution.Groups);
                        break;

                    case Convolution1DLayerSettings convolution:
                        if (dense) throw new ArgumentException("Convolution layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        RequireOneRow(shape, settings);
                        layer = new ConvolutionLayer(shape, convolution.Filters, 1, convolution.KernelSize, new Pair(1, convolution.Stride),
                                                     new Pair(0, convolution.Padding), convolution.ActivationType, settings.OptimizerType, settings.InitializationType,
                                                     Optimizers, convolution.UseBias, new Pair(1, convolution.Dilation), convolution.Groups);
                        break;

                    case Pooling1DLayerSettings pooling:
                        if (dense) throw new ArgumentException("Pooling layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        RequireOneRow(shape, settings);
                        layer = new PoolingLayer(shape, pooling.Type, new Pair(1, pooling.Size), new Pair(1, pooling.Stride == 0 ? pooling.Size : pooling.Stride),
                                                 new Pair(0, pooling.Padding));
                        break;

                    case UpsamplingLayerSettings upsampling:
                        if (dense) throw new ArgumentException("Upsampling layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new UpsamplingLayer(shape, new Pair(upsampling.ScaleHeight, upsampling.ScaleWidth), upsampling.Mode);
                        break;

                    case PoolingLayerSettings pooling:
                        if (dense) throw new ArgumentException("Pooling layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new PoolingLayer(shape, pooling.Type, pooling.Size, pooling.Stride == 0 ? pooling.Size : pooling.Stride, pooling.Padding);
                        break;

                    case BatchNormalizationLayerSettings normalization:
                        if (dense) throw new ArgumentException("Batch normalization layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new BatchNormalizationLayer(shape, normalization.ActivationType, normalization.Momentum, normalization.Epsilon, mode,
                                                            settings.OptimizerType, Optimizers);
                        break;

                    case GlobalAveragePoolingLayerSettings:
                        if (dense) throw new ArgumentException("Global average pooling must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new GlobalAveragePoolingLayer(shape);
                        break;

                    case ResidualBlockSettings residual:
                        if (dense) throw new ArgumentException("Residual blocks must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new ResidualBlockLayer(shape, residual.Filters, residual.Stride, residual.ActivationType, mode,
                                                       settings.OptimizerType, settings.InitializationType, Optimizers, residual.SqueezeExcitationReduction);
                        break;

                    case ConvolutionalLayerSettings block when TryBuildBlock(block, shape, settings, dense, out IConvolutionalLayer built):
                        layer = built;
                        break;

                    case TransposedConvolutionLayerSettings transposed:
                        if (dense) throw new ArgumentException("Transposed convolutions after a dense layer need a reshape layer first", nameof(settings));
                        layer = new TransposedConvolutionLayer(shape, transposed.Filters, transposed.KernelHeight, transposed.KernelWidth, transposed.Stride,
                                                               transposed.Padding, transposed.OutputPadding, transposed.ActivationType, settings.OptimizerType,
                                                               settings.InitializationType, Optimizers, transposed.UseBias);
                        break;

                    case Convolution3DLayerSettings convolution:
                        if (dense) throw new ArgumentException("Convolution layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new ConvolutionLayer(shape, convolution.Filters, new Triple(convolution.KernelDepth, convolution.KernelHeight, convolution.KernelWidth),
                                                     new Triple(convolution.StrideDepth, convolution.StrideHeight, convolution.StrideWidth),
                                                     new Triple(convolution.PaddingDepth, convolution.PaddingHeight, convolution.PaddingWidth),
                                                     new Triple(convolution.DilationDepth, convolution.DilationHeight, convolution.DilationWidth), convolution.Groups, true,
                                                     convolution.ActivationType, settings.OptimizerType, settings.InitializationType, Optimizers, convolution.UseBias);
                        break;

                    case Pooling3DLayerSettings pooling:
                        if (dense) throw new ArgumentException("Pooling layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new PoolingLayer(shape, pooling.Type, new Triple(pooling.SizeDepth, pooling.SizeHeight, pooling.SizeWidth),
                                                 new Triple(pooling.StrideDepth == 0 ? pooling.SizeDepth : pooling.StrideDepth,
                                                            pooling.StrideHeight == 0 ? pooling.SizeHeight : pooling.StrideHeight,
                                                            pooling.StrideWidth == 0 ? pooling.SizeWidth : pooling.StrideWidth),
                                                 new Triple(pooling.PaddingDepth, pooling.PaddingHeight, pooling.PaddingWidth), true);
                        break;

                    case TransposedConvolution3DLayerSettings transposed:
                        if (dense) throw new ArgumentException("Transposed convolutions after a dense layer need a reshape layer first", nameof(settings));
                        layer = new TransposedConvolutionLayer(shape, transposed.Filters, new Triple(transposed.KernelDepth, transposed.KernelHeight, transposed.KernelWidth),
                                                               new Triple(transposed.StrideDepth, transposed.StrideHeight, transposed.StrideWidth),
                                                               new Triple(transposed.PaddingDepth, transposed.PaddingHeight, transposed.PaddingWidth),
                                                               new Triple(transposed.OutputPaddingDepth, transposed.OutputPaddingHeight, transposed.OutputPaddingWidth), true,
                                                               transposed.ActivationType, settings.OptimizerType, settings.InitializationType, Optimizers, transposed.UseBias);
                        break;

                    case Upsampling3DLayerSettings upsampling:
                        if (dense) throw new ArgumentException("Upsampling layers must come before dense layers (or follow a reshape layer)", nameof(settings));
                        layer = new UpsamplingLayer(shape, new Triple(upsampling.ScaleDepth, upsampling.ScaleHeight, upsampling.ScaleWidth), upsampling.Mode, true);
                        break;

                    case ReshapeLayerSettings reshape:
                        dense = false;
                        layer = new ReshapeLayer(shape, new Shape(reshape.Channels, reshape.Depth, reshape.Height, reshape.Width));
                        break;

                    case DropoutLayerSettings dropout:
                        layer = new DropoutLayer(shape, dropout.Rate, mode);
                        break;

                    case DenseLayerSettings denseSettings:
                        dense = true;
                        layer = new DenseLayer(shape, denseSettings.NeuronsCount, denseSettings.ActivationType, settings.OptimizerType, settings.InitializationType, Optimizers);
                        break;

                    default:
                        throw new ArgumentException($"Unknown layer {layerSettings?.GetType().Name ?? "null"}", nameof(settings));
                }

                skips.Save(layerSettings.SaveAs, layer.OutputShape, layers.Count, nameof(settings));
                layers.Add(layer);
                shape = layer.OutputShape;
            }

            if (settings.OutputDimension > 0)
            {
                ActivationTypes outputActivation = settings.OutputApplySoftMax ? ActivationTypes.Identity : settings.OutputActivationType;
                layers.Add(new DenseLayer(shape, settings.OutputDimension, outputActivation, settings.OptimizerType, settings.InitializationType, Optimizers));
            }
            else if (layers.Count == 0)
            {
                throw new ArgumentException("A network without an output layer needs at least one layer", nameof(settings));
            }

            Layers = layers;
            Skips = skips.Build(layers.Count);
            OutputDimension = layers[^1].OutputShape.Size;
            Errors = new Quad[OutputDimension];
        }

        private ConvolutionalNetwork(ConvolutionalNetwork master, ReplicaContext context)
        {
            Settings = master.Settings;
            mode = master.mode;
            Optimizers = new List<LearningRateOptimizer>();
            Layers = master.Layers.Select((x, l) => context.Named("layers", () => context.Named(l.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                                                                                () => x.Replicate(context)))).ToList();
            Skips = master.Skips;
            OutputDimension = master.OutputDimension;
            Errors = new Quad[OutputDimension];
        }

        private BatchTrainer<ConvolutionalNetwork> trainer;

        /// <summary>
        /// One step of mini-batch gradient descent on several threads; see <see cref="IConvolutionalNetwork.TrainBatch"/>.
        /// Batch normalization normalizes every image by its own statistics, as when training image by image, and its
        /// running averages advance image by image in batch order
        /// </summary>
        public Quad TrainBatch(IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));

            trainer ??= new BatchTrainer<ConvolutionalNetwork>(context => new ConvolutionalNetwork(this, context));
            return trainer.Train(inputs.Count, options, (replica, i) =>
            {
                replica.Propagate(inputs[i]);
                return replica.Backpropagate(targets[i]);
            });
        }

        /// <summary>
        /// One step on a loss of all outputs together; see <see cref="IVectorNetwork.TrainOutputs"/>. Every image is
        /// computed with the weights before the step, on several threads, and every weight is updated once. Batch
        /// normalization advances its running averages once per image, as in <see cref="TrainBatch"/>
        /// </summary>
        public Quad TrainOutputs(IReadOnlyList<Quad[]> inputs, BatchLoss loss, BatchOptions options = null)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(loss);

            trainer ??= new BatchTrainer<ConvolutionalNetwork>(context => new ConvolutionalNetwork(this, context));
            return trainer.TrainOutputs(inputs.Count, options, (replica, i) => replica.Propagate(inputs[i]), loss,
                                        (replica, _, gradient) => replica.BackpropagateGradient(gradient));
        }

        /// <summary>
        /// Group, instance and layer normalization, squeeze-and-excitation, attention and 3-D residual blocks; false for
        /// other settings
        /// </summary>
        private bool TryBuildBlock(ConvolutionalLayerSettings block, Shape shape, ConvolutionalNetworkSettings settings, bool dense, out IConvolutionalLayer layer)
        {
            layer = null;
            if (block is not (GroupNormalizationLayerSettings or InstanceNormalizationLayerSettings or LayerNormalizationLayerSettings or SqueezeExcitationLayerSettings
                              or SelfAttentionLayerSettings or ConvolutionalBlockAttentionLayerSettings or ResidualBlock3DSettings))
                return false;
            if (dense)
                throw new ArgumentException($"A {block.GetType().Name.Replace("Settings", string.Empty, StringComparison.Ordinal)} must come before dense layers (or follow a reshape layer)",
                                            nameof(settings));

            OptimizerTypes optimizer = settings.OptimizerType;
            WeightInitType initialization = settings.InitializationType;
            layer = block switch
            {
                GroupNormalizationLayerSettings normalization =>
                    new GroupNormalizationLayer(shape, normalization.Groups, normalization.Epsilon, normalization.ActivationType, optimizer, Optimizers),
                InstanceNormalizationLayerSettings normalization =>
                    new GroupNormalizationLayer(shape, shape.Channels, normalization.Epsilon, normalization.ActivationType, optimizer, Optimizers),
                LayerNormalizationLayerSettings normalization =>
                    new LayerNormalizationLayer(shape, normalization.Mode, normalization.Epsilon, normalization.ActivationType, optimizer, Optimizers),
                SqueezeExcitationLayerSettings excitation =>
                    new SqueezeExcitationLayer(shape, SqueezeExcitationLayer.Hidden(shape.Channels, excitation.Reduction, excitation.HiddenChannels), excitation.ActivationType,
                                               optimizer, initialization, Optimizers),
                SelfAttentionLayerSettings attention =>
                    new SelfAttentionLayer(shape, attention.Heads, attention.KeyChannels, attention.NormalizationGroups, attention.Residual, optimizer, initialization, Optimizers),
                ConvolutionalBlockAttentionLayerSettings attention =>
                    new ConvolutionalBlockAttentionLayer(shape, SqueezeExcitationLayer.Hidden(shape.Channels, attention.Reduction, attention.HiddenChannels), attention.KernelSize,
                                                         optimizer, initialization, Optimizers),
                ResidualBlock3DSettings residual =>
                    new ResidualBlockLayer(shape, residual.Filters, new Triple(residual.StrideDepth, residual.StrideHeight, residual.StrideWidth), true, residual.ActivationType,
                                           mode, optimizer, initialization, Optimizers, residual.SqueezeExcitationReduction),
                _ => throw new ArgumentException($"Unknown layer {block.GetType().Name}", nameof(settings))
            };

            return true;
        }

        private static void RequireOneRow(Shape shape, ConvolutionalNetworkSettings settings)
        {
            if (shape.Height != 1 || shape.Depth != 1) throw new ArgumentException($"1-D layers need an input one row high, not {shape}", nameof(settings));
        }

        internal ConvolutionalNetworkSettings Settings { get; }

        /// <summary>
        /// All layers including the dense output layer, when there is one
        /// </summary>
        internal IReadOnlyList<IConvolutionalLayer> Layers { get; }

        /// <summary>
        /// The values kept for the skip merges: which layers (and whether the input) save them
        /// </summary>
        internal SkipPlan Skips { get; }

        public ICollection<LearningRateOptimizer> Optimizers { get; }

        public long ParameterCount => Optimizers.OfType<Optimizers.ArrayOptimizer>().Sum(x => (long)x.Length);

        public int InputChannels => Settings.InputChannels;

        public int InputDepth => Settings.InputDepth;

        public int InputHeight => Settings.InputHeight;

        public int InputWidth => Settings.InputWidth;

        /// <summary>
        /// Number of outputs: the neurons of the output layer, or the values of the last layer without one
        /// </summary>
        public int OutputDimension { get; }

        public bool OutputApplySoftMax => Settings.OutputApplySoftMax;

        public bool Training
        {
            get => mode.Training;
            set => mode.Training = value;
        }

        public Quad[] Values { get; private set; }

        public Quad[] Errors { get; }

        public Quad[] InputGradients { get; private set; } = Array.Empty<Quad>();

        public IReadOnlyList<Tuple<Quad, Quad>> MinMaxValues => null;

        public Quad[] Propagate(params Quad[] values)
        {
            ArgumentNullException.ThrowIfNull(values);
            int size = InputSize;
            if (values.Length != size)
                throw new ArgumentException($"Expected {size} input values ({Layers[0].InputShape}) but found {values.Length}", nameof(values));

            Quad[] current = values;
            Quad[][] saved = Skips.SlotCount == 0 ? null : new Quad[Skips.SlotCount][];
            if (Skips.InputSlot >= 0) saved[Skips.InputSlot] = values;
            for (int l = 0; l < Layers.Count; l++)
            {
                IConvolutionalLayer layer = Layers[l];
                current = layer is SkipMergeLayer merge ? merge.Merge(current, saved[merge.Slot]) : layer.Propagate(current);
                int slot = Skips.SlotOf(l);
                if (slot >= 0) saved[slot] = current;
            }

            logits = current;
            if (OutputApplySoftMax)
            {
                current = (Quad[])current.Clone();
                TransformerUtils.SoftMax(current);
            }

            Values = current;
            return current;
        }

        /// <summary>
        /// Trains on the image of the last propagation. Returns the cross entropy for soft-max outputs, otherwise half
        /// the squared error
        /// </summary>
        public Quad Backpropagate(params Quad[] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            if (Values == null) throw new InvalidOperationException("Propagate must be called before Backpropagate");
            if (targets.Length != OutputDimension)
                throw new ArgumentException($"Expected {OutputDimension} targets but found {targets.Length}", nameof(targets));

            var gradient = new Quad[targets.Length];
            for (int i = 0; i < targets.Length; i++)
            {
                Quad error = Values[i] - targets[i];
                Errors[i] = error;

                // (predicted - target) is the gradient of half the squared error with respect to the outputs, and of
                // the cross entropy with respect to the values before the soft-max
                gradient[i] = error;
            }

            Quad loss = Loss(targets);
            BackpropagateLayers(gradient);
            return loss;
        }

        /// <summary>
        /// Cross entropy for a soft-max output, half the squared error otherwise
        /// </summary>
        public Quad Loss(params Quad[] targets)
        {
            ArgumentNullException.ThrowIfNull(targets);
            if (Values == null) throw new InvalidOperationException("Propagate must be called first");
            if (targets.Length != OutputDimension)
                throw new ArgumentException($"Expected {OutputDimension} targets but found {targets.Length}", nameof(targets));

            double loss = 0;
            for (int i = 0; i < targets.Length; i++)
            {
                Quad error = Values[i] - targets[i];
                loss += OutputApplySoftMax
                    ? -(float)targets[i] * Math.Log(Math.Max((float)Values[i], LOG_EPSILON))
                    : 0.5 * (float)error * (float)error;
            }

            return (Quad)loss;
        }

        public int InputSize => InputChannels * InputDepth * InputHeight * InputWidth;

        public int OutputSize => OutputDimension;

        /// <summary>
        /// The gradient is taken with respect to the outputs <see cref="Propagate"/> returned, through the soft-max of a
        /// soft-max network
        /// </summary>
        public Quad[] BackpropagateGradient(Quad[] outputGradients)
        {
            GradientUtils.CheckLength(outputGradients, OutputDimension, nameof(outputGradients));
            if (Values == null) throw new InvalidOperationException("Propagate must be called before BackpropagateGradient");

            Quad[] gradient = OutputApplySoftMax ? GradientUtils.ThroughSoftMax(outputGradients, Values) : (Quad[])outputGradients.Clone();
            gradient.CopyTo(Errors, 0);
            BackpropagateLayers(gradient);
            return (Quad[])InputGradients.Clone();
        }

        /// <summary>
        /// Backpropagates through every layer, last first. The gradients the skip merges give for saved values are
        /// added up per slot and join the gradient of the layer (or input) that saved them
        /// </summary>
        private void BackpropagateLayers(Quad[] gradient)
        {
            Quad[][] skipGradients = Skips.SlotCount == 0 ? null : new Quad[Skips.SlotCount][];
            for (int i = Layers.Count - 1; i >= 0; i--)
            {
                int slot = Skips.SlotOf(i);
                if (slot >= 0) gradient = WithSkipGradient(gradient, skipGradients[slot]);

                if (Layers[i] is SkipMergeLayer merge)
                {
                    gradient = merge.Backpropagate(gradient, out Quad[] skipGradient);
                    Quad[] sum = skipGradients[merge.Slot];
                    if (sum == null)
                    {
                        skipGradients[merge.Slot] = skipGradient;
                    }
                    else
                    {
                        for (int k = 0; k < sum.Length; k++) sum[k] += skipGradient[k];
                    }
                }
                else
                {
                    gradient = Layers[i].Backpropagate(gradient);
                }
            }

            if (Skips.InputSlot >= 0) gradient = WithSkipGradient(gradient, skipGradients[Skips.InputSlot]);
            InputGradients = gradient;
        }

        /// <summary>
        /// The gradient of saved values: what the layers after them give plus what the skip merges that read them give
        /// </summary>
        private static Quad[] WithSkipGradient(Quad[] gradient, Quad[] skipGradient)
        {
            if (skipGradient == null) return gradient;

            var sum = new Quad[gradient.Length];
            for (int k = 0; k < sum.Length; k++) sum[k] = gradient[k] + skipGradient[k];
            return sum;
        }
    }
}
