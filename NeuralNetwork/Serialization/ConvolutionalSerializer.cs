using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Convolutional;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// Converts convolutional networks to and from <see cref="ConvolutionalDocument"/>
    /// </summary>
    internal static class ConvolutionalSerializer
    {
        public static ConvolutionalDocument ToDocument(ConvolutionalNetwork network)
        {
            ConvolutionalNetworkSettings settings = network.Settings;
            return new ConvolutionalDocument
            {
                InputChannels = settings.InputChannels,
                InputDepth = settings.InputDepth == 1 ? null : settings.InputDepth,
                InputHeight = settings.InputHeight,
                InputWidth = settings.InputWidth,
                OutputDimension = settings.OutputDimension,
                OutputApplySoftMax = settings.OutputApplySoftMax,
                OutputActivationType = settings.OutputActivationType,
                OptimizerType = settings.OptimizerType,
                Training = network.Training,
                Layers = network.Layers.Select((x, i) =>
                {
                    ConvolutionalLayerDocument layer = ToDocument(x);
                    layer.SaveAs = network.Skips.NameOf(i);
                    return layer;
                }).ToList(),
                SaveInputAs = network.Skips.InputName,
                FrozenTensors = FineTuning.NetworkTensor.FrozenNames(network),
                Lora = network.Lora,
                LoraTensors = FineTuning.LoraPersistence.Save(network.LoraTargetsOf(Abstractions.Enums.LoraTargets.All))
            };
        }

        private static ConvolutionalLayerDocument ToDocument(IConvolutionalLayer layer)
        {
            switch (layer)
            {
                case ConvolutionLayer { IsThreeDimensional: true } convolution:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Convolution3D,
                        Activation = convolution.ActivationType,
                        Filters = convolution.OutputShape.Channels,
                        Kernel = Axes(convolution.Kernel),
                        Strides = Axes(convolution.Stride),
                        Pads = Axes(convolution.Padding),
                        Dilations = Axes(convolution.Dilation),
                        Groups = convolution.Groups == 1 ? null : convolution.Groups,
                        UseBias = convolution.Biases != null,
                        Weights = ToDocument(convolution.Weights),
                        Biases = convolution.Biases == null ? null : ToDocument(convolution.Biases)
                    };

                case TransposedConvolutionLayer { IsThreeDimensional: true } transposed:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.TransposedConvolution3D,
                        Activation = transposed.ActivationType,
                        Filters = transposed.OutputShape.Channels,
                        Kernel = Axes(transposed.Kernel),
                        Strides = Axes(transposed.Stride),
                        Pads = Axes(transposed.Padding),
                        OutputPaddings = Axes(transposed.OutputPadding),
                        UseBias = transposed.Biases != null,
                        Weights = ToDocument(transposed.Weights),
                        Biases = transposed.Biases == null ? null : ToDocument(transposed.Biases)
                    };

                case PoolingLayer { IsThreeDimensional: true } pooling:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Pooling3D,
                        Pooling = pooling.Type,
                        Kernel = Axes(pooling.Size),
                        Strides = Axes(pooling.Stride),
                        Pads = Axes(pooling.Padding)
                    };

                case UpsamplingLayer { IsThreeDimensional: true } upsampling:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Upsampling3D,
                        Scales = Axes(upsampling.Scale),
                        Mode = upsampling.Mode
                    };

                case ConvolutionLayer convolution:
                    return new ConvolutionalLayerDocument
                    {
                        Type = convolution.IsOneDimensional ? ConvolutionalLayerType.Convolution1D : ConvolutionalLayerType.Convolution,
                        Activation = convolution.ActivationType,
                        Filters = convolution.OutputShape.Channels,
                        KernelHeight = convolution.IsOneDimensional ? null : convolution.KernelHeight,
                        KernelWidth = convolution.KernelWidth,
                        Stride = convolution.Stride.Width,
                        Padding = convolution.Padding.Width,
                        Dilation = convolution.Dilation.Width == 1 ? null : convolution.Dilation.Width,
                        Groups = convolution.Groups == 1 ? null : convolution.Groups,
                        UseBias = convolution.Biases != null,
                        Weights = ToDocument(convolution.Weights),
                        Biases = convolution.Biases == null ? null : ToDocument(convolution.Biases)
                    };

                case TransposedConvolutionLayer transposed:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.TransposedConvolution,
                        Activation = transposed.ActivationType,
                        Filters = transposed.OutputShape.Channels,
                        KernelHeight = transposed.KernelHeight,
                        KernelWidth = transposed.KernelWidth,
                        Stride = transposed.Stride.Height,
                        Padding = transposed.Padding.Height,
                        OutputPadding = transposed.OutputPadding.Height,
                        UseBias = transposed.Biases != null,
                        Weights = ToDocument(transposed.Weights),
                        Biases = transposed.Biases == null ? null : ToDocument(transposed.Biases)
                    };

                case DropoutLayer dropout:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Dropout,
                        Rate = dropout.Rate,
                        Seed = dropout.Dropout.Seed,
                        Position = dropout.Dropout.Position == 0 ? null : dropout.Dropout.Position,
                        Replicas = ModelSerializer.ReplicaPositions(dropout.Dropout)
                    };

                case ReshapeLayer reshape:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Reshape,
                        Channels = reshape.OutputShape.Channels,
                        Depth = reshape.OutputShape.Depth == 1 ? null : reshape.OutputShape.Depth,
                        Height = reshape.OutputShape.Height,
                        Width = reshape.OutputShape.Width
                    };

                case PoolingLayer pooling:
                    return new ConvolutionalLayerDocument
                    {
                        Type = pooling.IsOneDimensional ? ConvolutionalLayerType.Pooling1D : ConvolutionalLayerType.Pooling,
                        Pooling = pooling.Type,
                        Size = pooling.Size.Width,
                        Stride = pooling.Stride.Width,
                        Padding = pooling.Padding.Width
                    };

                case UpsamplingLayer upsampling:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Upsampling,
                        ScaleHeight = upsampling.Scale.Height,
                        ScaleWidth = upsampling.Scale.Width,
                        Mode = upsampling.Mode
                    };

                case DenseLayer dense:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.Dense,
                        Activation = dense.ActivationType,
                        NeuronsCount = dense.OutputShape.Size,
                        Weights = ToDocument(dense.Weights),
                        Biases = ToDocument(dense.Biases)
                    };

                case BatchNormalizationLayer normalization:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.BatchNormalization,
                        Activation = normalization.ActivationType,
                        Momentum = normalization.Momentum,
                        Epsilon = normalization.Epsilon,
                        Weights = ToDocument(normalization.Gamma),
                        Biases = ToDocument(normalization.Beta),
                        RunningMean = normalization.RunningMean.Select(x => (float)x).ToArray(),
                        RunningVariance = normalization.RunningVariance.Select(x => (float)x).ToArray()
                    };

                case GlobalAveragePoolingLayer:
                    return new ConvolutionalLayerDocument { Type = ConvolutionalLayerType.GlobalAveragePooling };

                case ResidualBlockLayer residual:
                    return new ConvolutionalLayerDocument
                    {
                        Type = residual.IsThreeDimensional ? ConvolutionalLayerType.Residual3D : ConvolutionalLayerType.Residual,
                        Activation = residual.ActivationType,
                        Filters = residual.Filters,
                        Stride = residual.IsThreeDimensional ? null : residual.Stride,
                        Strides = residual.IsThreeDimensional ? Axes(residual.Strides) : null,
                        Reduction = residual.SqueezeExcitationReduction == 0 ? null : residual.SqueezeExcitationReduction,
                        Main = residual.Main.Select(ToDocument).ToList(),
                        Shortcut = residual.Shortcut.Select(ToDocument).ToList()
                    };

                case GroupNormalizationLayer normalization:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.GroupNormalization,
                        Activation = normalization.ActivationType,
                        Groups = normalization.Groups,
                        Epsilon = normalization.Epsilon,
                        Weights = ToDocument(normalization.Gamma),
                        Biases = ToDocument(normalization.Beta)
                    };

                case LayerNormalizationLayer normalization:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.LayerNormalization,
                        Activation = normalization.ActivationType,
                        Normalization = normalization.Mode,
                        Epsilon = normalization.Epsilon,
                        Weights = ToDocument(normalization.Gamma),
                        Biases = ToDocument(normalization.Beta)
                    };

                case SqueezeExcitationLayer excitation:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.SqueezeExcitation,
                        Activation = excitation.ActivationType,
                        NeuronsCount = excitation.HiddenChannels,
                        Main = new List<ConvolutionalLayerDocument> { ToDocument(excitation.Reduce), ToDocument(excitation.Expand) }
                    };

                case SelfAttentionLayer attention:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.SelfAttention,
                        Heads = attention.Heads,
                        Filters = attention.KeyChannels,
                        Groups = attention.Normalization?.Groups,
                        Residual = attention.Residual,
                        Main = attention.Inner.Select(ToDocument).ToList()
                    };

                case ConvolutionalBlockAttentionLayer attention:
                    return new ConvolutionalLayerDocument
                    {
                        Type = ConvolutionalLayerType.ConvolutionalBlockAttention,
                        NeuronsCount = attention.HiddenChannels,
                        Size = attention.KernelSize,
                        Weights = ToDocument(attention.Weights1),
                        Biases = ToDocument(attention.Biases1),
                        Tensors = new List<ParametersDocument> { ToDocument(attention.Weights2), ToDocument(attention.Biases2) },
                        Main = new List<ConvolutionalLayerDocument> { ToDocument(attention.Spatial) }
                    };

                case SkipMergeLayer merge:
                    return new ConvolutionalLayerDocument
                    {
                        Type = merge.Concatenate ? ConvolutionalLayerType.ConcatenateSkip : ConvolutionalLayerType.AddSkip,
                        Activation = merge.ActivationType,
                        From = merge.From,
                        Alignment = merge.Alignment,
                        FirstChannel = merge.FirstChannel,
                        Channels = merge.Channels,
                        SkipFirst = merge.Concatenate ? merge.SkipFirst : null
                    };

                default:
                    throw new NotSupportedException($"Saving a {layer.GetType().Name} is not supported");
            }
        }

        private static int[] Axes(Triple value) => new[] { value.Depth, value.Height, value.Width };

        /// <summary>
        /// The depth, height and width of a 3-D layer's <paramref name="name"/>
        /// </summary>
        private static (int Depth, int Height, int Width) Axes(int[] values, string name)
        {
            if (values == null || values.Length != 3) throw new InvalidDataException($"A 3-D layer needs three values for {name}, for depth, height and width");
            return (values[0], values[1], values[2]);
        }

        private static ParametersDocument ToDocument(Parameters parameters)
        {
            return new ParametersDocument
            {
                Values = parameters.Values.Select(x => (float)x).ToArray(),
                LearningRate = parameters.LearningRate,
                WeightDecay = Utils.NetworkUtils.SavedWeightDecay(parameters.Optimizer),
                Lookahead = Utils.NetworkUtils.SavedLookahead(parameters.Optimizer),
                State = SaveScope.StateOf(parameters.Optimizer)
            };
        }

        public static ConvolutionalNetwork FromDocument(ConvolutionalDocument document)
        {
            if (document == null) throw new InvalidDataException("The file holds no convolutional layers");
            List<ConvolutionalLayerDocument> layers = document.Layers ?? new List<ConvolutionalLayerDocument>();
            bool outputLayer = document.OutputDimension > 0;
            if (layers.Count == 0 || (outputLayer && layers[^1]?.Type != ConvolutionalLayerType.Dense))
                throw new InvalidDataException("A convolutional network ends with its dense output layer");

            var settings = new ConvolutionalNetworkSettings
            {
                InputChannels = document.InputChannels,
                InputDepth = document.InputDepth ?? 1,
                InputHeight = document.InputHeight,
                InputWidth = document.InputWidth,
                OutputDimension = document.OutputDimension,
                OutputApplySoftMax = document.OutputApplySoftMax,
                OutputActivationType = document.OutputActivationType,
                OptimizerType = document.OptimizerType,
                SaveInputAs = document.SaveInputAs
            };

            foreach (ConvolutionalLayerDocument layer in outputLayer ? layers.Take(layers.Count - 1) : layers)
            {
                ConvolutionalLayerSettings layerSettings = ToSettings(layer);
                layerSettings.SaveAs = layer.SaveAs;
                settings.Layers.Add(layerSettings);
            }

            var network = new ConvolutionalNetwork(settings) { Training = document.Training };
            for (int i = 0; i < layers.Count; i++)
            {
                Restore(network.Layers[i], layers[i], i.ToString(System.Globalization.CultureInfo.InvariantCulture));
            }

            FineTuning.LoraPersistence.Restore(network, document.Lora, document.LoraTensors, () => network.LoraTargetsOf(Abstractions.Enums.LoraTargets.All));
            FineTuning.NetworkTensor.RestoreFrozen(network, document.FrozenTensors ?? new List<string>());
            return network;
        }

        private static ConvolutionalLayerSettings ToSettings(ConvolutionalLayerDocument layer)
        {
            switch (layer?.Type)
            {
                case ConvolutionalLayerType.Convolution:
                    return new ConvolutionLayerSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        KernelHeight = Required(layer.KernelHeight, nameof(layer.KernelHeight)),
                        KernelWidth = Required(layer.KernelWidth, nameof(layer.KernelWidth)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        Padding = Required(layer.Padding, nameof(layer.Padding)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        UseBias = layer.UseBias ?? true,
                        Dilation = layer.Dilation ?? 1,
                        Groups = layer.Groups ?? 1
                    };

                case ConvolutionalLayerType.Convolution1D:
                    return new Convolution1DLayerSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        KernelSize = Required(layer.KernelWidth, nameof(layer.KernelWidth)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        Padding = Required(layer.Padding, nameof(layer.Padding)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        UseBias = layer.UseBias ?? true,
                        Dilation = layer.Dilation ?? 1,
                        Groups = layer.Groups ?? 1
                    };

                case ConvolutionalLayerType.Pooling1D:
                    return new Pooling1DLayerSettings
                    {
                        Type = Required(layer.Pooling, nameof(layer.Pooling)),
                        Size = Required(layer.Size, nameof(layer.Size)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        Padding = layer.Padding ?? 0
                    };

                case ConvolutionalLayerType.Upsampling:
                    return new UpsamplingLayerSettings
                    {
                        ScaleHeight = Required(layer.ScaleHeight, nameof(layer.ScaleHeight)),
                        ScaleWidth = Required(layer.ScaleWidth, nameof(layer.ScaleWidth)),
                        Mode = Required(layer.Mode, nameof(layer.Mode))
                    };

                case ConvolutionalLayerType.TransposedConvolution:
                    return new TransposedConvolutionLayerSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        KernelHeight = Required(layer.KernelHeight, nameof(layer.KernelHeight)),
                        KernelWidth = Required(layer.KernelWidth, nameof(layer.KernelWidth)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        Padding = Required(layer.Padding, nameof(layer.Padding)),
                        OutputPadding = layer.OutputPadding ?? 0,
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        UseBias = layer.UseBias ?? true
                    };

                case ConvolutionalLayerType.Convolution3D:
                {
                    (int kernelDepth, int kernelHeight, int kernelWidth) = Axes(layer.Kernel, nameof(layer.Kernel));
                    (int strideDepth, int strideHeight, int strideWidth) = Axes(layer.Strides, nameof(layer.Strides));
                    (int padDepth, int padHeight, int padWidth) = Axes(layer.Pads, nameof(layer.Pads));
                    (int dilationDepth, int dilationHeight, int dilationWidth) = layer.Dilations == null ? (1, 1, 1) : Axes(layer.Dilations, nameof(layer.Dilations));
                    return new Convolution3DLayerSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        KernelDepth = kernelDepth, KernelHeight = kernelHeight, KernelWidth = kernelWidth,
                        StrideDepth = strideDepth, StrideHeight = strideHeight, StrideWidth = strideWidth,
                        PaddingDepth = padDepth, PaddingHeight = padHeight, PaddingWidth = padWidth,
                        DilationDepth = dilationDepth, DilationHeight = dilationHeight, DilationWidth = dilationWidth,
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        UseBias = layer.UseBias ?? true,
                        Groups = layer.Groups ?? 1
                    };
                }

                case ConvolutionalLayerType.TransposedConvolution3D:
                {
                    (int kernelDepth, int kernelHeight, int kernelWidth) = Axes(layer.Kernel, nameof(layer.Kernel));
                    (int strideDepth, int strideHeight, int strideWidth) = Axes(layer.Strides, nameof(layer.Strides));
                    (int padDepth, int padHeight, int padWidth) = Axes(layer.Pads, nameof(layer.Pads));
                    (int extraDepth, int extraHeight, int extraWidth) = layer.OutputPaddings == null ? (0, 0, 0) : Axes(layer.OutputPaddings, nameof(layer.OutputPaddings));
                    return new TransposedConvolution3DLayerSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        KernelDepth = kernelDepth, KernelHeight = kernelHeight, KernelWidth = kernelWidth,
                        StrideDepth = strideDepth, StrideHeight = strideHeight, StrideWidth = strideWidth,
                        PaddingDepth = padDepth, PaddingHeight = padHeight, PaddingWidth = padWidth,
                        OutputPaddingDepth = extraDepth, OutputPaddingHeight = extraHeight, OutputPaddingWidth = extraWidth,
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        UseBias = layer.UseBias ?? true
                    };
                }

                case ConvolutionalLayerType.Pooling3D:
                {
                    (int sizeDepth, int sizeHeight, int sizeWidth) = Axes(layer.Kernel, nameof(layer.Kernel));
                    (int strideDepth, int strideHeight, int strideWidth) = Axes(layer.Strides, nameof(layer.Strides));
                    (int padDepth, int padHeight, int padWidth) = layer.Pads == null ? (0, 0, 0) : Axes(layer.Pads, nameof(layer.Pads));
                    return new Pooling3DLayerSettings
                    {
                        Type = Required(layer.Pooling, nameof(layer.Pooling)),
                        SizeDepth = sizeDepth, SizeHeight = sizeHeight, SizeWidth = sizeWidth,
                        StrideDepth = strideDepth, StrideHeight = strideHeight, StrideWidth = strideWidth,
                        PaddingDepth = padDepth, PaddingHeight = padHeight, PaddingWidth = padWidth
                    };
                }

                case ConvolutionalLayerType.Upsampling3D:
                {
                    (int scaleDepth, int scaleHeight, int scaleWidth) = Axes(layer.Scales, nameof(layer.Scales));
                    return new Upsampling3DLayerSettings
                    {
                        ScaleDepth = scaleDepth, ScaleHeight = scaleHeight, ScaleWidth = scaleWidth,
                        Mode = Required(layer.Mode, nameof(layer.Mode))
                    };
                }

                case ConvolutionalLayerType.Dropout:
                    float rate = Required(layer.Rate, nameof(layer.Rate));
                    if (!(rate >= 0 && rate < 1)) throw new InvalidDataException($"Invalid dropout rate {rate}");
                    return new DropoutLayerSettings(rate);

                case ConvolutionalLayerType.Reshape:
                    return new ReshapeLayerSettings(Required(layer.Channels, nameof(layer.Channels)), layer.Depth ?? 1, Required(layer.Height, nameof(layer.Height)),
                                                    Required(layer.Width, nameof(layer.Width)));

                case ConvolutionalLayerType.Pooling:
                    return new PoolingLayerSettings
                    {
                        Type = Required(layer.Pooling, nameof(layer.Pooling)),
                        Size = Required(layer.Size, nameof(layer.Size)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        Padding = layer.Padding ?? 0
                    };

                case ConvolutionalLayerType.Dense:
                    return new DenseLayerSettings
                    {
                        NeuronsCount = Required(layer.NeuronsCount, nameof(layer.NeuronsCount)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation))
                    };

                case ConvolutionalLayerType.BatchNormalization:
                    return new BatchNormalizationLayerSettings
                    {
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        Momentum = Required(layer.Momentum, nameof(layer.Momentum)),
                        Epsilon = Required(layer.Epsilon, nameof(layer.Epsilon))
                    };

                case ConvolutionalLayerType.GlobalAveragePooling:
                    return new GlobalAveragePoolingLayerSettings();

                case ConvolutionalLayerType.Residual:
                    return new ResidualBlockSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        Stride = Required(layer.Stride, nameof(layer.Stride)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        SqueezeExcitationReduction = layer.Reduction ?? 0
                    };

                case ConvolutionalLayerType.Residual3D:
                {
                    (int strideDepth, int strideHeight, int strideWidth) = Axes(layer.Strides, nameof(layer.Strides));
                    return new ResidualBlock3DSettings
                    {
                        Filters = Required(layer.Filters, nameof(layer.Filters)),
                        StrideDepth = strideDepth, StrideHeight = strideHeight, StrideWidth = strideWidth,
                        ActivationType = Required(layer.Activation, nameof(layer.Activation)),
                        SqueezeExcitationReduction = layer.Reduction ?? 0
                    };
                }

                case ConvolutionalLayerType.GroupNormalization:
                    return new GroupNormalizationLayerSettings
                    {
                        Groups = Required(layer.Groups, nameof(layer.Groups)),
                        Epsilon = Required(layer.Epsilon, nameof(layer.Epsilon)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation))
                    };

                case ConvolutionalLayerType.LayerNormalization:
                    return new LayerNormalizationLayerSettings
                    {
                        Mode = Required(layer.Normalization, nameof(layer.Normalization)),
                        Epsilon = Required(layer.Epsilon, nameof(layer.Epsilon)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation))
                    };

                case ConvolutionalLayerType.SqueezeExcitation:
                    return new SqueezeExcitationLayerSettings
                    {
                        HiddenChannels = Required(layer.NeuronsCount, nameof(layer.NeuronsCount)),
                        ActivationType = Required(layer.Activation, nameof(layer.Activation))
                    };

                case ConvolutionalLayerType.SelfAttention:
                    return new SelfAttentionLayerSettings
                    {
                        Heads = Required(layer.Heads, nameof(layer.Heads)),
                        KeyChannels = Required(layer.Filters, nameof(layer.Filters)),
                        NormalizationGroups = layer.Groups ?? 0,
                        Residual = layer.Residual ?? true
                    };

                case ConvolutionalLayerType.ConcatenateSkip:
                case ConvolutionalLayerType.AddSkip:
                {
                    SkipMergeSettings merge = layer.Type == ConvolutionalLayerType.ConcatenateSkip
                        ? new ConcatenateSkipSettings { SkipFirst = layer.SkipFirst ?? false }
                        : new AddSkipSettings();
                    merge.From = layer.From ?? throw new InvalidDataException("A skip merge is missing the name of the saved values it reads");
                    merge.Alignment = layer.Alignment ?? Abstractions.Enums.SkipAlignment.Exact;
                    merge.FirstChannel = layer.FirstChannel ?? 0;
                    merge.Channels = layer.Channels ?? 0;
                    merge.ActivationType = layer.Activation ?? Abstractions.Enums.ActivationTypes.Identity;
                    return merge;
                }

                case ConvolutionalLayerType.ConvolutionalBlockAttention:
                    return new ConvolutionalBlockAttentionLayerSettings
                    {
                        HiddenChannels = Required(layer.NeuronsCount, nameof(layer.NeuronsCount)),
                        KernelSize = Required(layer.Size, nameof(layer.Size))
                    };

                default:
                    throw new InvalidDataException("Unknown convolutional layer");
            }
        }

        private static T Required<T>(T? value, string name)
            where T : struct
        {
            return value ?? throw new InvalidDataException($"A convolutional layer is missing {name}");
        }

        /// <summary>
        /// Copies the saved values into a layer built from the same settings
        /// </summary>
        private static void Restore(IConvolutionalLayer layer, ConvolutionalLayerDocument document, string path)
        {
            switch (layer)
            {
                case ConvolutionLayer convolution:
                    Restore(convolution.Weights, document.Weights, path);
                    if (convolution.Biases != null) Restore(convolution.Biases, document.Biases, path);
                    break;

                case TransposedConvolutionLayer transposed:
                    Restore(transposed.Weights, document.Weights, path);
                    if (transposed.Biases != null) Restore(transposed.Biases, document.Biases, path);
                    break;

                case DenseLayer dense:
                    Restore(dense.Weights, document.Weights, path);
                    Restore(dense.Biases, document.Biases, path);
                    break;

                case BatchNormalizationLayer normalization:
                    Restore(normalization.Gamma, document.Weights, path);
                    Restore(normalization.Beta, document.Biases, path);
                    Restore(normalization.RunningMean, document.RunningMean, path);
                    Restore(normalization.RunningVariance, document.RunningVariance, path);
                    break;

                case DropoutLayer dropout when document.Seed.HasValue:
                    dropout.RestoreSeed(document.Seed.Value);
                    dropout.Dropout.Restore(document.Seed.Value, document.Position ?? 0, document.Replicas);
                    break;

                case GroupNormalizationLayer normalization:
                    Restore(normalization.Gamma, document.Weights, path);
                    Restore(normalization.Beta, document.Biases, path);
                    break;

                case LayerNormalizationLayer normalization:
                    Restore(normalization.Gamma, document.Weights, path);
                    Restore(normalization.Beta, document.Biases, path);
                    break;

                case SqueezeExcitationLayer excitation:
                    RestoreInner(new IConvolutionalLayer[] { excitation.Reduce, excitation.Expand }, document, path);
                    break;

                case SelfAttentionLayer attention:
                    RestoreInner(attention.Inner, document, path);
                    break;

                case ConvolutionalBlockAttentionLayer attention:
                    if (document.Tensors?.Count != 2) throw new InvalidDataException($"Layer {path} needs the weights and biases of its second perceptron layer");
                    Restore(attention.Weights1, document.Weights, path);
                    Restore(attention.Biases1, document.Biases, path);
                    Restore(attention.Weights2, document.Tensors[0], path);
                    Restore(attention.Biases2, document.Tensors[1], path);
                    RestoreInner(new IConvolutionalLayer[] { attention.Spatial }, document, path);
                    break;

                case ResidualBlockLayer residual:
                    if (document.Main?.Count != residual.Main.Count || (document.Shortcut?.Count ?? 0) != residual.Shortcut.Count)
                        throw new InvalidDataException($"Residual block {path} does not have the saved layers");

                    for (int i = 0; i < residual.Main.Count; i++) Restore(residual.Main[i], document.Main[i], $"{path}.main{i}");
                    for (int i = 0; i < residual.Shortcut.Count; i++) Restore(residual.Shortcut[i], document.Shortcut[i], $"{path}.shortcut{i}");
                    break;
            }
        }

        /// <summary>
        /// The layers inside a block, saved in <see cref="ConvolutionalLayerDocument.Main"/>
        /// </summary>
        private static void RestoreInner(IReadOnlyList<IConvolutionalLayer> layers, ConvolutionalLayerDocument document, string path)
        {
            if (document.Main?.Count != layers.Count) throw new InvalidDataException($"Layer {path} does not have the saved inner layers");
            for (int i = 0; i < layers.Count; i++) Restore(layers[i], document.Main[i], $"{path}.inner{i}");
        }

        private static void Restore(Quad[] values, float[] saved, string path)
        {
            if (saved == null || saved.Length != values.Length)
                throw new InvalidDataException($"Layer {path} needs {values.Length} running statistics");

            for (int i = 0; i < values.Length; i++) values[i] = saved[i];
        }

        private static void Restore(Parameters parameters, ParametersDocument document, string layer)
        {
            if (document?.Values == null || document.Values.Length != parameters.Values.Length)
                throw new InvalidDataException($"Layer {layer} needs {parameters.Values.Length} values");
            if (document.LearningRates != null && document.LearningRates.Length != parameters.Values.Length)
                throw new InvalidDataException($"Layer {layer} needs {parameters.Values.Length} learning rates");

            for (int i = 0; i < parameters.Values.Length; i++)
            {
                parameters.Values[i] = document.Values[i];
            }

            // files written before the optimizers kept their state in arrays may hold one rate per value
            float? rate = document.LearningRate ?? document.LearningRates?.FirstOrDefault();
            if (document.LearningRates != null && document.LearningRates.Any(x => !x.Equals(rate)))
                throw new InvalidDataException($"Layer {layer} holds different learning rates per value; all values of a layer share one now");

            if (rate.HasValue)
            {
                if (!(rate >= 0 && rate <= 1)) throw new InvalidDataException($"Invalid learning rate {rate}");
                parameters.LearningRate = rate.Value;
            }

            Utils.NetworkUtils.RestoreWeightDecay(parameters.Optimizer, document.WeightDecay);
            Utils.NetworkUtils.RestoreLookahead(parameters.Optimizer, document.Lookahead);
            SaveScope.Restore(parameters.Optimizer, document.State);
        }
    }
}
