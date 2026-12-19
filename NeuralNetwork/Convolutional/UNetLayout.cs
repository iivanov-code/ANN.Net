using System;
using System.Collections.Generic;
using System.Globalization;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// The layers of a U-Net: an ordinary <see cref="ConvolutionalNetworkSettings"/> whose encoder levels save their
    /// output as "down0", "down1" and so on, read by the skip merges of the decoder; the input is saved as "input" when
    /// there are conditioning channels
    /// </summary>
    internal sealed class UNetLayout
    {
        /// <summary>
        /// The name of the saved input, whose conditioning channels every level reads
        /// </summary>
        public const string InputName = "input";

        private readonly UNetSettings settings;
        private readonly int dimensions;
        private readonly IList<ConvolutionalLayerSettings> layers;

        private UNetLayout(UNetSettings settings, int dimensions, IList<ConvolutionalLayerSettings> layers)
        {
            this.settings = settings;
            this.dimensions = dimensions;
            this.layers = layers;
        }

        /// <summary>
        /// The name of the saved output of encoder level <paramref name="level"/>
        /// </summary>
        public static string LevelName(int level) => "down" + level.ToString(CultureInfo.InvariantCulture);

        public static ConvolutionalNetworkSettings Build(UNetSettings settings)
        {
            ArgumentNullException.ThrowIfNull(settings);
            int dimensions = Validate(settings);

            var network = new ConvolutionalNetworkSettings
            {
                InputChannels = settings.InputChannels,
                InputDepth = settings.InputDepth,
                InputHeight = settings.InputHeight,
                InputWidth = settings.InputWidth,
                OutputDimension = 0,
                OptimizerType = settings.OptimizerType,
                InitializationType = settings.InitializationType,
                Seed = settings.Seed,
                SaveInputAs = settings.ConditioningChannels > 0 ? InputName : null
            };

            new UNetLayout(settings, dimensions, network.Layers).Add();
            return network;
        }

        /// <summary>
        /// Checks the settings and returns the number of spatial dimensions: 1, 2 or 3
        /// </summary>
        private static int Validate(UNetSettings settings)
        {
            if (settings.InputChannels < 1 || settings.InputDepth < 1 || settings.InputHeight < 1 || settings.InputWidth < 1)
                throw new ArgumentException("The input needs at least one channel, frame, row and column", nameof(settings));
            if (settings.ConditioningChannels < 0 || settings.ConditioningChannels >= settings.InputChannels)
                throw new ArgumentException($"The conditioning channels must be fewer than the {settings.InputChannels} input channels and not negative", nameof(settings));
            if (settings.Depth < 1 || settings.Depth > 16) throw new ArgumentException("The depth must be from 1 to 16", nameof(settings));
            if (settings.BaseFilters < 1 || settings.FilterMultiplier < 1 || settings.ConvolutionsPerLevel < 1 || settings.OutputChannels < 1)
                throw new ArgumentException("The filters, their multiplier, the convolutions per level and the output channels must be positive", nameof(settings));
            if (settings.KernelSize < 1 || settings.KernelSize % 2 == 0) throw new ArgumentException("The kernel size must be odd", nameof(settings));
            if (settings.AttentionLevels < 0 || settings.AttentionLevels > settings.Depth + 1)
                throw new ArgumentException($"Attention can be on at most the {settings.Depth + 1} levels", nameof(settings));
            if (settings.NormalizationGroups < 1) throw new ArgumentException("The normalization needs at least one group", nameof(settings));
            if (!(settings.DropoutRate >= 0 && settings.DropoutRate < 1)) throw new ArgumentException("The dropout rate must be in [0, 1)", nameof(settings));
            if (!Enum.IsDefined(settings.Normalization) || !Enum.IsDefined(settings.Downsampling) || !Enum.IsDefined(settings.Upsampling) || !Enum.IsDefined(settings.SkipMerge))
                throw new ArgumentException("Invalid normalization, downsampling, upsampling or skip merge", nameof(settings));
            if ((long)settings.BaseFilters * (long)Math.Pow(settings.FilterMultiplier, settings.Depth) > 1 << 20)
                throw new ArgumentException("The deepest level would have too many filters", nameof(settings));

            int dimensions = settings.InputDepth > 1 ? 3 : settings.InputHeight == 1 ? 1 : 2;
            int multiple = 1 << settings.Depth;
            var axes = new List<(string Name, int Size)> { ("width", settings.InputWidth) };
            if (dimensions > 1) axes.Add(("height", settings.InputHeight));
            if (dimensions > 2) axes.Add(("depth", settings.InputDepth));
            foreach ((string name, int size) in axes)
            {
                if (size % multiple != 0)
                    throw new ArgumentException($"The {name} {size} must be a multiple of 2^{settings.Depth} = {multiple}, so that every level halves it and the decoder doubles it back",
                                                nameof(settings));
            }

            return dimensions;
        }

        private int Filters(int level) => settings.BaseFilters * (int)Math.Pow(settings.FilterMultiplier, level);

        /// <summary>
        /// Whether level <paramref name="level"/> (the bottleneck is level <see cref="UNetSettings.Depth"/>) has self-attention
        /// </summary>
        private bool Attends(int level) => level > settings.Depth - settings.AttentionLevels;

        private void Add()
        {
            int depth = settings.Depth;
            for (int level = 0; level < depth; level++)
            {
                if (level > 0) Condition();
                Level(level);
                layers[^1].SaveAs = LevelName(level);
                Downsample(Filters(level));
            }

            Condition();
            Level(depth);
            if (settings.DropoutRate > 0) layers.Add(new DropoutLayerSettings(settings.DropoutRate));

            for (int level = depth - 1; level >= 0; level--)
            {
                Upsample(Filters(level));
                layers.Add(settings.SkipMerge == UNetSkipMerge.Concatenate
                    ? new ConcatenateSkipSettings { From = LevelName(level), SkipFirst = true }
                    : new AddSkipSettings { From = LevelName(level) });
                Condition();
                Level(level);
            }

            layers.Add(Convolution(settings.OutputChannels, 1, 1, settings.OutputActivationType, true));
        }

        /// <summary>
        /// The convolutions of a level with their normalizations, and its self-attention
        /// </summary>
        private void Level(int level)
        {
            int filters = Filters(level);
            for (int k = 0; k < settings.ConvolutionsPerLevel; k++) Normalized(filters, settings.KernelSize, 1);

            if (Attends(level))
            {
                layers.Add(new SelfAttentionLayerSettings
                {
                    Heads = settings.AttentionHeads,
                    NormalizationGroups = settings.Normalization == UNetNormalization.Group ? Groups(filters) : 0
                });
            }
        }

        /// <summary>
        /// A convolution followed by the normalization and the activation
        /// </summary>
        private void Normalized(int filters, int kernel, int stride)
        {
            ActivationTypes activation = settings.ActivationType;
            switch (settings.Normalization)
            {
                case UNetNormalization.Batch:
                    // the batch normalization subtracts every bias again
                    layers.Add(Convolution(filters, kernel, stride, ActivationTypes.Identity, false));
                    layers.Add(new BatchNormalizationLayerSettings { ActivationType = activation });
                    break;
                case UNetNormalization.Group:
                    layers.Add(Convolution(filters, kernel, stride, ActivationTypes.Identity, true));
                    layers.Add(new GroupNormalizationLayerSettings { Groups = Groups(filters), ActivationType = activation });
                    break;
                default:
                    layers.Add(Convolution(filters, kernel, stride, activation, true));
                    break;
            }
        }

        /// <summary>
        /// The largest number of groups up to <see cref="UNetSettings.NormalizationGroups"/> that divides the channels
        /// </summary>
        private int Groups(int channels)
        {
            int groups = Math.Min(settings.NormalizationGroups, channels);
            while (channels % groups != 0) groups--;
            return groups;
        }

        /// <summary>
        /// The conditioning channels of the input, averaged over the blocks of positions of the current level
        /// </summary>
        private void Condition()
        {
            if (settings.ConditioningChannels == 0) return;

            layers.Add(new ConcatenateSkipSettings
            {
                From = InputName,
                FirstChannel = settings.InputChannels - settings.ConditioningChannels,
                Channels = settings.ConditioningChannels,
                Alignment = SkipAlignment.AveragePool
            });
        }

        private void Downsample(int filters)
        {
            if (settings.Downsampling == UNetDownsampling.StridedConvolution)
            {
                Normalized(filters, 3, 2);
                return;
            }

            layers.Add(dimensions switch
            {
                1 => new Pooling1DLayerSettings { Type = PoolingType.Max, Size = 2 },
                2 => new PoolingLayerSettings { Type = PoolingType.Max, Size = 2 },
                _ => new Pooling3DLayerSettings { Type = PoolingType.Max }
            });
        }

        private void Upsample(int filters)
        {
            if (settings.Upsampling == UNetUpsampling.TransposedConvolution)
            {
                layers.Add(dimensions switch
                {
                    1 => new TransposedConvolutionLayerSettings { Filters = filters, KernelHeight = 1, KernelWidth = 2, Stride = 2, ActivationType = ActivationTypes.Identity },
                    2 => new TransposedConvolutionLayerSettings { Filters = filters, KernelHeight = 2, KernelWidth = 2, Stride = 2, ActivationType = ActivationTypes.Identity },
                    _ => new TransposedConvolution3DLayerSettings { Filters = filters, ActivationType = ActivationTypes.Identity }
                });
                return;
            }

            UpsamplingMode mode = settings.UpsamplingMode;
            layers.Add(dimensions switch
            {
                1 => new UpsamplingLayerSettings { ScaleHeight = 1, ScaleWidth = 2, Mode = mode == UpsamplingMode.Trilinear ? UpsamplingMode.Bilinear : mode },
                2 => new UpsamplingLayerSettings { ScaleHeight = 2, ScaleWidth = 2, Mode = mode == UpsamplingMode.Trilinear ? UpsamplingMode.Bilinear : mode },
                _ => new Upsampling3DLayerSettings { Mode = mode == UpsamplingMode.Bilinear ? UpsamplingMode.Trilinear : mode }
            });
            layers.Add(Convolution(filters, settings.KernelSize, 1, ActivationTypes.Identity, true));
        }

        private ConvolutionalLayerSettings Convolution(int filters, int kernel, int stride, ActivationTypes activation, bool bias)
        {
            int padding = kernel / 2;
            return dimensions switch
            {
                1 => new Convolution1DLayerSettings { Filters = filters, KernelSize = kernel, Stride = stride, Padding = padding, ActivationType = activation, UseBias = bias },
                2 => new ConvolutionLayerSettings { Filters = filters, KernelSize = kernel, Stride = stride, Padding = padding, ActivationType = activation, UseBias = bias },
                _ => new Convolution3DLayerSettings
                {
                    Filters = filters,
                    KernelDepth = kernel, KernelHeight = kernel, KernelWidth = kernel,
                    StrideDepth = stride, StrideHeight = stride, StrideWidth = stride,
                    PaddingDepth = padding, PaddingHeight = padding, PaddingWidth = padding,
                    ActivationType = activation,
                    UseBias = bias
                }
            };
        }
    }
}
