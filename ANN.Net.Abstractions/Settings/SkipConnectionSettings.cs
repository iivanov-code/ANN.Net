using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Merges the values a layer before kept under <see cref="From"/> (see <see cref="ConvolutionalLayerSettings.SaveAs"/>
    /// and <see cref="ConvolutionalNetworkSettings.SaveInputAs"/>) into the values of the layer right before this one: the
    /// skip connections between the resolutions of a U-Net or a feature pyramid. The saved values are first fitted to
    /// the positions of the current ones (<see cref="Alignment"/>) and may be limited to some of their channels
    /// (<see cref="FirstChannel"/>, <see cref="Channels"/>). The gradient flows both back into the layer before and into
    /// the layer that saved the values, added up over all merges that read them. It works on 1-D, 2-D and 3-D values
    /// </summary>
    public abstract class SkipMergeSettings : ConvolutionalLayerSettings
    {
        /// <summary>
        /// Name of the saved values
        /// </summary>
        public string From { get; set; }

        public SkipAlignment Alignment { get; set; } = SkipAlignment.Exact;

        /// <summary>
        /// First channel of the saved values that is merged
        /// </summary>
        public int FirstChannel { get; set; }

        /// <summary>
        /// Number of channels of the saved values that are merged, from <see cref="FirstChannel"/>; 0 (the default) takes
        /// all of them from there on
        /// </summary>
        public int Channels { get; set; }

        /// <summary>
        /// Activation of the merged values
        /// </summary>
        public ActivationTypes ActivationType { get; set; } = ActivationTypes.Identity;
    }

    /// <summary>
    /// Concatenates the channels of the saved values to the current ones, as the decoder of a U-Net (Ronneberger et al.
    /// 2015) takes the features of the encoder level of the same resolution: the output has the channels of both
    /// </summary>
    public class ConcatenateSkipSettings : SkipMergeSettings
    {
        /// <summary>
        /// Whether the saved channels come before the current ones (torch.cat([skip, x], 1)); by default they follow them
        /// </summary>
        public bool SkipFirst { get; set; }
    }

    /// <summary>
    /// Adds the saved values to the current ones, which need as many channels, as LinkNet and feature pyramid networks
    /// merge their levels, or as a residual connection over any layers
    /// </summary>
    public class AddSkipSettings : SkipMergeSettings
    {
    }
}
