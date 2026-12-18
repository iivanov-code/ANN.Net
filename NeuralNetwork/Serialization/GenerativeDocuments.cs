using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// A generative adversarial network: its settings and both networks as <c>NetworkSerializer</c> saves them
    /// </summary>
    internal sealed class GanDocument
    {
        public NetworkDocument Generator { get; set; }

        public NetworkDocument Discriminator { get; set; }

        public int Classes { get; set; }

        public GanLossType LossType { get; set; }

        public LatentDistribution LatentDistribution { get; set; }

        public int DiscriminatorSteps { get; set; }

        public float RealLabelSmoothing { get; set; }

        public float WeightClip { get; set; }
    }

    /// <summary>
    /// A diffusion model: the settings of its schedule and conditioning, and the denoiser as <c>NetworkSerializer</c>
    /// saves it
    /// </summary>
    internal sealed class DiffusionDocument
    {
        public NetworkDocument Denoiser { get; set; }

        public int Steps { get; set; }

        public NoiseScheduleType Schedule { get; set; }

        public float BetaStart { get; set; }

        public float BetaEnd { get; set; }

        public float CosineOffset { get; set; }

        public int TimeEmbeddingSize { get; set; }

        public int Classes { get; set; }

        public float ConditionDropout { get; set; }

        public DiffusionPrediction Prediction { get; set; }

        public float SampleClip { get; set; }
    }
}
