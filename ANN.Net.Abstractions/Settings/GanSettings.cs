using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A generative adversarial network made of two vector networks. The generator turns a latent vector (followed by
    /// the one-hot label of a conditional GAN) into a sample; the discriminator turns a sample (followed by the label)
    /// into one raw score, without a sigmoid. The discriminator must be a matrix, convolutional or nested network of
    /// those, since the generator learns through its input gradient without changing it; the generator may be any
    /// vector network
    /// </summary>
    public class GanSettings
    {
        /// <summary>
        /// Takes <c>LatentSize</c> + <see cref="Classes"/> values and gives the sample; the latent size is its input size
        /// minus <see cref="Classes"/>. For images, a convolutional network with transposed convolutions and
        /// <c>OutputDimension</c> 0 (a DCGAN generator)
        /// </summary>
        public IVectorNetwork Generator { get; set; }

        /// <summary>
        /// Takes a sample and gives one score (identity output activation). In a conditional GAN the label follows the
        /// sample: every one of the <see cref="Classes"/> one-hot values once for a vector, or as a whole extra channel of
        /// a convolutional discriminator whose input has <see cref="Classes"/> more channels than the images
        /// </summary>
        public IVectorNetwork Discriminator { get; set; }

        /// <summary>
        /// Classes of a conditional GAN (Mirza and Osindero 2014), whose generator and discriminator both read the
        /// one-hot label; 0 (the default) for an unconditional GAN
        /// </summary>
        public int Classes { get; set; }

        public GanLossType LossType { get; set; } = GanLossType.NonSaturating;

        public LatentDistribution LatentDistribution { get; set; } = LatentDistribution.Normal;

        /// <summary>
        /// Discriminator steps, each on its own batch of real samples, per generator step; 5 is usual for
        /// <see cref="GanLossType.Wasserstein"/>
        /// </summary>
        public int DiscriminatorSteps { get; set; } = 1;

        /// <summary>
        /// Learning rate set on every optimizer of the generator when the GAN is built; null keeps the rates the
        /// optimizers have. With <see cref="DiscriminatorLearningRate"/> it gives the two time-scale update rule (TTUR,
        /// Heusel et al. 2017), usually with a discriminator rate several times the generator's
        /// </summary>
        public float? GeneratorLearningRate { get; set; }

        /// <summary>
        /// Learning rate set on every optimizer of the discriminator when the GAN is built; null keeps the rates the
        /// optimizers have
        /// </summary>
        public float? DiscriminatorLearningRate { get; set; }

        /// <summary>
        /// One-sided label smoothing (Salimans et al. 2016): the discriminator learns the label 1 - smoothing for real
        /// samples instead of 1 (<see cref="GanLossType.NonSaturating"/>, <see cref="GanLossType.Minimax"/> and
        /// <see cref="GanLossType.LeastSquares"/>), for example 0.1. In [0, 1)
        /// </summary>
        public float RealLabelSmoothing { get; set; }

        /// <summary>
        /// The weights of a <see cref="GanLossType.Wasserstein"/> critic are clipped to [-clip, clip] after every step
        /// </summary>
        public float WeightClip { get; set; } = 0.01f;

        /// <summary>
        /// Threads of the steps of matrix and convolutional networks
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// Seed of the latent vectors and labels the GAN draws; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
