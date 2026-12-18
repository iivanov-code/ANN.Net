using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// Generative adversarial network (Goodfellow et al. 2014) built by <c>NetworkFactory.BuildGan</c>: a generator that
    /// turns random latent vectors into samples and a discriminator that learns to tell them from real samples, while
    /// the generator learns to fool it. A discriminator step trains the discriminator on a batch of real samples and as
    /// many generated ones and leaves the generator unchanged; a generator step passes the gradient of the generator
    /// loss back through the discriminator, which stays unchanged (its weights and its optimizers), into the generator.
    /// Labels are class indexes from 0 for a conditional GAN, otherwise null
    /// </summary>
    public interface IGenerativeAdversarialNetwork
    {
        IVectorNetwork Generator { get; }

        IVectorNetwork Discriminator { get; }

        int LatentSize { get; }

        /// <summary>
        /// Values of a sample: the outputs of the generator
        /// </summary>
        int SampleSize { get; }

        /// <summary>
        /// Classes of a conditional GAN; 0 for an unconditional one
        /// </summary>
        int Classes { get; }

        GanLossType LossType { get; }

        LatentDistribution LatentDistribution { get; }

        /// <summary>
        /// Discriminator steps per generator step in <see cref="Fit"/>
        /// </summary>
        int DiscriminatorSteps { get; set; }

        /// <summary>
        /// One-sided label smoothing of the real samples, in [0, 1); see <see cref="GanSettings.RealLabelSmoothing"/>
        /// </summary>
        float RealLabelSmoothing { get; set; }

        /// <summary>
        /// Clip of the weights of a Wasserstein critic
        /// </summary>
        float WeightClip { get; set; }

        /// <summary>
        /// Threads of the steps of matrix and convolutional networks; null for the defaults
        /// </summary>
        BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// A latent vector from <see cref="LatentDistribution"/>
        /// </summary>
        Quad[] SampleLatent();

        /// <summary>
        /// The generator's sample for a latent vector (and a label in a conditional GAN)
        /// </summary>
        Quad[] Generate(Quad[] latent, int? label = null);

        /// <summary>
        /// <paramref name="count"/> samples from new latent vectors; a conditional GAN draws a random label for each
        /// when <paramref name="label"/> is null
        /// </summary>
        Quad[][] Generate(int count, int? label = null);

        /// <summary>
        /// The raw output of the discriminator for a sample: a logit for the cross-entropy losses, a score for the
        /// others
        /// </summary>
        Quad Discriminate(Quad[] sample, int? label = null);

        /// <summary>
        /// One discriminator step on the real samples and as many new generated ones (with the same labels in a
        /// conditional GAN). Returns the discriminator loss before the step: the mean over the real samples plus the mean
        /// over the generated ones
        /// </summary>
        Quad TrainDiscriminator(IReadOnlyList<Quad[]> real, IReadOnlyList<int> labels = null);

        /// <summary>
        /// One generator step on <paramref name="count"/> new latent vectors (with <paramref name="labels"/>, or random
        /// labels, in a conditional GAN). Returns the mean generator loss before the step
        /// </summary>
        Quad TrainGenerator(int count, IReadOnlyList<int> labels = null);

        /// <summary>
        /// Trains on the data for the epochs of <paramref name="options"/>: every batch is a discriminator step, and every
        /// <see cref="DiscriminatorSteps"/>-th one is followed by a generator step on as many samples (with the batch's
        /// labels). Returns the losses of every epoch
        /// </summary>
        IReadOnlyList<GanEpochResult> Fit(IReadOnlyList<Quad[]> data, GanTrainingOptions options = null, IReadOnlyList<int> labels = null);
    }
}
