namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// The losses a generative adversarial network trains its discriminator and its generator with. d is the raw
    /// output of the discriminator: a logit for <see cref="NonSaturating"/> and <see cref="Minimax"/> (σ(d) is the
    /// probability that the sample is real), a score for the others
    /// </summary>
    public enum GanLossType
    {
        /// <summary>
        /// Goodfellow et al. 2014: the discriminator minimises the binary cross entropy of real (label 1) and generated
        /// (label 0) samples, softplus(-d_real) + softplus(d_fake); the generator minimises -ln σ(d_fake), the
        /// "non-saturating" loss, which gives strong gradients while the discriminator still wins easily
        /// </summary>
        NonSaturating = 0,

        /// <summary>
        /// The discriminator as in <see cref="NonSaturating"/>; the generator minimises ln(1 - σ(d_fake)), the original
        /// minimax game, whose gradients vanish while the discriminator rejects the generated samples confidently
        /// </summary>
        Minimax = 1,

        /// <summary>
        /// Least-squares GAN (Mao et al. 2017): the discriminator minimises ½ (d_real - 1)² + ½ d_fake², the generator
        /// ½ (d_fake - 1)²
        /// </summary>
        LeastSquares = 2,

        /// <summary>
        /// Hinge loss (Lim and Ye 2017, used by SAGAN and BigGAN): the discriminator minimises max(0, 1 - d_real) +
        /// max(0, 1 + d_fake), the generator -d_fake
        /// </summary>
        Hinge = 3,

        /// <summary>
        /// Wasserstein GAN (Arjovsky et al. 2017): the critic minimises d_fake - d_real and its weights are clipped to
        /// ±<c>WeightClip</c> after every step, which keeps it Lipschitz; the generator minimises -d_fake. Train the
        /// critic several times per generator step (<c>DiscriminatorSteps</c> 5) with RMSprop or a small learning rate.
        /// The gradient penalty of WGAN-GP needs the gradient of a gradient and is not available
        /// </summary>
        Wasserstein = 4
    }
}
