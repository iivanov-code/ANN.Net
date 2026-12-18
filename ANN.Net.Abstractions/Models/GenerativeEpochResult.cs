namespace ANN.Net.Abstractions.Models
{
    /// <summary>
    /// One epoch of the training of a generative adversarial network: the mean losses of its steps
    /// </summary>
    public sealed class GanEpochResult
    {
        /// <summary>
        /// 1 for the first epoch
        /// </summary>
        public int Epoch { get; init; }

        /// <summary>
        /// Mean loss of the discriminator steps, before each step
        /// </summary>
        public Quad DiscriminatorLoss { get; init; }

        /// <summary>
        /// Mean loss of the generator steps, before each step; 0 when the epoch had none
        /// </summary>
        public Quad GeneratorLoss { get; init; }

        public int DiscriminatorSteps { get; init; }

        public int GeneratorSteps { get; init; }
    }

    /// <summary>
    /// One epoch of the training of a diffusion model
    /// </summary>
    public sealed class DiffusionEpochResult
    {
        /// <summary>
        /// 1 for the first epoch
        /// </summary>
        public int Epoch { get; init; }

        /// <summary>
        /// Mean squared error of the predictions of the epoch's batches, before each step
        /// </summary>
        public Quad Loss { get; init; }

        public int Steps { get; init; }
    }
}
