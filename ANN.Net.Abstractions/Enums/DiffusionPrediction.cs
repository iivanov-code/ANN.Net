namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// What the denoiser of a diffusion model learns to predict from the noisy sample x_t = √ᾱ x₀ + √(1 - ᾱ) ε
    /// </summary>
    public enum DiffusionPrediction
    {
        /// <summary>
        /// The noise ε, as in DDPM (Ho et al. 2020)
        /// </summary>
        Noise = 0,

        /// <summary>
        /// The velocity v = √ᾱ ε - √(1 - ᾱ) x₀ (Salimans and Ho 2022), which stays well scaled at both ends of the
        /// schedule
        /// </summary>
        Velocity = 1,

        /// <summary>
        /// The clean sample x₀
        /// </summary>
        Sample = 2
    }
}
