namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How the noise variances β of a diffusion model grow over its steps
    /// </summary>
    public enum NoiseScheduleType
    {
        /// <summary>
        /// β grows linearly from <c>BetaStart</c> to <c>BetaEnd</c>, as in DDPM (Ho et al. 2020: 10⁻⁴ to 0.02 over
        /// 1000 steps)
        /// </summary>
        Linear = 0,

        /// <summary>
        /// Nichol and Dhariwal 2021: ᾱ(t) = f(t) / f(0) with f(t) = cos²((t / T + s) / (1 + s) · π / 2), and β clipped to
        /// at most 0.999. It destroys information more evenly than the linear schedule, which helps with few steps and
        /// small images
        /// </summary>
        Cosine = 1
    }
}
