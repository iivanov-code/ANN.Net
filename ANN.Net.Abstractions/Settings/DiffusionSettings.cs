using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A denoising diffusion model (DDPM, Ho et al. 2020) around a denoiser network. The denoiser reads the noisy sample
    /// x_t followed by the sinusoidal embedding of the step t (<see cref="TimeEmbeddingSize"/> values) and, for a
    /// conditional model, the one-hot label (<see cref="Classes"/> values), and predicts the noise (or
    /// <see cref="Prediction"/>) for the sample: its output size is the sample size. Every conditioning value is given
    /// once for vector data (a matrix network whose input is the sample concatenated with the embeddings) or repeated
    /// over a whole channel of a convolutional denoiser, whose input then has
    /// <see cref="TimeEmbeddingSize"/> + <see cref="Classes"/> more channels than the images: its input size is the
    /// sample size + (embedding values) · (values per channel)
    /// </summary>
    public class DiffusionSettings
    {
        public IVectorNetwork Denoiser { get; set; }

        /// <summary>
        /// Diffusion steps T
        /// </summary>
        public int Steps { get; set; } = 1000;

        public NoiseScheduleType Schedule { get; set; } = NoiseScheduleType.Linear;

        /// <summary>
        /// β of the first step of the <see cref="NoiseScheduleType.Linear"/> schedule
        /// </summary>
        public float BetaStart { get; set; } = 1e-4f;

        /// <summary>
        /// β of the last step of the <see cref="NoiseScheduleType.Linear"/> schedule; with fewer steps than 1000 a larger
        /// value lets the noise still cover the data at the end (ᾱ_T near 0)
        /// </summary>
        public float BetaEnd { get; set; } = 0.02f;

        /// <summary>
        /// Offset s of the <see cref="NoiseScheduleType.Cosine"/> schedule
        /// </summary>
        public float CosineOffset { get; set; } = 0.008f;

        /// <summary>
        /// Values of the sinusoidal step embedding (Vaswani et al. 2017): sines and then cosines of t · 10000^(-i / half);
        /// even, at least 2
        /// </summary>
        public int TimeEmbeddingSize { get; set; } = 16;

        /// <summary>
        /// Classes of a conditional model, whose denoiser also reads the one-hot label; 0 (the default) for an
        /// unconditional one
        /// </summary>
        public int Classes { get; set; }

        /// <summary>
        /// Probability that training drops the label (all one-hot values 0), so the same denoiser also learns the
        /// unconditional prediction that classifier-free guidance (Ho and Salimans 2022) needs
        /// </summary>
        public float ConditionDropout { get; set; } = 0.1f;

        public DiffusionPrediction Prediction { get; set; } = DiffusionPrediction.Noise;

        /// <summary>
        /// Sampling clips every predicted clean sample x₀ to [-clip, clip], as for images scaled to [-1, 1]; 0 (the
        /// default) does not clip
        /// </summary>
        public float SampleClip { get; set; }

        /// <summary>
        /// Threads of the steps of matrix and convolutional denoisers
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// Seed of the steps, noise and dropped labels of training and of the noise of sampling; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
