using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// The noise schedule of a diffusion model, by step t from 0 to T - 1 (step t of the papers, which count from 1, is
    /// index t - 1): β_t, α_t = 1 - β_t, ᾱ_t = α_0 · … · α_t and the variance of the posterior q(x_(t-1) | x_t, x₀),
    /// β̃_t = β_t (1 - ᾱ_(t-1)) / (1 - ᾱ_t), with ᾱ_(-1) = 1
    /// </summary>
    public interface IDiffusionSchedule
    {
        int Steps { get; }

        NoiseScheduleType Type { get; }

        IReadOnlyList<double> Betas { get; }

        IReadOnlyList<double> Alphas { get; }

        IReadOnlyList<double> AlphaBars { get; }

        IReadOnlyList<double> PosteriorVariances { get; }
    }

    /// <summary>
    /// Denoising diffusion model built by <c>NetworkFactory.BuildDiffusion</c>: training noises samples,
    /// x_t = √ᾱ_t x₀ + √(1 - ᾱ_t) ε with a step t drawn uniformly and ε from N(0, I), and teaches the denoiser to predict
    /// ε (or v, or x₀) with the mean squared error. Sampling starts from pure noise and removes it step by step, by DDPM
    /// ancestral sampling over every step or by DDIM over a few. Labels are class indexes from 0 for a conditional
    /// model; null asks for the unconditional prediction
    /// </summary>
    public interface IDiffusionModel
    {
        IVectorNetwork Denoiser { get; }

        IDiffusionSchedule Schedule { get; }

        /// <summary>
        /// Values of a sample: the outputs of the denoiser
        /// </summary>
        int SampleSize { get; }

        int TimeEmbeddingSize { get; }

        /// <summary>
        /// Classes of a conditional model; 0 for an unconditional one
        /// </summary>
        int Classes { get; }

        DiffusionPrediction Prediction { get; }

        /// <summary>
        /// Probability that training drops the label; see <see cref="DiffusionSettings.ConditionDropout"/>
        /// </summary>
        float ConditionDropout { get; set; }

        /// <summary>
        /// Clip of the predicted clean samples while sampling; 0 for none
        /// </summary>
        float SampleClip { get; set; }

        /// <summary>
        /// Threads of the steps of matrix and convolutional denoisers; null for the defaults
        /// </summary>
        BatchOptions BatchOptions { get; set; }

        /// <summary>
        /// The sinusoidal embedding of step t
        /// </summary>
        Quad[] TimeEmbedding(int step);

        /// <summary>
        /// x_t = √ᾱ_t x₀ + √(1 - ᾱ_t) ε, a draw from q(x_t | x₀) for the noise ε
        /// </summary>
        Quad[] AddNoise(Quad[] sample, int step, Quad[] noise);

        /// <summary>
        /// The noise ε the denoiser sees in x_t (converted from v or x₀ for those predictions). With a label and a
        /// guidance scale w other than 1, classifier-free guidance: ε_unconditional + w (ε_conditional - ε_unconditional)
        /// </summary>
        Quad[] PredictNoise(Quad[] noisy, int step, int? label = null, float guidanceScale = 1);

        /// <summary>
        /// One step of the denoiser on the samples, each noised at its own random step; returns the mean squared error
        /// of the predictions before the step
        /// </summary>
        Quad TrainBatch(IReadOnlyList<Quad[]> samples, IReadOnlyList<int> labels = null);

        /// <summary>
        /// Trains on the data for the epochs of <paramref name="options"/>, one <see cref="TrainBatch"/> per batch;
        /// returns the loss of every epoch
        /// </summary>
        IReadOnlyList<DiffusionEpochResult> Fit(IReadOnlyList<Quad[]> data, DiffusionTrainingOptions options = null, IReadOnlyList<int> labels = null);

        /// <summary>
        /// DDPM ancestral sampling over all T steps: x_(t-1) = μ̃_t(x_t, x̂₀) + √β̃_t z
        /// </summary>
        Quad[][] Sample(int count, int? label = null, float guidanceScale = 1);

        /// <summary>
        /// DDIM sampling (Song et al. 2021) over <paramref name="steps"/> evenly spaced steps; η 0 is deterministic given
        /// the starting noise, η 1 adds as much noise as DDPM
        /// </summary>
        Quad[][] SampleDdim(int count, int steps, float eta = 0, int? label = null, float guidanceScale = 1);
    }
}
