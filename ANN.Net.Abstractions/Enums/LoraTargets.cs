using System;

namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// The weight matrices that low-rank adaptation (LoRA) adapts
    /// </summary>
    [Flags]
    public enum LoraTargets
    {
        None = 0,

        /// <summary>
        /// Query projection of every attention (self- and cross-attention)
        /// </summary>
        Query = 1,

        /// <summary>
        /// Key projection of every attention; in latent attention the up-projection of the keys from the latent
        /// </summary>
        Key = 2,

        /// <summary>
        /// Value projection of every attention; in latent attention the up-projection of the values from the latent
        /// </summary>
        Value = 4,

        /// <summary>
        /// Output projection that mixes the heads of every attention
        /// </summary>
        AttentionOutput = 8,

        /// <summary>
        /// The four projections of every attention
        /// </summary>
        Attention = Query | Key | Value | AttentionOutput,

        /// <summary>
        /// The matrices of every feed-forward sub-layer: expansion and contraction, the gate, up and down projections of
        /// a gated (SwiGLU, GeGLU) one, and those of every expert of a mixture of experts (the router stays as it is)
        /// </summary>
        FeedForward = 16,

        /// <summary>
        /// The output projection of a transformer; the output layer of a matrix or convolutional network
        /// </summary>
        Head = 32,

        /// <summary>
        /// The input projections of a transformer (the source and decoder input projections of an encoder-decoder)
        /// </summary>
        Embedding = 64,

        /// <summary>
        /// The hidden dense layers of matrix and convolutional networks (not their output layer, see <see cref="Head"/>)
        /// </summary>
        Dense = 128,

        All = Attention | FeedForward | Head | Embedding | Dense
    }

    /// <summary>
    /// How the down-projection A of a LoRA adapter is drawn; the up-projection B always starts at zero, so the adapted
    /// network starts out computing exactly what the base network computes
    /// </summary>
    public enum LoraInitialization
    {
        /// <summary>
        /// Kaiming uniform with a = √5, U(-1/√fan-in, 1/√fan-in), as PyTorch initializes linear layers and PEFT the
        /// LoRA A matrix
        /// </summary>
        Kaiming = 0,

        /// <summary>
        /// Normal distribution with standard deviation 1 / rank
        /// </summary>
        Gaussian = 1
    }
}
