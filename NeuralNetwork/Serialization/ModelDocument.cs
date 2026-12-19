using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// The header of a trainable model file: what to build and the state besides the tensors, whose values follow the
    /// header in binary form
    /// </summary>
    internal sealed class ModelDocument
    {
        public string Kind { get; set; }

        public TransformerSettings Transformer { get; set; }

        public EncoderDecoderSettings EncoderDecoder { get; set; }

        public GraphNeuralNetworkSettings GraphNeuralNetwork { get; set; }

        public RecurrentNetworkSettings Recurrent { get; set; }

        public Word2VecSettings Word2Vec { get; set; }

        /// <summary>
        /// A fastText network, with its vocabulary in <see cref="Words"/>
        /// </summary>
        public FastTextSettings FastText { get; set; }

        /// <summary>
        /// The vocabulary of a fastText network; the position of a word is its token id
        /// </summary>
        public List<string> Words { get; set; }

        public BpeTokenizerSettings Tokenizer { get; set; }

        /// <summary>
        /// A WordPiece, unigram or SentencePiece tokenizer, or one loaded from the files of another library
        /// </summary>
        public SubwordTokenizerDocument SubwordTokenizer { get; set; }

        public LanguageModelSettings LanguageModel { get; set; }

        /// <summary>
        /// A generative adversarial network with its generator and discriminator
        /// </summary>
        public GanDocument Gan { get; set; }

        /// <summary>
        /// A diffusion model with its denoiser
        /// </summary>
        public DiffusionDocument Diffusion { get; set; }

        /// <summary>
        /// The merges a tokenizer learned, in order, as pairs of token ids
        /// </summary>
        public List<int[]> Merges { get; set; }

        public bool? Training { get; set; }

        public List<DropoutPositionDocument> Dropouts { get; set; }

        public RandomDocument Random { get; set; }

        /// <summary>
        /// Tensors of this model (not of its parts) in the binary block
        /// </summary>
        public int Tensors { get; set; }

        /// <summary>
        /// Indexes of the frozen tensors of this model; null when every tensor trains
        /// </summary>
        public List<int> FrozenTensors { get; set; }

        /// <summary>
        /// The LoRA adapters of a transformer, whose tensors are among <see cref="Tensors"/>
        /// </summary>
        public ANN.Net.Abstractions.Settings.LoraSettings Lora { get; set; }

        /// <summary>
        /// The bottleneck adapters of a transformer, whose tensors are among <see cref="Tensors"/>
        /// </summary>
        public ANN.Net.Abstractions.Settings.AdapterSettings Adapters { get; set; }

        /// <summary>
        /// The parts of a language model
        /// </summary>
        public ModelDocument TokenizerModel { get; set; }

        public ModelDocument Network { get; set; }

        public ModelDocument Embeddings { get; set; }
    }

    internal sealed class DropoutPositionDocument
    {
        public ulong Seed { get; set; }

        public ulong Position { get; set; }

        /// <summary>
        /// Positions of the training replicas of mini-batches, by replica; null before the first batch
        /// </summary>
        public List<ulong> Replicas { get; set; }
    }

    internal sealed class RandomDocument
    {
        public int Seed { get; set; }

        public long Draws { get; set; }
    }
}
