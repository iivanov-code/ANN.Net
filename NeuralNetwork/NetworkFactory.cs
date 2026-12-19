using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Collections;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Interfaces.Neurons;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Abstractions.Spiking;
using ANN.Net.Embeddings;
using ANN.Net.LanguageModels;
using ANN.Net.Tokenizers;
using ANN.Net.Transformers;

namespace ANN.Net
{
    public static class NetworkFactory
    {
        public static INetwork BuildFFN(NetworkSettings settings, RecurrentLayerSettings hiddenSettings = null)
        {
            return BuildFFN(settings, null, hiddenSettings);
        }

        internal static INetwork BuildFFN(NetworkSettings settings, IEnumerable<INeuron> additionalInputs = null, RecurrentLayerSettings hiddenSettings = null)
        {
            return BuildFFN(settings, additionalInputs, hiddenSettings == null ? null : new[] { hiddenSettings });
        }

        /// <summary>
        /// Builds a fully connected network with any number of hidden layer descriptions in order
        /// </summary>
        internal static INetwork BuildFFN(NetworkSettings settings, IEnumerable<INeuron> additionalInputs, RecurrentLayerSettings[] hiddenSettings)
        {
            using System.IDisposable seed = Utils.NetworkUtils.SeedRandom(settings.Seed);
            Network ffn = new Network(settings);
            NetworkBuilder builder = NetworkBuilder.Create();

            ffn.InputNeurons = builder.BuildInputNeurons(settings.InputSettings);
            ILayer<INeuron> prevLayer;
            if (hiddenSettings != null && hiddenSettings.Length > 0)
            {
                ffn.HiddenLayers = builder.BuildHiddenLayers(ffn.InputNeurons.AsLayerOf<INeuron>(),
                                                             settings.IdentityGenerator,
                                                             hiddenSettings,
                                                             ffn.Optimizers);
            }

            if (ffn.HiddenLayers != null && ffn.HiddenLayers.Count > 0)
            {
                prevLayer = ffn.HiddenLayers.Last().AsLayerOf<INeuron>();
            }
            else
            {
                prevLayer = ffn.InputNeurons.AsLayerOf<INeuron>();
            }

            if (additionalInputs != null)
                prevLayer = new Layer<INeuron>(prevLayer.Concat(additionalInputs));

            ffn.OutputNeurons = builder.BuildOutputNeurons(prevLayer,
                                                           settings.IdentityGenerator,
                                                           settings.OutputSettings,
                                                           !settings.OutputApplySoftMax,
                                                           ffn.Optimizers);
            return ffn;
        }

        /// <summary>
        /// Builds the fully connected network <see cref="BuildFFN(NetworkSettings, RecurrentLayerSettings)"/> builds,
        /// with one weight matrix per layer instead of neuron and synapse objects. With the same settings and
        /// <see cref="NetworkSettings.Seed"/> it starts from the same weights and computes and trains bit-identically,
        /// using a fraction of the memory and time. Hidden layers must be fully connected layers of normal neurons
        /// </summary>
        public static IMatrixNetwork BuildMatrixFFN(NetworkSettings settings, params RecurrentLayerSettings[] hiddenSettings)
        {
            return Matrix.MatrixNetwork.Build(settings, hiddenSettings);
        }

        /// <summary>
        /// Converts a fully connected network of <see cref="BuildFFN(NetworkSettings, RecurrentLayerSettings)"/> into a
        /// matrix network with the same weights, optimizer types and learning rates. The state of optimizers such as Adam
        /// starts afresh
        /// </summary>
        public static IMatrixNetwork ToMatrix(INetwork network)
        {
            ArgumentNullException.ThrowIfNull(network);

            return network switch
            {
                IMatrixNetwork matrix => matrix,
                Network layered => Matrix.MatrixNetwork.FromNetwork(layered),
                _ => throw new NotSupportedException($"A {network.GetType().Name} cannot be converted to a matrix network")
            };
        }

        /// <summary>
        /// Builds a network of networks: every node holds a whole network (matrix, neuron, graph, convolutional,
        /// transformer through <see cref="AsVectorNetwork(ISequenceNetwork, int)"/>, or another nested network) that
        /// takes a vector and gives a vector. Backpropagation trains the networks of all nodes together
        /// </summary>
        public static INestedNetwork BuildNested(NestedNetworkSettings settings)
        {
            return Nested.NestedNetwork.Build(settings);
        }

        /// <summary>
        /// Builds a self-organizing map (Kohonen 1982): a grid of prototypes that learns, without labels, to place similar
        /// inputs on neighbouring nodes, for clustering, visualizing and quantizing data
        /// </summary>
        public static ISelfOrganizingMap BuildSelfOrganizingMap(SelfOrganizingMapSettings settings)
        {
            return Maps.SelfOrganizingMap.Build(settings);
        }

        /// <summary>
        /// Builds a classic Hopfield network (Hopfield 1982): an associative memory that stores patterns of -1 and 1 in
        /// one go and recalls the stored pattern nearest to a noisy or partial cue
        /// </summary>
        public static IHopfieldNetwork BuildHopfieldNetwork(HopfieldNetworkSettings settings)
        {
            return Hopfield.HopfieldNetwork.Build(settings);
        }

        /// <summary>
        /// Builds a modern Hopfield network (Ramsauer et al. 2020): a dense associative memory of real-valued patterns
        /// that retrieves with the update of attention and stores exponentially many patterns
        /// </summary>
        public static IModernHopfieldNetwork BuildModernHopfieldNetwork(ModernHopfieldNetworkSettings settings)
        {
            return Hopfield.ModernHopfieldNetwork.Build(settings);
        }

        /// <summary>
        /// Builds a trainable Hopfield layer: a vector network that retrieves from stored patterns which learn by
        /// backpropagation
        /// </summary>
        public static IHopfieldLayer BuildHopfieldLayer(HopfieldLayerSettings settings)
        {
            return Hopfield.HopfieldLayer.Build(settings);
        }

        /// <summary>
        /// Builds a restricted Boltzmann machine: an energy-based model of visible and hidden units, trained without labels
        /// by contrastive divergence, which generates and fills in data and gives features for other networks
        /// </summary>
        public static IRestrictedBoltzmannMachine BuildRestrictedBoltzmannMachine(RestrictedBoltzmannMachineSettings settings)
        {
            return Boltzmann.RestrictedBoltzmannMachine.Build(settings);
        }

        /// <summary>
        /// Builds a mixture of experts (Shazeer et al. 2017): a gate network scores the experts, the best
        /// <see cref="MixtureOfExpertsSettings.ExpertsPerInput"/> of them run, and their outputs are added with their
        /// gates as weights. Gate and experts are vector networks of any kind
        /// </summary>
        public static IMixtureOfExpertsNetwork BuildMixtureOfExperts(MixtureOfExpertsSettings settings)
        {
            return Experts.MixtureOfExpertsNetwork.Build(settings);
        }

        /// <summary>
        /// Builds a variational autoencoder (Kingma and Welling 2014) from an encoder that gives the means and the
        /// log-variances of the latent values and a decoder that turns latent values into the output
        /// </summary>
        public static IVariationalAutoencoder BuildVariationalAutoencoder(VariationalAutoencoderSettings settings)
        {
            return Nested.VariationalAutoencoder.Build(settings);
        }

        /// <summary>
        /// The sampling step of a variational autoencoder as a node for nested networks of any shape, for example a
        /// conditional VAE whose decoder also reads a label; <see cref="BuildVariationalAutoencoder"/> builds the plain one
        /// </summary>
        /// <param name="kullbackLeiblerWeight">Weight of the Kullback-Leibler divergence in the loss the networks before the
        /// sampler learn from</param>
        /// <param name="seed">Seed of the noise; random when null</param>
        public static ILatentSampler BuildLatentSampler(int latentSize, float kullbackLeiblerWeight = 1, int? seed = null)
        {
            return new Nested.LatentSampler(latentSize, kullbackLeiblerWeight, seed);
        }

        /// <summary>
        /// Builds a generative adversarial network from a generator and a discriminator; see
        /// <see cref="IGenerativeAdversarialNetwork"/>. The discriminator must be a matrix or convolutional network (or a
        /// nested network of those), the generator any vector network
        /// </summary>
        public static IGenerativeAdversarialNetwork BuildGan(GanSettings settings)
        {
            return new Generative.GenerativeAdversarialNetwork(settings);
        }

        /// <summary>
        /// Builds a denoising diffusion model around a denoiser network; see <see cref="IDiffusionModel"/>
        /// </summary>
        public static IDiffusionModel BuildDiffusion(DiffusionSettings settings)
        {
            return new Generative.DiffusionModel(settings);
        }

        /// <summary>
        /// The network as a vector network for a node of a nested network. Networks of <see cref="BuildFFN(NetworkSettings, RecurrentLayerSettings)"/>,
        /// <see cref="BuildMatrixFFN"/>, <see cref="BuildGraph"/>, <see cref="BuildConvolutional"/> and <see cref="BuildNested"/> are vector networks
        /// </summary>
        public static IVectorNetwork AsVectorNetwork(INetwork network)
        {
            ArgumentNullException.ThrowIfNull(network);
            return network as IVectorNetwork ?? throw new NotSupportedException($"A {network.GetType().Name} cannot pass gradients and cannot be inside a nested network");
        }

        /// <summary>
        /// A transformer as a vector network for sequences of <paramref name="sequenceLength"/> tokens: the vectors in
        /// and out hold the tokens one after the other
        /// </summary>
        public static IVectorNetwork AsVectorNetwork(ISequenceNetwork network, int sequenceLength)
        {
            ArgumentNullException.ThrowIfNull(network);
            if (network is not TransformerNetwork transformer) throw new NotSupportedException($"A {network.GetType().Name} cannot be inside a nested network");
            return new Nested.SequenceVectorNetwork(transformer, sequenceLength);
        }

        /// <summary>
        /// Builds a feed-forward network with an arbitrary acyclic topology, such as the phenotype of a NEAT genome.
        /// Disabled connections and every neuron that is not on a path from an input to an output are left out
        /// </summary>
        public static IGraphNetwork BuildGraph(GraphNetworkSettings settings)
        {
            return GraphNetwork.Build(settings);
        }

        /// <summary>
        /// Builds a Kolmogorov-Arnold network (Liu et al. 2024) as a graph network: every edge between two layers learns
        /// a function of one variable, a weighted base function plus a weighted sum of basis functions on a grid, and
        /// every node adds up its incoming edges. <see cref="IKanNetwork.EvaluateEdge"/> reads the learned functions
        /// </summary>
        public static IKanNetwork BuildKan(KanSettings settings)
        {
            (GraphNetworkSettings graph, Kan.KanLayout layout) = Kan.KanLayout.Build(settings);
            return Kan.KanNetwork.Create(GraphNetwork.Build(graph), layout);
        }

        /// <summary>
        /// The graph <see cref="BuildKan"/> builds, with its starting weights: to change it before building it with
        /// <see cref="BuildGraph"/>, or to evaluate it with <c>NetworkCompactor.CompactGraph</c>
        /// </summary>
        public static GraphNetworkSettings KanGraph(KanSettings settings)
        {
            return Kan.KanLayout.Build(settings).Graph;
        }

        /// <summary>
        /// Builds a convolutional network: convolution, pooling and dense layers followed by a dense output layer
        /// </summary>
        public static IConvolutionalNetwork BuildConvolutional(ConvolutionalNetworkSettings settings)
        {
            return new Convolutional.ConvolutionalNetwork(settings);
        }

        /// <summary>
        /// Builds a U-Net: a convolutional network whose encoder levels save their outputs for the skip merges of the
        /// decoder, giving a value for every position of the input (segmentation, denoising); see <see cref="UNetSettings"/>
        /// </summary>
        public static IConvolutionalNetwork BuildUNet(UNetSettings settings)
        {
            return BuildConvolutional(UNetLayout(settings));
        }

        /// <summary>
        /// The layers <see cref="BuildUNet"/> builds, to change them before building them with
        /// <see cref="BuildConvolutional"/>. The encoder levels save their outputs as "down0", "down1" and so on, and the
        /// input is saved as "input" when there are conditioning channels
        /// </summary>
        public static ConvolutionalNetworkSettings UNetLayout(UNetSettings settings)
        {
            return Convolutional.UNetLayout.Build(settings);
        }

        /// <summary>
        /// Builds a layered spiking network, for instance to be trained without labels with
        /// <see cref="ISpikingNetwork.Learn"/> (spike-timing-dependent plasticity). To turn a trained network into a
        /// spiking one, use <see cref="SpikingNetworkConverter"/>
        /// </summary>
        public static ISpikingNetwork BuildSpiking(SpikingNetworkSettings settings)
        {
            return Spiking.SpikingBuilder.Build(settings);
        }

        /// <summary>
        /// Builds a spiking network of any topology from its layers and synapses, such as the phenotype of a NEAT genome
        /// </summary>
        public static ISpikingNetwork BuildSpiking(SpikingGraphSettings settings)
        {
            return Spiking.SpikingBuilder.Build(settings);
        }

        public static INetwork BuildRNN(NetworkSettings settings, HiddenLayerSettings hiddenSettings)
        {
            Network rnn = new Network(settings);
            NetworkBuilder builder = NetworkBuilder.Create();
            return null;
        }

        public static INetwork BuildCellRNN(NetworkSettings settings, RecurrentLayerSettings[] cellSettings)
        {
            return null;
        }

        public static ISequenceNetwork BuildTransformer(TransformerSettings settings)
        {
            return new TransformerNetwork(settings);
        }

        /// <summary>
        /// Encoder-decoder (sequence to sequence) transformer whose decoder blocks attend to the encoded source
        /// </summary>
        public static IEncoderDecoderNetwork BuildEncoderDecoder(EncoderDecoderSettings settings)
        {
            return new EncoderDecoderNetwork(settings);
        }

        /// <summary>
        /// Graph neural network of graph convolution, GraphSAGE or graph attention layers that predicts every node or,
        /// with a readout, the whole graph
        /// </summary>
        public static IGraphNeuralNetwork BuildGraphNeuralNetwork(GraphNeuralNetworkSettings settings)
        {
            return new GraphNeural.GraphNeuralNetwork(settings);
        }

        /// <summary>
        /// Stack of LSTM, LSTM with peepholes, GRU or plain recurrent layers with a linear (or soft-max) output at every
        /// step, trained with backpropagation through time
        /// </summary>
        public static IRecurrentNetwork BuildRecurrent(RecurrentNetworkSettings settings)
        {
            return new Recurrent.RecurrentNetwork(settings);
        }

        /// <summary>
        /// A loss function, for example to measure a network on data it does not train on
        /// </summary>
        public static ILossFunction BuildLossFunction(LossFunctionTypes type, LossOptions options = null)
        {
            return Utils.NetworkUtils.GetLossFunction(type, options);
        }

        public static ITokenizer BuildBpeTokenizer(BpeTokenizerSettings settings)
        {
            return new BpeTokenizer(settings);
        }

        /// <summary>
        /// WordPiece tokenizer (BERT family) with BERT's normalization and word splitting, to train with
        /// <see cref="ITokenizer.Train"/>; <see cref="TokenizerLoader.FromWordPieceVocabulary(string, WordPieceTokenizerSettings)"/>
        /// loads a pretrained vocabulary instead
        /// </summary>
        public static IVocabularyTokenizer BuildWordPieceTokenizer(WordPieceTokenizerSettings settings)
        {
            var trainer = new WordPieceTrainer(settings);
            return new SubwordTokenizer(trainer.Initial(), trainer);
        }

        /// <summary>
        /// Unigram language model tokenizer (SentencePiece's default) to train with <see cref="ITokenizer.Train"/>, with
        /// optional byte fallback and subword regularization
        /// </summary>
        public static IVocabularyTokenizer BuildUnigramTokenizer(UnigramTokenizerSettings settings)
        {
            var trainer = new UnigramTrainer(settings);
            return new SubwordTokenizer(trainer.Initial(), trainer, settings.Sampling);
        }

        /// <summary>
        /// Byte pair encoding over characters in the style of SentencePiece ("▁" before every word, byte fallback) to
        /// train with <see cref="ITokenizer.Train"/>
        /// </summary>
        public static IVocabularyTokenizer BuildSentencePieceBpeTokenizer(SentencePieceBpeTokenizerSettings settings)
        {
            var trainer = new SentencePieceBpeTrainer(settings);
            return new SubwordTokenizer(trainer.Initial(), trainer);
        }

        public static IEmbeddingNetwork BuildWord2Vec(Word2VecSettings settings)
        {
            return new Word2VecNetwork(settings);
        }

        /// <summary>
        /// fastText network over the given words; the position of a word in <paramref name="vocabulary"/> is its token
        /// id. The words must be distinct and not empty, and there must be at least 2 of them
        /// </summary>
        public static IFastTextNetwork BuildFastText(FastTextSettings settings, IEnumerable<string> vocabulary)
        {
            return new FastTextNetwork(settings, vocabulary);
        }

        /// <summary>
        /// The distinct words of the sentences that occur at least <paramref name="minCount"/> times, the most frequent
        /// first, to be the vocabulary of <see cref="BuildFastText"/>. fastText keeps words seen at least 5 times
        /// </summary>
        public static IReadOnlyList<string> BuildWordVocabulary(IEnumerable<string[]> sentences, int minCount = 5)
        {
            return WordVocabulary.Build(sentences, minCount);
        }

        /// <summary>
        /// Ties a trained tokenizer, optional token embeddings and a soft-max sequence network
        /// into a next-token language model
        /// </summary>
        public static ILanguageModel BuildLanguageModel(LanguageModelSettings settings,
                                                        ITokenizer tokenizer,
                                                        ISequenceNetwork network,
                                                        IEmbeddingNetwork embeddings = null)
        {
            return new LanguageModel(settings, tokenizer, network, embeddings);
        }
    }
}
