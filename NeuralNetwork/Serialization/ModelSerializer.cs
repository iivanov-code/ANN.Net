using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Embeddings;
using ANN.Net.LanguageModels;
using ANN.Net.Optimizers;
using ANN.Net.Recurrent;
using ANN.Net.Serialization;
using ANN.Net.Tokenizers;
using ANN.Net.Transformers;
using ANN.Net.Utils;

namespace ANN.Net
{
    /// <summary>
    /// Saves transformers, encoder-decoder transformers, graph neural networks, recurrent networks, word2vec and fastText embeddings, tokenizers (BPE,
    /// WordPiece, unigram, SentencePiece and the ones loaded by <see cref="TokenizerLoader"/>) and language models so that they load
    /// ready to train on, unlike the compact copies of <see cref="CompactNetworkSerializer"/>, which only compute
    /// outputs. A file is a JSON header with the settings and the positions of the dropout masks and random numbers,
    /// followed by every trainable array in binary form with its learning rate, weight decay and, with
    /// <see cref="SaveOptions.OptimizerState"/>, what its optimizer remembers
    /// </summary>
    public static partial class ModelSerializer
    {
        public const string FileExtension = "annm";

        // 2 adds the master weights of quantization-aware training to the optimizer state, 3 the Lookahead settings and
        // slow values; 1 and 2 still load, and a model without Lookahead is written as version 2
        private const int Version = 3;
        private const int VersionWithoutLookahead = 2;
        private static readonly byte[] Magic = Encoding.ASCII.GetBytes("ANNM");

        private const string TransformerKind = "Transformer";
        private const string EncoderDecoderKind = "EncoderDecoder";
        private const string GraphNeuralNetworkKind = "GraphNeuralNetwork";
        private const string RecurrentKind = "Recurrent";
        private const string Word2VecKind = "Word2Vec";
        private const string TokenizerKind = "Tokenizer";
        private const string SubwordTokenizerKind = "SubwordTokenizer";
        private const string LanguageModelKind = "LanguageModel";

        public static void Save(ISequenceNetwork network, string filePath, SaveOptions options = null) => SaveFile(network, filePath, options);

        public static void Save(ISequenceNetwork network, Stream stream, SaveOptions options = null) => SaveModel(network, stream, options);

        public static void Save(IEncoderDecoderNetwork network, string filePath, SaveOptions options = null) => SaveFile(network, filePath, options);

        public static void Save(IEncoderDecoderNetwork network, Stream stream, SaveOptions options = null) => SaveModel(network, stream, options);

        public static void Save(IGraphNeuralNetwork network, string filePath, SaveOptions options = null) => SaveFile(network, filePath, options);

        public static void Save(IGraphNeuralNetwork network, Stream stream, SaveOptions options = null) => SaveModel(network, stream, options);

        public static void Save(IEmbeddingNetwork embeddings, string filePath, SaveOptions options = null) => SaveFile(embeddings, filePath, options);

        public static void Save(IEmbeddingNetwork embeddings, Stream stream, SaveOptions options = null) => SaveModel(embeddings, stream, options);

        public static void Save(ITokenizer tokenizer, string filePath) => SaveFile(tokenizer, filePath, null);

        public static void Save(ITokenizer tokenizer, Stream stream) => SaveModel(tokenizer, stream, null);

        /// <summary>
        /// Saves the tokenizer, the network and the embeddings of the model together
        /// </summary>
        public static void Save(ILanguageModel model, string filePath, SaveOptions options = null) => SaveFile(model, filePath, options);

        public static void Save(ILanguageModel model, Stream stream, SaveOptions options = null) => SaveModel(model, stream, options);

        public static ISequenceNetwork LoadSequence(string filePath) => LoadFile<ISequenceNetwork>(filePath);

        public static ISequenceNetwork LoadSequence(Stream stream) => LoadModel<ISequenceNetwork>(stream);

        public static IEncoderDecoderNetwork LoadEncoderDecoder(string filePath) => LoadFile<IEncoderDecoderNetwork>(filePath);

        public static IEncoderDecoderNetwork LoadEncoderDecoder(Stream stream) => LoadModel<IEncoderDecoderNetwork>(stream);

        public static IGraphNeuralNetwork LoadGraphNeuralNetwork(string filePath) => LoadFile<IGraphNeuralNetwork>(filePath);

        public static IGraphNeuralNetwork LoadGraphNeuralNetwork(Stream stream) => LoadModel<IGraphNeuralNetwork>(stream);

        public static IEmbeddingNetwork LoadEmbeddings(string filePath) => LoadFile<IEmbeddingNetwork>(filePath);

        public static IEmbeddingNetwork LoadEmbeddings(Stream stream) => LoadModel<IEmbeddingNetwork>(stream);

        public static ITokenizer LoadTokenizer(string filePath) => LoadFile<ITokenizer>(filePath);

        public static ITokenizer LoadTokenizer(Stream stream) => LoadModel<ITokenizer>(stream);

        public static ILanguageModel LoadLanguageModel(string filePath) => LoadFile<ILanguageModel>(filePath);

        public static ILanguageModel LoadLanguageModel(Stream stream) => LoadModel<ILanguageModel>(stream);

        private static void SaveFile(object model, string filePath, SaveOptions options)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.Create(filePath);
            SaveModel(model, stream, options);
        }

        private static T LoadFile<T>(string filePath)
        {
            ArgumentException.ThrowIfNullOrEmpty(filePath);

            using FileStream stream = File.OpenRead(filePath);
            return LoadModel<T>(stream);
        }

        private static void SaveModel(object model, Stream stream, SaveOptions options)
        {
            ArgumentNullException.ThrowIfNull(model);
            ArgumentNullException.ThrowIfNull(stream);
            EnsureLittleEndian();

            var tensors = new List<(TensorValues Values, ArrayOptimizer Optimizer)>();
            ModelDocument document = Describe(model, tensors);
            byte[] header = JsonSerializer.SerializeToUtf8Bytes(document, NetworkJsonContext.Default.ModelDocument);
            bool optimizerState = options?.OptimizerState ?? false;

            using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
            int version = tensors.Exists(x => x.Optimizer.LookaheadSteps > 0) ? Version : VersionWithoutLookahead;
            writer.Write(Magic);
            writer.Write(version);
            writer.Write(optimizerState);
            writer.Write(header.Length);
            writer.Write(header);

            foreach (var (values, optimizer) in tensors)
            {
                Span<Quad> span = values();
                writer.Write(span.Length);
                writer.Write(MemoryMarshal.AsBytes(span));
                writer.Write((float)optimizer.LearningRate);
                writer.Write(optimizer.WeightDecay);
                if (version >= 3)
                {
                    writer.Write(optimizer.LookaheadSteps);
                    writer.Write(optimizer.LookaheadAlpha);
                }

                if (!optimizerState) continue;

                OptimizerState state = optimizer.SaveState();
                writer.Write(state != null);
                if (state == null) continue;

                writer.Write(state.Step ?? 0);
                writer.Write(state.Values.Length);
                writer.Write(MemoryMarshal.AsBytes(state.Values.AsSpan()));
                writer.Write((byte)state.Quantization);
                if (state.Quantization != QuantizationFormat.None) writer.Write(MemoryMarshal.AsBytes(state.Master.AsSpan()));
                if (version < 3) continue;

                writer.Write(state.LookaheadPosition ?? 0);
                if (state.LookaheadPosition > 0) writer.Write(MemoryMarshal.AsBytes(state.Slow.AsSpan()));
            }
        }

        private static T LoadModel<T>(Stream stream)
        {
            ArgumentNullException.ThrowIfNull(stream);
            EnsureLittleEndian();

            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            try
            {
                Require(reader.ReadBytes(Magic.Length).AsSpan().SequenceEqual(Magic), "The file is not a model file");
                int version = reader.ReadInt32();
                Require(version is >= 1 and <= Version, $"Unsupported model file version {version}");
                bool optimizerState = reader.ReadBoolean();
                int headerLength = reader.ReadInt32();
                Require(headerLength > 0 && (!stream.CanSeek || headerLength <= stream.Length - stream.Position), "Invalid header length");

                ModelDocument document = JsonSerializer.Deserialize(reader.ReadBytes(headerLength), NetworkJsonContext.Default.ModelDocument)
                                         ?? throw new InvalidDataException("The file holds no model");

                var tensors = new List<(TensorValues Values, ArrayOptimizer Optimizer)>();
                object model = Build(document, tensors);
                if (model is not T result)
                    throw new InvalidDataException($"The file holds a {document.Kind}, which is not a {typeof(T).Name}");

                foreach (var (values, optimizer) in tensors) ReadTensor(reader, values(), optimizer, optimizerState, version);
                return result;
            }
            catch (EndOfStreamException exception)
            {
                throw new InvalidDataException("The file ends too early", exception);
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException("The header of the file is not valid", exception);
            }
        }

        /// <summary>
        /// The header of <paramref name="model"/>; its tensors and then those of its parts are added to
        /// <paramref name="tensors"/>
        /// </summary>
        private static ModelDocument Describe(object model, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors)
        {
            switch (model)
            {
                case TransformerNetwork transformer:
                    return Network(TransformerKind, Enumerate(transformer.EnumerateTensors), tensors, document =>
                    {
                        document.Transformer = transformer.Settings;
                        document.Training = transformer.Training;
                        document.Lora = transformer.Lora;
                        document.Adapters = transformer.Adapters;
                    });

                case EncoderDecoderNetwork encoderDecoder:
                    return Network(EncoderDecoderKind, Enumerate(encoderDecoder.EnumerateTensors), tensors, document =>
                    {
                        document.EncoderDecoder = encoderDecoder.Settings;
                        document.Training = encoderDecoder.Training;
                        document.Lora = encoderDecoder.Lora;
                        document.Adapters = encoderDecoder.Adapters;
                    });

                case GraphNeural.GraphNeuralNetwork graphNetwork:
                    return Network(GraphNeuralNetworkKind, graphNetwork.EnumerateTensors(), tensors, document =>
                    {
                        document.GraphNeuralNetwork = graphNetwork.Settings;
                        document.Training = graphNetwork.Training;
                    });

                case RecurrentNetwork recurrent:
                    return Network(RecurrentKind, recurrent.EnumerateTensors(), tensors, document => document.Recurrent = recurrent.Settings);

                case Word2VecNetwork word2Vec:
                    var rows = word2Vec.Rows.ToList();
                    tensors.AddRange(rows.Select(x => ((TensorValues)(() => x.Values), x.Optimizer)));
                    return new ModelDocument
                    {
                        Kind = Word2VecKind,
                        Word2Vec = word2Vec.Settings,
                        Random = new RandomDocument { Seed = word2Vec.Random.Seed, Draws = word2Vec.Random.Draws },
                        Tensors = rows.Count
                    };

                case FastTextNetwork fastText:
                    return DescribeFastText(fastText, tensors);

                case BpeTokenizer tokenizer:
                    return new ModelDocument
                    {
                        Kind = TokenizerKind,
                        Tokenizer = tokenizer.Settings,
                        Merges = tokenizer.Merges.Select(x => new[] { x.Left, x.Right }).ToList()
                    };

                case SubwordTokenizer subword:
                    return new ModelDocument { Kind = SubwordTokenizerKind, SubwordTokenizer = subword.ToDocument() };

                case LanguageModel languageModel:
                    return new ModelDocument
                    {
                        Kind = LanguageModelKind,
                        LanguageModel = languageModel.Settings,
                        Random = new RandomDocument { Seed = languageModel.Random.Seed, Draws = languageModel.Random.Draws },
                        TokenizerModel = Describe(languageModel.Tokenizer, tensors),
                        Network = Describe(languageModel.Network, tensors),
                        Embeddings = languageModel.Embeddings == null ? null : Describe(languageModel.Embeddings, tensors)
                    };

                case Generative.GenerativeAdversarialNetwork gan:
                    return DescribeGan(gan);

                case Generative.DiffusionModel diffusion:
                    return DescribeDiffusion(diffusion);

                default:
                    throw new NotSupportedException($"Saving a {model.GetType().Name} is not supported");
            }
        }

        private static ReplicaContext Enumerate(Func<ReplicaContext> enumerate)
        {
            try
            {
                return enumerate();
            }
            catch (NotSupportedException exception)
            {
                throw new NotSupportedException("Transformers with neuron feed-forward networks cannot be saved for training; use FeedForwardType.Matrix, " +
                                                "or save a compact copy", exception);
            }
        }

        private static ModelDocument Network(string kind, ReplicaContext context, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors, Action<ModelDocument> settings)
        {
            tensors.AddRange(context.Links.Select(x => (x.Values, x.Master)));
            var document = new ModelDocument
            {
                Kind = kind,
                Tensors = context.Links.Count,
                FrozenTensors = FrozenIndexes(context),
                Dropouts = context.Dropouts.Count == 0 ? null : context.Dropouts.Select(x => new DropoutPositionDocument { Seed = x.Seed, Position = x.Position, Replicas = ReplicaPositions(x) }).ToList()
            };

            settings(document);
            return document;
        }

        /// <summary>
        /// Builds the model of <paramref name="document"/> and adds its tensors, in the order of <see cref="Describe"/>
        /// </summary>
        private static object Build(ModelDocument document, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors)
        {
            try
            {
                switch (document.Kind)
                {
                    case TransformerKind:
                        var transformer = new TransformerNetwork(Required(document.Transformer, "transformer settings"));
                        if (document.Lora != null) transformer.ApplyLora(document.Lora);
                        if (document.Adapters != null) transformer.AddAdapters(document.Adapters);
                        Restore(document, transformer.EnumerateTensors(), tensors);
                        transformer.Training = document.Training ?? true;
                        return transformer;

                    case EncoderDecoderKind:
                        var encoderDecoder = new EncoderDecoderNetwork(Required(document.EncoderDecoder, "encoder-decoder settings"));
                        if (document.Lora != null) encoderDecoder.ApplyLora(document.Lora);
                        if (document.Adapters != null) encoderDecoder.AddAdapters(document.Adapters);
                        Restore(document, encoderDecoder.EnumerateTensors(), tensors);
                        encoderDecoder.Training = document.Training ?? true;
                        return encoderDecoder;

                    case GraphNeuralNetworkKind:
                        var graphNetwork = new GraphNeural.GraphNeuralNetwork(Required(document.GraphNeuralNetwork, "graph neural network settings"));
                        Restore(document, graphNetwork.EnumerateTensors(), tensors);
                        graphNetwork.Training = document.Training ?? true;
                        return graphNetwork;

                    case RecurrentKind:
                        var recurrent = new RecurrentNetwork(Required(document.Recurrent, "recurrent settings"));
                        Restore(document, recurrent.EnumerateTensors(), tensors);
                        return recurrent;

                    case Word2VecKind:
                        var word2Vec = new Word2VecNetwork(Required(document.Word2Vec, "word2vec settings"));
                        var rows = word2Vec.Rows.ToList();
                        Require(document.Tensors == rows.Count, "The number of embedding rows does not match the settings");
                        tensors.AddRange(rows.Select(x => ((TensorValues)(() => x.Values), x.Optimizer)));
                        word2Vec.RestoreRandom(Resume(document.Random));
                        return word2Vec;

                    case FastTextKind:
                        return BuildFastText(document, tensors);

                    case TokenizerKind:
                        var tokenizer = new BpeTokenizer(Required(document.Tokenizer, "tokenizer settings"));
                        tokenizer.RestoreMerges((document.Merges ?? new List<int[]>()).Select(x =>
                        {
                            Require(x != null && x.Length == 2, "A merge joins two tokens");
                            return (x[0], x[1]);
                        }));
                        return tokenizer;

                    case SubwordTokenizerKind:
                        return SubwordTokenizer.FromDocument(Required(document.SubwordTokenizer, "subword tokenizer"));

                    case LanguageModelKind:
                        var tokens = (ITokenizer)Build(Required(document.TokenizerModel, "tokenizer"), tensors);
                        var network = Build(Required(document.Network, "network"), tensors) as ISequenceNetwork
                                      ?? throw new InvalidDataException("The network of a language model must be a sequence network");
                        IEmbeddingNetwork embeddings = null;
                        if (document.Embeddings != null)
                        {
                            embeddings = Build(document.Embeddings, tensors) as IEmbeddingNetwork
                                         ?? throw new InvalidDataException("The embeddings of a language model must be an embedding network");
                        }

                        var model = new LanguageModel(Required(document.LanguageModel, "language model settings"), tokens, network, embeddings);
                        model.RestoreRandom(Resume(document.Random));
                        return model;

                    case GanKind:
                        return BuildGan(document);

                    case DiffusionKind:
                        return BuildDiffusion(document);

                    default:
                        throw new InvalidDataException($"Unknown model kind {document.Kind}");
                }
            }
            catch (ArgumentException exception)
            {
                throw new InvalidDataException($"The settings of the {document.Kind} are not valid: {exception.Message}", exception);
            }
        }

        private static void Restore(ModelDocument document, ReplicaContext context, List<(TensorValues Values, ArrayOptimizer Optimizer)> tensors)
        {
            Require(document.Tensors == context.Links.Count, $"The {document.Kind} has {context.Links.Count} tensors, the file {document.Tensors}");
            tensors.AddRange(context.Links.Select(x => (x.Values, x.Master)));

            // exactly the frozen tensors of the file are frozen, also when adding adapters froze the others
            var frozen = new HashSet<int>(document.FrozenTensors ?? new List<int>());
            Require(frozen.All(x => x >= 0 && x < context.Links.Count), "The file freezes a tensor the model does not have");
            for (int i = 0; i < context.Links.Count; i++) context.Links[i].Master.Frozen = frozen.Contains(i);

            List<DropoutPositionDocument> dropouts = document.Dropouts ?? new List<DropoutPositionDocument>();
            Require(dropouts.Count == context.Dropouts.Count, $"The {document.Kind} has {context.Dropouts.Count} dropouts, the file {dropouts.Count}");
            for (int i = 0; i < dropouts.Count; i++) context.Dropouts[i].Restore(dropouts[i].Seed, dropouts[i].Position, dropouts[i].Replicas);
        }

        /// <summary>
        /// The positions of the training replicas of a dropout, or null before the first batch
        /// </summary>
        internal static List<ulong> ReplicaPositions(Dropout dropout) => dropout.ReplicaPositions.Count == 0 ? null : dropout.ReplicaPositions.ToList();

        private static List<int> FrozenIndexes(ReplicaContext context)
        {
            List<int> frozen = Enumerable.Range(0, context.Links.Count).Where(i => context.Links[i].Master.Frozen).ToList();
            return frozen.Count == 0 ? null : frozen;
        }

        private static ReplayableRandom Resume(RandomDocument random) =>
            ReplayableRandom.Resume(Required(random, "random numbers").Seed, random.Draws);

        private static void ReadTensor(BinaryReader reader, Span<Quad> values, ArrayOptimizer optimizer, bool optimizerState, int version)
        {
            int length = reader.ReadInt32();
            Require(length == values.Length, $"Expected an array of {values.Length} values but found {length}");
            reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(values));

            float learningRate = reader.ReadSingle(), weightDecay = reader.ReadSingle();
            Require(float.IsFinite(learningRate), "Invalid learning rate");
            optimizer.LearningRate = learningRate;
            try
            {
                optimizer.WeightDecay = weightDecay;
            }
            catch (ArgumentOutOfRangeException exception)
            {
                throw new InvalidDataException("Invalid weight decay", exception);
            }

            if (version >= 3)
            {
                int lookaheadSteps = reader.ReadInt32();
                float lookaheadAlpha = reader.ReadSingle();
                Utils.NetworkUtils.RestoreLookahead(optimizer, lookaheadSteps, lookaheadAlpha);
            }

            if (!optimizerState || !reader.ReadBoolean()) return;

            uint step = reader.ReadUInt32();
            int count = reader.ReadInt32();
            Require(count >= 0 && count <= values.Length * 3, "Invalid optimizer state");
            var state = new float[count];
            reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(state.AsSpan()));
            var restored = new OptimizerState { Step = step == 0 ? null : step, Values = state };
            if (version >= 2)
            {
                restored.Quantization = (QuantizationFormat)reader.ReadByte();
                Require(Enum.IsDefined(restored.Quantization), "Invalid quantization format");
                if (restored.Quantization != QuantizationFormat.None)
                {
                    restored.Master = new float[values.Length];
                    reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(restored.Master.AsSpan()));
                }
            }

            if (version >= 3)
            {
                int position = reader.ReadInt32();
                Require(position >= 0, "Invalid Lookahead position");
                if (position > 0)
                {
                    restored.LookaheadPosition = position;
                    restored.Slow = new float[values.Length];
                    reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(restored.Slow.AsSpan()));
                }
            }

            optimizer.RestoreState(restored);
        }

        private static TValue Required<TValue>(TValue value, string what)
            where TValue : class => value ?? throw new InvalidDataException($"The file has no {what}");

        private static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidDataException(message);
        }

        private static void EnsureLittleEndian()
        {
            if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Model files are little-endian");
        }
    }
}
