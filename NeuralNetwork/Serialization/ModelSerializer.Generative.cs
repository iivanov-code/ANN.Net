using System;
using System.IO;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Generative;
using ANN.Net.Serialization;
using ANN.Net.Utils;

namespace ANN.Net
{
    // Generative adversarial networks and diffusion models: the header holds their settings, the position of their
    // random numbers and their networks as NetworkSerializer saves them (weights, learning rates and, with
    // SaveOptions.OptimizerState, the state of the optimizers); no tensors follow in the binary block
    public static partial class ModelSerializer
    {
        private const string GanKind = "Gan";
        private const string DiffusionKind = "Diffusion";

        /// <summary>
        /// Saves the generator, the discriminator and the settings of the GAN together
        /// </summary>
        public static void Save(IGenerativeAdversarialNetwork gan, string filePath, SaveOptions options = null)
        {
            using IDisposable scope = SaveScope.Begin(options);
            SaveFile(gan, filePath, options);
        }

        public static void Save(IGenerativeAdversarialNetwork gan, Stream stream, SaveOptions options = null)
        {
            using IDisposable scope = SaveScope.Begin(options);
            SaveModel(gan, stream, options);
        }

        /// <summary>
        /// Saves the denoiser with the noise schedule and the conditioning settings
        /// </summary>
        public static void Save(IDiffusionModel model, string filePath, SaveOptions options = null)
        {
            using IDisposable scope = SaveScope.Begin(options);
            SaveFile(model, filePath, options);
        }

        public static void Save(IDiffusionModel model, Stream stream, SaveOptions options = null)
        {
            using IDisposable scope = SaveScope.Begin(options);
            SaveModel(model, stream, options);
        }

        public static IGenerativeAdversarialNetwork LoadGan(string filePath) => LoadFile<IGenerativeAdversarialNetwork>(filePath);

        public static IGenerativeAdversarialNetwork LoadGan(Stream stream) => LoadModel<IGenerativeAdversarialNetwork>(stream);

        public static IDiffusionModel LoadDiffusion(string filePath) => LoadFile<IDiffusionModel>(filePath);

        public static IDiffusionModel LoadDiffusion(Stream stream) => LoadModel<IDiffusionModel>(stream);

        private static ModelDocument DescribeGan(GenerativeAdversarialNetwork gan)
        {
            return new ModelDocument
            {
                Kind = GanKind,
                Random = new RandomDocument { Seed = gan.Random.Seed, Draws = gan.Random.Draws },
                Gan = new GanDocument
                {
                    Generator = NetworkDocumentOf(gan.Generator, "generator"),
                    Discriminator = NetworkDocumentOf(gan.Discriminator, "discriminator"),
                    Classes = gan.Classes,
                    LossType = gan.LossType,
                    LatentDistribution = gan.LatentDistribution,
                    DiscriminatorSteps = gan.DiscriminatorSteps,
                    RealLabelSmoothing = gan.RealLabelSmoothing,
                    WeightClip = gan.WeightClip
                }
            };
        }

        private static ModelDocument DescribeDiffusion(DiffusionModel model)
        {
            return new ModelDocument
            {
                Kind = DiffusionKind,
                Random = new RandomDocument { Seed = model.Random.Seed, Draws = model.Random.Draws },
                Diffusion = new DiffusionDocument
                {
                    Denoiser = NetworkDocumentOf(model.Denoiser, "denoiser"),
                    Steps = model.Schedule.Steps,
                    Schedule = model.Schedule.Type,
                    BetaStart = model.BetaStart,
                    BetaEnd = model.BetaEnd,
                    CosineOffset = model.CosineOffset,
                    TimeEmbeddingSize = model.TimeEmbeddingSize,
                    Classes = model.Classes,
                    ConditionDropout = model.ConditionDropout,
                    Prediction = model.Prediction,
                    SampleClip = model.SampleClip
                }
            };
        }

        private static NetworkDocument NetworkDocumentOf(IVectorNetwork network, string role)
        {
            if (network is not INetwork saved) throw new NotSupportedException($"The {role}, a {network.GetType().Name}, cannot be saved");
            return NetworkSerializer.ToDocument(saved);
        }

        private static IVectorNetwork LoadNetwork(NetworkDocument document, string role)
        {
            return NetworkSerializer.FromDocument(Required(document, role)) as IVectorNetwork
                   ?? throw new InvalidDataException($"The {role} is not a vector network");
        }

        private static GenerativeAdversarialNetwork BuildGan(ModelDocument document)
        {
            GanDocument gan = Required(document.Gan, "GAN settings");
            var settings = new GanSettings
            {
                Generator = LoadNetwork(gan.Generator, "generator"),
                Discriminator = LoadNetwork(gan.Discriminator, "discriminator"),
                Classes = gan.Classes,
                LossType = gan.LossType,
                LatentDistribution = gan.LatentDistribution,
                DiscriminatorSteps = gan.DiscriminatorSteps,
                RealLabelSmoothing = gan.RealLabelSmoothing,
                WeightClip = gan.WeightClip
            };

            return new GenerativeAdversarialNetwork(settings, Resume(document.Random));
        }

        private static DiffusionModel BuildDiffusion(ModelDocument document)
        {
            DiffusionDocument diffusion = Required(document.Diffusion, "diffusion settings");
            var settings = new DiffusionSettings
            {
                Denoiser = LoadNetwork(diffusion.Denoiser, "denoiser"),
                Steps = diffusion.Steps,
                Schedule = diffusion.Schedule,
                BetaStart = diffusion.BetaStart,
                BetaEnd = diffusion.BetaEnd,
                CosineOffset = diffusion.CosineOffset,
                TimeEmbeddingSize = diffusion.TimeEmbeddingSize,
                Classes = diffusion.Classes,
                ConditionDropout = diffusion.ConditionDropout,
                Prediction = diffusion.Prediction,
                SampleClip = diffusion.SampleClip
            };

            return new DiffusionModel(settings, Resume(document.Random));
        }
    }
}
