using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// The state of the training loop at the end of an epoch, as a checkpoint keeps it besides the network
    /// </summary>
    internal sealed class TrainingProgress
    {
        public int Epoch { get; init; }

        public List<EpochResult> History { get; init; }

        public Quad? Best { get; init; }

        public Quad? BestLoss { get; init; }

        public int BestEpoch { get; init; }

        public int SinceBest { get; init; }

        public ReplayableRandom Random { get; init; }

        /// <summary>
        /// The visiting order of the last epoch, which the next shuffle starts from
        /// </summary>
        public List<int> Order { get; init; }

        public LearningRateScheduler Scheduler { get; init; }

        /// <summary>
        /// The state of the random numbers of the data augmentation, or null without augmentation
        /// </summary>
        public ulong[] Augmentation { get; init; }

        /// <summary>
        /// When resuming: the best network as the best network file holds it, or null
        /// </summary>
        public byte[] Snapshot { get; init; }

        /// <summary>
        /// When resuming: the updates the learning rate schedule had done
        /// </summary>
        public int ScheduleStep { get; init; }
    }

    /// <summary>
    /// Checkpoints of the training loop on disk (<see cref="CheckpointOptions"/>) and resuming from them
    /// (<see cref="TrainingOptions.ResumeFrom"/>). The network is saved with <see cref="NetworkSerializer"/> or
    /// <see cref="ModelSerializer"/>; resuming loads it and copies its tensors, optimizer state and running averages
    /// into the network being trained, which must be built like it, so the caller's network object goes on training
    /// </summary>
    internal sealed class TrainingCheckpoints
    {
        private const string FormatName = "ANN.Net checkpoint";
        private const int FormatVersion = 1;
        private const string Prefix = "checkpoint-";
        private const string StateExtension = ".json";
        private const string BestName = "best";
        private const string TemporaryExtension = ".tmp";

        private readonly object network;
        private readonly CheckpointOptions options;
        private readonly string resumeFrom;
        private readonly bool model;
        private readonly string extension;
        private int written;
        private string bestHash;

        private TrainingCheckpoints(object network, CheckpointOptions options, string resumeFrom)
        {
            this.network = network;
            this.options = options;
            this.resumeFrom = resumeFrom;
            model = IsModel(network);
            extension = "." + (model ? ModelSerializer.FileExtension : NetworkSerializer.FileExtension);
        }

        /// <summary>
        /// The checkpoints of <paramref name="options"/>, or null when it neither writes nor resumes any
        /// </summary>
        public static TrainingCheckpoints Start(object network, TrainingOptions options)
        {
            CheckpointOptions checkpoints = options.Checkpoints;
            if (checkpoints == null && options.ResumeFrom == null) return null;

            if (checkpoints != null)
            {
                if (string.IsNullOrWhiteSpace(checkpoints.Directory)) throw new ArgumentException("Checkpoints need a directory", nameof(options));
                if (checkpoints.Every < 1) throw new ArgumentOutOfRangeException(nameof(options), checkpoints.Every, "Checkpoints are written every 1 or more epochs");
                if (checkpoints.KeepLast < 0) throw new ArgumentOutOfRangeException(nameof(options), checkpoints.KeepLast, "The number of kept checkpoints must not be negative");
            }

            if (options.ResumeFrom != null && string.IsNullOrWhiteSpace(options.ResumeFrom)) throw new ArgumentException("ResumeFrom needs a path", nameof(options));

            ReplicaContext tensors;
            try
            {
                tensors = TensorsOf(network);
            }
            catch (NotSupportedException exception)
            {
                throw new NotSupportedException($"A {network.GetType().Name} cannot be checkpointed: {exception.Message}", exception);
            }

            if (tensors == null)
            {
                throw new NotSupportedException($"Checkpoints support matrix, convolutional, transformer, encoder-decoder, recurrent and graph neural networks, not a {network.GetType().Name}");
            }

            if (checkpoints != null)
            {
                Directory.CreateDirectory(checkpoints.Directory);
                DeleteTemporaryFiles(checkpoints.Directory);
            }

            return new TrainingCheckpoints(network, checkpoints, options.ResumeFrom);
        }

        /// <summary>
        /// The JSON file of the latest complete checkpoint in the directory, or null when it holds none
        /// </summary>
        public static string FindLatest(string directory)
        {
            ArgumentException.ThrowIfNullOrEmpty(directory);
            if (!Directory.Exists(directory)) return null;

            return List(directory).Select(x => x.Path).FirstOrDefault();
        }

        /// <summary>
        /// The JSON files of the checkpoints in the directory, latest first
        /// </summary>
        private static List<(int Epoch, string Path)> List(string directory) =>
            Directory.EnumerateFiles(directory, Prefix + "*" + StateExtension)
                     .Select(path => (Epoch: EpochOf(path), Path: path))
                     .Where(x => x.Epoch >= 0)
                     .OrderByDescending(x => x.Epoch)
                     .ToList();

        private static int EpochOf(string path)
        {
            string name = Path.GetFileNameWithoutExtension(path);
            if (!name.StartsWith(Prefix, StringComparison.Ordinal)) return -1;

            string digits = name.Substring(Prefix.Length);
            return digits.Length > 0 && digits.All(char.IsAsciiDigit) && int.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out int epoch) ? epoch : -1;
        }

        /// <summary>
        /// The temporary files of writes a crash interrupted
        /// </summary>
        private static void DeleteTemporaryFiles(string directory)
        {
            foreach (string path in Directory.EnumerateFiles(directory, "*" + TemporaryExtension))
            {
                string name = Path.GetFileName(path);
                if (name.StartsWith("." + Prefix, StringComparison.Ordinal) || name.StartsWith("." + BestName + ".", StringComparison.Ordinal)) File.Delete(path);
            }
        }

        /// <summary>
        /// Loads the checkpoint of <see cref="TrainingOptions.ResumeFrom"/> into the network and returns the state of
        /// the training loop, or null when there is nothing to resume from. The optimizers get the starting learning
        /// rates of the schedule, and <paramref name="training"/> the order of the last epoch
        /// </summary>
        public TrainingProgress Resume(List<int> training, IEnumerable<LearningRateOptimizer> optimizers, bool scheduled, Data.Augmentation.TrainingAugmentation augmentation)
        {
            if (resumeFrom == null) return null;

            string path = Locate(resumeFrom);
            if (path == null) return null;

            CheckpointDocument document = Read(path);
            string directory = Path.GetDirectoryName(Path.GetFullPath(path));
            object loaded;
            using (FileStream stream = File.OpenRead(Path.Combine(directory, document.Network)))
            {
                loaded = model ? ModelSerializer.LoadAny(stream) : NetworkSerializer.Load(stream);
            }

            if (loaded.GetType() != network.GetType())
                throw new InvalidDataException($"The checkpoint holds a {loaded.GetType().Name}, not a {network.GetType().Name}");

            Transfer(TensorsOf(loaded), TensorsOf(network));
            RestoreDropouts(document.Dropouts);
            RestoreOrder(document.Order, training);
            if ((document.Augmentation == null) != (augmentation == null))
                throw new InvalidDataException(augmentation == null ? "The checkpoint was made with data augmentation; set the same augmentation" : "The checkpoint was made without data augmentation");
            if (augmentation != null)
            {
                try
                {
                    augmentation.State = document.Augmentation.ToArray();
                }
                catch (ArgumentException exception)
                {
                    throw new InvalidDataException("The checkpoint holds an invalid state of the augmentation's random numbers", exception);
                }
            }

            if (scheduled && document.BaseLearningRates != null)
            {
                LearningRateOptimizer[] all = optimizers.ToArray();
                if (all.Length != document.BaseLearningRates.Count)
                    throw new InvalidDataException($"The network has {all.Length} optimizers but the checkpoint holds {document.BaseLearningRates.Count} learning rates");

                for (int i = 0; i < all.Length; i++) all[i].LearningRate = document.BaseLearningRates[i];
            }

            byte[] snapshot = null;
            string best = Path.Combine(directory, BestName + extension);
            if (document.BestHash != null && File.Exists(best))
            {
                // a later best network than that of the checkpoint is trained again exactly after resuming
                byte[] bytes = File.ReadAllBytes(best);
                if (string.Equals(Hash(bytes), document.BestHash, StringComparison.Ordinal)) snapshot = bytes;
            }

            bestHash = document.BestHash;
            if (snapshot != null && options?.SaveBest == true && !SameDirectory(directory, options.Directory)) SaveBest(snapshot);

            return new TrainingProgress
            {
                Epoch = document.Epoch,
                History = document.History.Select(ToResult).ToList(),
                Best = document.Best,
                BestLoss = document.BestLoss,
                BestEpoch = document.BestEpoch,
                SinceBest = document.SinceBest,
                Random = ReplayableRandom.Resume(document.Random.Seed, document.Random.Draws),
                Snapshot = snapshot,
                ScheduleStep = document.ScheduleStep ?? 0
            };
        }

        private static bool SameDirectory(string first, string second) =>
            string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(first)), Path.TrimEndingDirectorySeparator(Path.GetFullPath(second)), StringComparison.Ordinal);

        /// <summary>
        /// The JSON file of the checkpoint at <paramref name="path"/>: a JSON file, a network file next to one, or a
        /// directory (null without checkpoints)
        /// </summary>
        private static string Locate(string path)
        {
            if (Directory.Exists(path)) return FindLatest(path);
            if (!File.Exists(path)) throw new FileNotFoundException("There is no checkpoint at the path to resume from", path);
            if (string.Equals(Path.GetExtension(path), StateExtension, StringComparison.OrdinalIgnoreCase)) return path;

            string state = Path.ChangeExtension(path, StateExtension);
            if (!File.Exists(state)) throw new FileNotFoundException("The network file has no checkpoint state next to it", state);
            return state;
        }

        private static CheckpointDocument Read(string path)
        {
            CheckpointDocument document;
            try
            {
                document = JsonSerializer.Deserialize(File.ReadAllBytes(path), CheckpointJsonContext.Default.CheckpointDocument);
            }
            catch (JsonException exception)
            {
                throw new InvalidDataException("The checkpoint file is not valid", exception);
            }

            if (document == null || !string.Equals(document.Format, FormatName, StringComparison.Ordinal)) throw new InvalidDataException("The file is not an ANN.Net checkpoint");
            if (document.Version != FormatVersion) throw new InvalidDataException($"Unsupported checkpoint version {document.Version}");
            if (string.IsNullOrEmpty(document.Network) || !string.Equals(Path.GetFileName(document.Network), document.Network, StringComparison.Ordinal))
                throw new InvalidDataException("The checkpoint names no network file in its directory");
            if (document.Order == null || document.Random == null || document.History == null) throw new InvalidDataException("The checkpoint misses the state of the training");
            if (document.Epoch < 1 || document.History.Count != document.Epoch || document.History.Any(x => x == null))
                throw new InvalidDataException("The history of the checkpoint does not match its epoch");
            if (document.Random.Draws < 0) throw new InvalidDataException("Invalid count of random numbers");
            return document;
        }

        private void RestoreDropouts(List<DropoutPositionDocument> saved)
        {
            List<Dropout> dropouts = TensorsOf(network).Dropouts;
            saved ??= new List<DropoutPositionDocument>();
            if (saved.Count != dropouts.Count) throw new InvalidDataException($"The network has {dropouts.Count} dropouts but the checkpoint {saved.Count}");

            for (int i = 0; i < saved.Count; i++)
            {
                if (saved[i] == null) throw new InvalidDataException($"Dropout {i} of the checkpoint is missing");
                dropouts[i].Restore(saved[i].Seed, saved[i].Position, saved[i].Replicas);
            }
        }

        private static void RestoreOrder(List<int> order, List<int> training)
        {
            if (order.Count != training.Count || !new HashSet<int>(order).SetEquals(training))
                throw new InvalidDataException($"The checkpoint was made with other training samples ({order.Count}, now {training.Count})");

            for (int i = 0; i < order.Count; i++) training[i] = order[i];
        }

        private static EpochResult ToResult(EpochDocument epoch) => new EpochResult
        {
            Epoch = epoch.Epoch,
            TrainingLoss = epoch.TrainingLoss,
            ValidationLoss = epoch.ValidationLoss,
            TrainingAccuracy = epoch.TrainingAccuracy,
            ValidationAccuracy = epoch.ValidationAccuracy,
            ValidationMetrics = epoch.ValidationMetrics?.ToDictionary(x => x.Key, x => (Quad)x.Value),
            Improved = epoch.Improved,
            LearningRateFactor = epoch.LearningRateFactor
        };

        private static EpochDocument ToDocument(EpochResult epoch) => new EpochDocument
        {
            Epoch = epoch.Epoch,
            TrainingLoss = epoch.TrainingLoss,
            ValidationLoss = epoch.ValidationLoss,
            TrainingAccuracy = epoch.TrainingAccuracy,
            ValidationAccuracy = epoch.ValidationAccuracy,
            ValidationMetrics = epoch.ValidationMetrics?.ToDictionary(x => x.Key, x => (float)x.Value),
            Improved = epoch.Improved,
            LearningRateFactor = epoch.LearningRateFactor
        };

        /// <summary>
        /// Writes the best network, given as saved without optimizer state or saved now, when the options ask for it
        /// </summary>
        public void SaveBest(byte[] snapshot)
        {
            if (options?.SaveBest != true) return;

            byte[] bytes = snapshot ?? Save(optimizerState: false);
            WriteAtomically(Path.Combine(options.Directory, BestName + extension), stream => stream.Write(bytes));
            bestHash = Hash(bytes);
        }

        /// <summary>
        /// Writes a checkpoint after the epoch of <paramref name="progress"/> when it is due, or when the training ends
        /// (<paramref name="last"/>), unless one was written for that epoch already
        /// </summary>
        public void EpochEnded(TrainingProgress progress, bool last)
        {
            if (options == null || written == progress.Epoch || (!last && progress.Epoch % options.Every != 0)) return;

            string name = Prefix + progress.Epoch.ToString("D6", CultureInfo.InvariantCulture);
            byte[] bytes = Save(options.OptimizerState);
            WriteAtomically(Path.Combine(options.Directory, name + extension), stream => stream.Write(bytes));

            var document = new CheckpointDocument
            {
                Format = FormatName,
                Version = FormatVersion,
                Epoch = progress.Epoch,
                Network = name + extension,
                Order = progress.Order.ToList(),
                Random = new RandomDocument { Seed = progress.Random.Seed, Draws = progress.Random.Draws },
                Dropouts = TensorsOf(network).Dropouts.Select(x => new DropoutPositionDocument { Seed = x.Seed, Position = x.Position, Replicas = ModelSerializer.ReplicaPositions(x) }).ToList(),
                Best = progress.Best,
                BestLoss = progress.BestLoss,
                BestEpoch = progress.BestEpoch,
                SinceBest = progress.SinceBest,
                BestHash = bestHash,
                ScheduleStep = progress.Scheduler?.Step,
                BaseLearningRates = progress.Scheduler?.BaseRates.ToList(),
                Augmentation = progress.Augmentation?.ToList(),
                History = progress.History.Select(ToDocument).ToList()
            };

            byte[] state = JsonSerializer.SerializeToUtf8Bytes(document, CheckpointJsonContext.Default.CheckpointDocument);
            WriteAtomically(Path.Combine(options.Directory, name + StateExtension), stream => stream.Write(state));
            written = progress.Epoch;
            DeleteOldCheckpoints(progress.Epoch);
        }

        /// <summary>
        /// Deletes the checkpoints after <paramref name="epoch"/>, left by a training this one resumed from an earlier
        /// checkpoint or replaced, and all but the latest <see cref="CheckpointOptions.KeepLast"/>. The JSON file goes
        /// first, so a checkpoint is never found without its network
        /// </summary>
        private void DeleteOldCheckpoints(int epoch)
        {
            List<(int Epoch, string Path)> checkpoints = List(options.Directory);
            List<(int Epoch, string Path)> kept = checkpoints.Where(x => x.Epoch <= epoch).ToList();
            IEnumerable<(int Epoch, string Path)> deleted = checkpoints.Where(x => x.Epoch > epoch);
            if (options.KeepLast > 0) deleted = deleted.Concat(kept.Skip(options.KeepLast));

            foreach ((_, string path) in deleted.ToList())
            {
                File.Delete(path);
                foreach (string networkExtension in new[] { NetworkSerializer.FileExtension, ModelSerializer.FileExtension })
                {
                    string networkFile = Path.ChangeExtension(path, networkExtension);
                    if (File.Exists(networkFile)) File.Delete(networkFile);
                }
            }
        }

        private byte[] Save(bool optimizerState)
        {
            using var stream = new MemoryStream();
            var saveOptions = new SaveOptions { OptimizerState = optimizerState };
            if (model) ModelSerializer.SaveAny(network, stream, saveOptions);
            else NetworkSerializer.Save((Abstractions.Interfaces.INetwork)network, stream, saveOptions);
            return stream.ToArray();
        }

        private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

        /// <summary>
        /// Writes a file to a temporary file in its directory and renames it, so the file is either the old or the
        /// new one in full, also after a crash
        /// </summary>
        internal static void WriteAtomically(string path, Action<Stream> write)
        {
            string temporary = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path)), "." + Path.GetFileName(path) + "." + Guid.NewGuid().ToString("N") + TemporaryExtension);
            try
            {
                using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    write(stream);
                    stream.Flush(flushToDisk: true);
                }

                File.Move(temporary, path, overwrite: true);
            }
            finally
            {
                if (File.Exists(temporary)) File.Delete(temporary);
            }
        }

        private static bool IsModel(object network) =>
            network is Transformers.TransformerNetwork or Transformers.EncoderDecoderNetwork or Recurrent.RecurrentNetwork or GraphNeural.GraphNeuralNetwork;

        /// <summary>
        /// Every tensor, dropout and running average of a network that can be checkpointed, or null
        /// </summary>
        private static ReplicaContext TensorsOf(object network) => network switch
        {
            Matrix.MatrixNetwork matrix => matrix.EnumerateTensors(),
            Convolutional.ConvolutionalNetwork convolutional => convolutional.EnumerateTensors(),
            Transformers.TransformerNetwork transformer => transformer.EnumerateTensors(),
            Transformers.EncoderDecoderNetwork encoderDecoder => encoderDecoder.EnumerateTensors(),
            Recurrent.RecurrentNetwork recurrent => recurrent.EnumerateTensors(),
            GraphNeural.GraphNeuralNetwork graph => graph.EnumerateTensors(),
            _ => null
        };

        /// <summary>
        /// Copies the values, optimizer settings and state, freezing and running averages of a loaded network into one
        /// built from the same settings
        /// </summary>
        private static void Transfer(ReplicaContext from, ReplicaContext to)
        {
            if (from.Links.Count != to.Links.Count || !from.Names.SequenceEqual(to.Names, StringComparer.Ordinal))
                throw new InvalidDataException($"The checkpoint holds a network with other tensors ({from.Links.Count}, the network {to.Links.Count}); build the network as the one that was trained");
            if (from.Buffers.Count != to.Buffers.Count) throw new InvalidDataException("The checkpoint holds a network with other running averages");

            for (int k = 0; k < from.Links.Count; k++)
            {
                Span<Quad> source = from.Links[k].Values();
                Span<Quad> target = to.Links[k].Values();
                if (source.Length != target.Length)
                    throw new InvalidDataException($"Tensor {to.Names[k]} has {target.Length} values but the checkpoint {source.Length}");

                ArrayOptimizer saved = from.Links[k].Master;
                ArrayOptimizer optimizer = to.Links[k].Master;
                if (saved.Type != optimizer.Type) throw new InvalidDataException($"Tensor {to.Names[k]} is trained by {optimizer.Type} but the checkpoint by {saved.Type}");

                source.CopyTo(target);
                optimizer.LearningRate = saved.LearningRate;
                optimizer.WeightDecay = saved.WeightDecay;
                optimizer.LookaheadSteps = saved.LookaheadSteps;
                optimizer.LookaheadAlpha = saved.LookaheadAlpha;
                optimizer.Frozen = saved.Frozen;
                optimizer.RestoreState(saved.SaveState() ?? new OptimizerState { Values = Array.Empty<float>() });
            }

            for (int b = 0; b < from.Buffers.Count; b++)
            {
                if (from.Buffers[b].Length != to.Buffers[b].Length) throw new InvalidDataException("The checkpoint holds a network with other running averages");
                from.Buffers[b].CopyTo(to.Buffers[b], 0);
            }
        }
    }
}
