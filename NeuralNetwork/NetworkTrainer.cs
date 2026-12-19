using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Data.Augmentation;
using ANN.Net.Evaluation;
using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// Training loop for networks that learn from targets: epochs over shuffled samples, sample by sample or in
    /// mini-batches, the loss of validation data after every epoch, early stopping and the best network
    /// </summary>
    public static partial class NetworkTrainer
    {
        /// <summary>
        /// Trains <paramref name="network"/> on the samples. Validation runs outside training mode (no dropout, the
        /// running averages of batch normalization), and the network's training mode is as before afterwards
        /// </summary>
        public static TrainingResult<TNetwork> Fit<TNetwork>(TNetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, TrainingOptions options = null)
            where TNetwork : INetwork
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            options ??= new TrainingOptions();
            Validate(inputs, targets, options);

            (List<int> training, IReadOnlyList<Quad[]> validationInputs, IReadOnlyList<Quad[]> validationTargets) = Split(inputs, targets, options);

            Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> trainBatch = BatchTrainer(network, options);
            MetricCollector collector = MetricCollector.For(options);
            TrainingAugmentation augmentation = TrainingAugmentation.For(options);
            return Run(network, training, options, Optimizers(network),
                       (order, updated) => Epoch(network, inputs, targets, order, options, trainBatch, updated, augmentation),
                       validationInputs == null ? null : () => Evaluate(network, validationInputs, validationTargets, options.Accuracy, collector),
                       () => Snapshot(network), Restore<TNetwork>, collector, augmentation);
        }

        /// <summary>
        /// Trains a sequence network (transformer, recurrent network, nested network) on sequences and their targets,
        /// one target vector per position (null positions of a recurrent network add no error). Batches go through
        /// <c>TrainBatch</c>; validation sequences come from <paramref name="validationSequences"/> or the validation
        /// split. The best network is kept when the network can be saved with <c>ModelSerializer</c>
        /// </summary>
        public static TrainingResult<TNetwork> FitSequences<TNetwork>(TNetwork network, IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets,
                                                                      TrainingOptions options = null, IReadOnlyList<Quad[][]> validationSequences = null,
                                                                      IReadOnlyList<Quad[][]> validationTargets = null)
            where TNetwork : ISequenceNetwork
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            CheckSamples(sequences, targets, validationSequences, validationTargets, ref options);
            var (training, validation) = SplitIndexes(sequences.Count, options, validationSequences != null);
            MetricCollector collector = MetricCollector.For(options);
            TrainingAugmentation augmentation = TrainingAugmentation.For(options);

            Quad TrainOne(int i)
            {
                (Quad[][] sequence, Quad[][] target) = augmentation == null ? (sequences[i], targets[i]) : augmentation.AugmentSequence(sequences[i], targets[i]);
                network.Propagate(sequence);
                return network.Backpropagate(target);
            }

            Quad TrainMany(IReadOnlyList<int> batch, BatchOptions batchOptions)
            {
                Quad[][][] batchSequences = batch.Select(i => sequences[i]).ToArray(), batchTargets = batch.Select(i => targets[i]).ToArray();
                augmentation?.AugmentSequenceBatch(batchSequences, batchTargets);
                return network.TrainBatch(batchSequences, batchTargets, batchOptions);
            }

            (Quad, Quad?) Validate() => validationSequences != null
                ? EvaluateSequences(network, validationSequences, validationTargets, network.Propagate, network.OutputApplySoftMax, options.Accuracy, collector)
                : EvaluateSequences(network, validation.Select(i => sequences[i]).ToArray(), validation.Select(i => targets[i]).ToArray(), network.Propagate,
                                    network.OutputApplySoftMax, options.Accuracy, collector);

            return Run(network, training, options, network.Optimizers,
                       (order, updated) => SequenceEpoch(network, order, options, TrainOne, TrainMany, i => network.Propagate(sequences[i]), i => targets[i], updated),
                       validationSequences == null && validation.Count == 0 ? null : Validate,
                       () => SaveModel(s => ModelSerializer.Save(network, s)), bytes => (TNetwork)LoadModel(bytes, ModelSerializer.LoadSequence), collector,
                       augmentation);
        }

        /// <summary>
        /// Trains an encoder-decoder network on sources, decoder inputs (the targets shifted right, for teacher forcing)
        /// and targets; see <see cref="FitSequences{TNetwork}"/>. Validation: <paramref name="validation"/> or the
        /// validation split
        /// </summary>
        public static TrainingResult<TNetwork> FitEncoderDecoder<TNetwork>(TNetwork network, IReadOnlyList<Quad[][]> sources, IReadOnlyList<Quad[][]> decoderInputs,
                                                                           IReadOnlyList<Quad[][]> targets, TrainingOptions options = null,
                                                                           (IReadOnlyList<Quad[][]> Sources, IReadOnlyList<Quad[][]> DecoderInputs, IReadOnlyList<Quad[][]> Targets)? validation = null)
            where TNetwork : IEncoderDecoderNetwork
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            ArgumentNullException.ThrowIfNull(decoderInputs);
            CheckSamples(sources, targets, validation?.Sources, validation?.Targets, ref options);
            TrainingAugmentation.Reject(options, nameof(FitEncoderDecoder));
            if (decoderInputs.Count != sources.Count) throw new ArgumentException("Every source needs decoder inputs", nameof(decoderInputs));
            if (validation != null && (validation.Value.DecoderInputs == null || validation.Value.DecoderInputs.Count != validation.Value.Sources.Count))
                throw new ArgumentException("Every validation source needs decoder inputs", nameof(validation));
            var (training, split) = SplitIndexes(sources.Count, options, validation != null);
            MetricCollector collector = MetricCollector.For(options);

            Quad TrainMany(IReadOnlyList<int> batch, BatchOptions batchOptions) => network.TrainBatch(batch.Select(i => sources[i]).ToArray(), batch.Select(i => decoderInputs[i]).ToArray(),
                                                                                                    batch.Select(i => targets[i]).ToArray(), batchOptions);

            (Quad, Quad?) Validate()
            {
                if (validation != null)
                {
                    var (validationSources, validationInputs, validationTargets) = validation.Value;
                    return EvaluateSequences(network, Enumerable.Range(0, validationSources.Count).ToArray(), validationTargets,
                                             i => network.Propagate(validationSources[i], validationInputs[i]), network.OutputApplySoftMax, options.Accuracy, collector);
                }

                return EvaluateSequences(network, split, split.Select(i => targets[i]).ToArray(), i => network.Propagate(sources[i], decoderInputs[i]),
                                         network.OutputApplySoftMax, options.Accuracy, collector);
            }

            return Run(network, training, options, network.Optimizers,
                       (order, updated) => SequenceEpoch(network, order, options, null, TrainMany, i => network.Propagate(sources[i], decoderInputs[i]), i => targets[i], updated),
                       validation == null && split.Count == 0 ? null : Validate,
                       () => SaveModel(s => ModelSerializer.Save(network, s)), bytes => (TNetwork)LoadModel(bytes, ModelSerializer.LoadEncoderDecoder), collector);
        }

        /// <summary>
        /// Trains a graph neural network on graphs and their targets (one per node, null for unlabelled nodes, or one
        /// for the graph); see <see cref="FitSequences{TNetwork}"/>
        /// </summary>
        public static TrainingResult<TNetwork> FitGraphs<TNetwork>(TNetwork network, IReadOnlyList<GraphData> graphs, IReadOnlyList<Quad[][]> targets,
                                                                   TrainingOptions options = null, IReadOnlyList<GraphData> validationGraphs = null,
                                                                   IReadOnlyList<Quad[][]> validationTargets = null)
            where TNetwork : IGraphNeuralNetwork
        {
            if (network == null) throw new ArgumentNullException(nameof(network));
            CheckSamples(graphs, targets, validationGraphs, validationTargets, ref options);
            TrainingAugmentation.Reject(options, nameof(FitGraphs));
            var (training, split) = SplitIndexes(graphs.Count, options, validationGraphs != null);
            MetricCollector collector = MetricCollector.For(options);

            Quad TrainMany(IReadOnlyList<int> batch, BatchOptions batchOptions) => network.TrainBatch(batch.Select(i => graphs[i]).ToArray(), batch.Select(i => targets[i]).ToArray(),
                                                                                                    batchOptions);

            (Quad, Quad?) Validate() => validationGraphs != null
                ? EvaluateSequences(network, validationGraphs, validationTargets, network.Propagate, network.OutputApplySoftMax, options.Accuracy, collector)
                : EvaluateSequences(network, split.Select(i => graphs[i]).ToArray(), split.Select(i => targets[i]).ToArray(), network.Propagate,
                                    network.OutputApplySoftMax, options.Accuracy, collector);

            return Run(network, training, options, network.Optimizers,
                       (order, updated) => SequenceEpoch(network, order, options, null, TrainMany, i => network.Propagate(graphs[i]), i => targets[i], updated),
                       validationGraphs == null && split.Count == 0 ? null : Validate,
                       () => SaveModel(s => ModelSerializer.Save(network, s)), bytes => (TNetwork)LoadModel(bytes, ModelSerializer.LoadGraphNeuralNetwork), collector);
        }

        /// <summary>
        /// The epochs: shuffling, validation, the best network, early stopping, divergence, the callback and the learning
        /// rate schedule, the same for every kind of network
        /// </summary>
        private static TrainingResult<TNetwork> Run<TNetwork>(TNetwork network, List<int> training, TrainingOptions options, IEnumerable<Abstractions.Optimizers.LearningRateOptimizer> optimizers,
                                                              Func<List<int>, Action, (Quad Loss, Quad? Accuracy)> epochOf, Func<(Quad Loss, Quad? Accuracy)> validate,
                                                              Func<byte[]> snapshotOf, Func<byte[], TNetwork> restore, MetricCollector collector = null,
                                                              TrainingAugmentation augmentation = null)
        {
            if (training.Count == 0) throw new ArgumentException("The validation split leaves no training samples", nameof(options));
            CheckMonitor(options, validate != null && collector != null);

            if (options.Schedule != null && optimizers == null) throw new NotSupportedException($"A {network.GetType().Name} has no optimizers to schedule");

            // checkpoints on disk, and the state of the training a checkpoint continues
            TrainingCheckpoints checkpoints = TrainingCheckpoints.Start(network, options);
            TrainingProgress resumed = checkpoints?.Resume(training, optimizers, options.Schedule != null, augmentation);

            Utils.ReplayableRandom random = resumed?.Random ?? new Utils.ReplayableRandom(options.Seed ?? Random.Shared.Next());
            var scheduler = options.Schedule == null ? null : new Optimizers.LearningRateScheduler(optimizers, options.Schedule);
            if (resumed != null) scheduler?.Resume(resumed.ScheduleStep);
            Action updated = scheduler == null ? () => { } : scheduler.Advance;
            var history = resumed?.History ?? new List<EpochResult>();
            Quad? best = resumed?.Best, bestLoss = resumed?.BestLoss;
            int bestEpoch = resumed?.BestEpoch ?? 0, sinceBest = resumed?.SinceBest ?? 0;
            byte[] snapshot = options.KeepBestNetwork ? resumed?.Snapshot : null;
            bool stoppedEarly = options.Patience.HasValue && sinceBest > options.Patience.Value, diverged = false, cancelled = false, canSnapshot = options.KeepBestNetwork;

            TrainingProgress Progress(int epoch) => new TrainingProgress
            {
                Epoch = epoch, History = history, Best = best, BestLoss = bestLoss, BestEpoch = bestEpoch, SinceBest = sinceBest, Random = random, Order = training,
                Scheduler = scheduler, Augmentation = augmentation?.State
            };

            try
            {
                for (int epoch = (resumed?.Epoch ?? 0) + 1; !stoppedEarly && epoch <= options.Epochs; epoch++)
                {
                    if (options.Shuffle) Shuffle(training, random);

                    (Quad trainingLoss, Quad? trainingAccuracy) = epochOf(training, updated);
                    Quad? validationLoss = null, validationAccuracy = null;
                    IReadOnlyDictionary<Abstractions.Enums.Metric, Quad> validationMetrics = null;
                    if (validate != null)
                    {
                        collector?.Clear();
                        (Quad loss, Quad? accuracy) = validate();
                        validationLoss = loss;
                        validationAccuracy = accuracy;
                        validationMetrics = collector?.Compute();
                    }

                    Quad monitored = validationLoss ?? trainingLoss;
                    diverged = !float.IsFinite((float)trainingLoss) || !float.IsFinite((float)monitored);
                    Quad watched = options.MonitorMetric.HasValue ? validationMetrics[options.MonitorMetric.Value] : monitored;
                    bool improved = !diverged && IsImprovement(watched, best, options);
                    if (improved)
                    {
                        best = watched;
                        bestLoss = monitored;
                        bestEpoch = epoch;
                        sinceBest = 0;
                        if (canSnapshot)
                        {
                            try
                            {
                                snapshot = snapshotOf();
                            }
                            catch (NotSupportedException)
                            {
                                // a network that cannot be saved has no best copy
                                canSnapshot = false;
                                snapshot = null;
                            }
                        }

                        checkpoints?.SaveBest(snapshot);
                    }
                    else
                    {
                        sinceBest++;
                    }

                    var result = new EpochResult
                    {
                        Epoch = epoch,
                        TrainingLoss = trainingLoss,
                        ValidationLoss = validationLoss,
                        TrainingAccuracy = trainingAccuracy,
                        ValidationAccuracy = validationAccuracy,
                        ValidationMetrics = validationMetrics,
                        Improved = improved,
                        LearningRateFactor = scheduler?.Factor
                    };
                    history.Add(result);

                    if (diverged) break;
                    checkpoints?.EpochEnded(Progress(epoch), epoch == options.Epochs || (options.Patience.HasValue && sinceBest > options.Patience.Value));
                    if (options.EpochCompleted != null && !options.EpochCompleted(result))
                    {
                        cancelled = true;
                        checkpoints?.EpochEnded(Progress(epoch), true);
                        break;
                    }

                    if (options.Patience.HasValue && sinceBest > options.Patience.Value)
                    {
                        stoppedEarly = true;
                        break;
                    }
                }
            }
            finally
            {
                // the learning rates are as before, so training again starts the schedule from them
                scheduler?.Restore();
            }

            return new TrainingResult<TNetwork>
            {
                History = history,
                BestEpoch = bestEpoch,
                BestLoss = bestLoss,
                BestMetric = options.MonitorMetric.HasValue ? best : null,
                BestNetwork = snapshot == null ? default : restore(snapshot),
                StoppedEarly = stoppedEarly,
                Diverged = diverged,
                Cancelled = cancelled
            };
        }

        /// <summary>
        /// Mean loss of the samples, propagated outside training mode without training; with the accuracy when
        /// <paramref name="accuracy"/> is set
        /// </summary>
        public static (Quad Loss, Quad? Accuracy) Evaluate(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, bool accuracy = false) =>
            Evaluate(network, inputs, targets, accuracy, null);

        private static (Quad Loss, Quad? Accuracy) Evaluate(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, bool accuracy, MetricCollector collector)
        {
            ArgumentNullException.ThrowIfNull(network);
            ArgumentNullException.ThrowIfNull(inputs);
            ArgumentNullException.ThrowIfNull(targets);
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));
            if (inputs.Count == 0) throw new ArgumentException("At least one sample is needed", nameof(inputs));

            ITrainingMode modal = network as ITrainingMode;
            bool training = modal?.Training ?? false;
            if (modal != null) modal.Training = false;
            try
            {
                double loss = 0;
                int correct = 0;
                for (int i = 0; i < inputs.Count; i++)
                {
                    Quad[] outputs = network.Propagate(inputs[i]);
                    if (accuracy && IsCorrect(outputs, targets[i])) correct++;
                    collector?.Add(outputs, targets[i]);
                    loss += (float)network.Loss(targets[i]);
                }

                return ((Quad)(loss / inputs.Count), accuracy ? (Quad)((double)correct / inputs.Count) : null);
            }
            finally
            {
                if (modal != null) modal.Training = training;
            }
        }

        private static void Validate(IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, TrainingOptions options)
        {
            if (inputs.Count != targets.Count) throw new ArgumentException("Every input needs a target", nameof(targets));
            if (inputs.Count == 0) throw new ArgumentException("At least one sample is needed", nameof(inputs));
            if (options.Epochs < 1) throw new ArgumentOutOfRangeException(nameof(options), options.Epochs, "At least one epoch is needed");
            if (options.BatchSize < 1) throw new ArgumentOutOfRangeException(nameof(options), options.BatchSize, "The batch size must be at least 1");
            CheckAccumulation(options);
            if (!(options.ValidationSplit >= 0 && options.ValidationSplit < 1))
                throw new ArgumentOutOfRangeException(nameof(options), options.ValidationSplit, "The validation split must be in [0, 1)");
            if (options.Patience < 0) throw new ArgumentOutOfRangeException(nameof(options), options.Patience, "The patience must not be negative");
            if (!(options.MinDelta >= 0) || float.IsInfinity(options.MinDelta))
                throw new ArgumentOutOfRangeException(nameof(options), options.MinDelta, "The least improvement must be a non-negative number");
            if ((options.ValidationInputs == null) != (options.ValidationTargets == null))
                throw new ArgumentException("Validation inputs and targets go together", nameof(options));
            if (options.ValidationInputs != null)
            {
                if (options.ValidationSplit > 0) throw new ArgumentException("Give validation data or a validation split, not both", nameof(options));
                if (options.ValidationInputs.Count != options.ValidationTargets.Count)
                    throw new ArgumentException("Every validation input needs a target", nameof(options));
                if (options.ValidationInputs.Count == 0) throw new ArgumentException("The validation data holds no samples", nameof(options));
            }
        }

        /// <summary>
        /// The indexes of the training samples and the validation data, given or split off the end
        /// </summary>
        private static (List<int> Training, IReadOnlyList<Quad[]> Inputs, IReadOnlyList<Quad[]> Targets) Split(IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets,
                                                                                                             TrainingOptions options)
        {
            int validation = options.ValidationInputs == null ? (int)Math.Floor(inputs.Count * (double)options.ValidationSplit) : 0;
            if (options.ValidationSplit > 0 && validation == 0) throw new ArgumentException("The validation split keeps no samples apart", nameof(options));

            int count = inputs.Count - validation;
            var training = new List<int>(count);
            for (int i = 0; i < count; i++) training.Add(i);

            if (options.ValidationInputs != null) return (training, options.ValidationInputs, options.ValidationTargets);
            if (validation == 0) return (training, null, null);

            var validationInputs = new Quad[validation][];
            var validationTargets = new Quad[validation][];
            for (int i = 0; i < validation; i++)
            {
                validationInputs[i] = inputs[count + i];
                validationTargets[i] = targets[count + i];
            }

            return (training, validationInputs, validationTargets);
        }

        private static void CheckAccumulation(TrainingOptions options)
        {
            if (options.GradientAccumulationSteps < 1)
                throw new ArgumentOutOfRangeException(nameof(options), options.GradientAccumulationSteps, "At least one batch per update is needed");
            if (options.BatchOptions?.AccumulateGradients == true)
                throw new ArgumentException("The training loop accumulates gradients by GradientAccumulationSteps, not by BatchOptions.AccumulateGradients", nameof(options));
        }

        /// <summary>
        /// Whether every batch goes through <c>TrainBatch</c>: batches of more than one sample, clipping, which needs the
        /// gradient of the batch, and gradient accumulation
        /// </summary>
        private static bool TrainsInBatches(TrainingOptions options) =>
            options.BatchSize > 1 || options.BatchOptions?.MaxGradientNorm > 0 || options.GradientAccumulationSteps > 1;

        /// <summary>
        /// The batch options of the batch that starts at <paramref name="start"/> of an epoch of <paramref name="count"/>
        /// samples, and whether it updates the weights: with gradient accumulation only the last batch of every group of
        /// <see cref="TrainingOptions.GradientAccumulationSteps"/> and the last batch of the epoch do
        /// </summary>
        private static BatchOptions BatchOptionsAt(TrainingOptions options, int start, int count, out bool update)
        {
            int steps = options.GradientAccumulationSteps;
            update = steps == 1 || ((start / options.BatchSize) + 1) % steps == 0 || start + options.BatchSize >= count;
            if (steps == 1) return options.BatchOptions;

            BatchOptions given = options.BatchOptions ?? new BatchOptions();
            return new BatchOptions
            {
                ChunkSize = given.ChunkSize,
                MaxDegreeOfParallelism = given.MaxDegreeOfParallelism,
                MaxGradientNorm = given.MaxGradientNorm,
                AccumulateGradients = !update
            };
        }

        /// <summary>
        /// TrainBatch of the network for batches of more than one sample
        /// </summary>
        private static Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> BatchTrainer(INetwork network, TrainingOptions options)
        {
            // clipping needs the gradient of the batch, so a batch of one sample goes through TrainBatch too, and so
            // does gradient accumulation
            if (!TrainsInBatches(options)) return null;

            return network switch
            {
                IMatrixNetwork matrix => matrix.TrainBatch,
                IConvolutionalNetwork convolutional => convolutional.TrainBatch,
                _ => throw new NotSupportedException($"A {network.GetType().Name} trains sample by sample; use a batch size of 1 without clipping or gradient accumulation")
            };
        }

        private static (Quad Loss, Quad? Accuracy) Epoch(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, List<int> order,
                                                          TrainingOptions options, Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> trainBatch,
                                                          Action updated, TrainingAugmentation augmentation = null)
        {
            double loss = 0;
            int correct = 0;

            if (trainBatch == null)
            {
                foreach (int i in order)
                {
                    (Quad[] input, Quad[] target) = augmentation == null ? (inputs[i], targets[i]) : augmentation.AugmentSample(inputs[i], targets[i]);
                    Quad[] outputs = network.Propagate(input);
                    if (options.Accuracy && IsCorrect(outputs, target)) correct++;
                    loss += (float)network.Backpropagate(target);
                    updated();
                }
            }
            else
            {
                for (int start = 0; start < order.Count; start += options.BatchSize)
                {
                    int size = Math.Min(options.BatchSize, order.Count - start);
                    var batchInputs = new Quad[size][];
                    var batchTargets = new Quad[size][];
                    for (int k = 0; k < size; k++)
                    {
                        batchInputs[k] = inputs[order[start + k]];
                        batchTargets[k] = targets[order[start + k]];
                    }

                    // new draws for every batch, so every epoch sees other versions of the samples
                    augmentation?.AugmentBatch(batchInputs, batchTargets);

                    // the accuracy of the weights before the step, measured on the samples it trains on
                    if (options.Accuracy)
                    {
                        for (int k = 0; k < size; k++)
                        {
                            if (IsCorrect(network.Propagate(batchInputs[k]), batchTargets[k])) correct++;
                        }
                    }

                    loss += (float)trainBatch(batchInputs, batchTargets, BatchOptionsAt(options, start, order.Count, out bool update)) * (double)size;
                    if (update) updated();
                }
            }

            return ((Quad)(loss / order.Count), options.Accuracy ? (Quad)((double)correct / order.Count) : null);
        }

        /// <summary>
        /// The largest output is the largest target; for one output, both are on the same side of 0.5
        /// </summary>
        private static bool IsCorrect(Quad[] outputs, Quad[] targets)
        {
            if (outputs.Length == 1) return ((float)outputs[0] >= 0.5f) == ((float)targets[0] >= 0.5f);

            return ArgMax(outputs) == ArgMax(targets);
        }

        private static int ArgMax(Quad[] values)
        {
            int best = 0;
            for (int i = 1; i < values.Length; i++)
            {
                if ((float)values[i] > (float)values[best]) best = i;
            }

            return best;
        }

        /// <summary>
        /// The optimizers of a network that has them, for a learning rate schedule
        /// </summary>
        private static IEnumerable<Abstractions.Optimizers.LearningRateOptimizer> Optimizers(INetwork network) => network switch
        {
            IMatrixNetwork matrix => matrix.Optimizers,
            IConvolutionalNetwork convolutional => convolutional.Optimizers,
            IGraphNetwork graph => graph.Optimizers,
            IVectorNetwork vector => vector.Optimizers,
            _ => null
        };

        /// <summary>
        /// Checks samples and targets of the sequence kinds, and the options
        /// </summary>
        private static void CheckSamples<TSample, TValidation>(IReadOnlyList<TSample> samples, IReadOnlyList<Quad[][]> targets, IReadOnlyList<TValidation> validationSamples,
                                                         IReadOnlyList<Quad[][]> validationTargets, ref TrainingOptions options)
        {
            ArgumentNullException.ThrowIfNull(samples);
            ArgumentNullException.ThrowIfNull(targets);
            options ??= new TrainingOptions();
            if (samples.Count != targets.Count) throw new ArgumentException("Every sample needs targets", nameof(targets));
            if (samples.Count == 0) throw new ArgumentException("At least one sample is needed", nameof(samples));
            if (options.Epochs < 1) throw new ArgumentOutOfRangeException(nameof(options), options.Epochs, "At least one epoch is needed");
            if (options.BatchSize < 1) throw new ArgumentOutOfRangeException(nameof(options), options.BatchSize, "The batch size must be at least 1");
            CheckAccumulation(options);
            if (!(options.ValidationSplit >= 0 && options.ValidationSplit < 1))
                throw new ArgumentOutOfRangeException(nameof(options), options.ValidationSplit, "The validation split must be in [0, 1)");
            if (options.Patience < 0) throw new ArgumentOutOfRangeException(nameof(options), options.Patience, "The patience must not be negative");
            if (!(options.MinDelta >= 0) || float.IsInfinity(options.MinDelta))
                throw new ArgumentOutOfRangeException(nameof(options), options.MinDelta, "The least improvement must be a non-negative number");
            if (options.ValidationInputs != null) throw new ArgumentException("Pass validation sequences as parameters; ValidationInputs holds vectors", nameof(options));
            if ((validationSamples == null) != (validationTargets == null)) throw new ArgumentException("Validation samples and targets go together", nameof(validationTargets));
            if (validationSamples != null)
            {
                if (options.ValidationSplit > 0) throw new ArgumentException("Give validation data or a validation split, not both", nameof(options));
                if (validationSamples.Count != validationTargets.Count) throw new ArgumentException("Every validation sample needs targets", nameof(validationTargets));
                if (validationSamples.Count == 0) throw new ArgumentException("The validation data holds no samples", nameof(validationSamples));
            }
        }

        /// <summary>
        /// Training indexes, and the validation indexes split off the end
        /// </summary>
        private static (List<int> Training, List<int> Validation) SplitIndexes(int count, TrainingOptions options, bool validationGiven)
        {
            int validation = validationGiven ? 0 : (int)Math.Floor(count * (double)options.ValidationSplit);
            if (options.ValidationSplit > 0 && validation == 0) throw new ArgumentException("The validation split keeps no samples apart", nameof(options));

            return (Enumerable.Range(0, count - validation).ToList(), Enumerable.Range(count - validation, validation).ToList());
        }

        /// <summary>
        /// One epoch of a sequence kind: TrainBatch per batch, or Propagate and Backpropagate per sample when the network
        /// has no TrainBatch and nothing needs it. The loss is the mean per sample; the accuracy that of the positions with
        /// targets, measured before the step
        /// </summary>
        private static (Quad Loss, Quad? Accuracy) SequenceEpoch(object network, List<int> order, TrainingOptions options, Func<int, Quad> trainOne,
                                                                 Func<IReadOnlyList<int>, BatchOptions, Quad> trainMany, Func<int, Quad[][]> propagate, Func<int, Quad[][]> targetsOf,
                                                                 Action updated)
        {
            double loss = 0;
            int correct = 0, counted = 0;
            bool single = !TrainsInBatches(options) && trainOne != null;
            for (int start = 0; start < order.Count; start += options.BatchSize)
            {
                int size = Math.Min(options.BatchSize, order.Count - start);
                List<int> batch = order.GetRange(start, size);
                if (options.Accuracy)
                {
                    foreach (int i in batch) (correct, counted) = Count(propagate(i), targetsOf(i), correct, counted);
                }

                bool update = true;
                if (single)
                {
                    loss += (float)trainOne(batch[0]);
                }
                else
                {
                    try
                    {
                        loss += (float)trainMany(batch, BatchOptionsAt(options, start, order.Count, out update)) * (double)size;
                    }
                    catch (NotSupportedException) when (trainOne != null && size == 1 && options.GradientAccumulationSteps == 1)
                    {
                        loss += (float)trainOne(batch[0]);
                    }
                }

                if (update) updated();
            }

            _ = network;
            return ((Quad)(loss / order.Count), options.Accuracy ? (Quad)(counted == 0 ? 0 : (double)correct / counted) : null);
        }

        /// <summary>
        /// Mean loss per sample (summed over its positions: cross entropy for soft-max outputs, half the squared error
        /// otherwise) outside training mode, with the accuracy of the positions with targets
        /// </summary>
        private static (Quad Loss, Quad? Accuracy) EvaluateSequences<TSample>(object network, IReadOnlyList<TSample> samples, IReadOnlyList<Quad[][]> targets,
                                                                             Func<TSample, Quad[][]> propagate, bool softMax, bool accuracy,
                                                                             MetricCollector collector = null)
        {
            ITrainingMode modal = network as ITrainingMode;
            bool training = modal?.Training ?? false;
            if (modal != null) modal.Training = false;
            try
            {
                double loss = 0;
                int correct = 0, counted = 0;
                for (int s = 0; s < samples.Count; s++)
                {
                    Quad[][] outputs = propagate(samples[s]);
                    if (outputs.Length != targets[s].Length) throw new ArgumentException($"Sample {s} has {outputs.Length} outputs but {targets[s].Length} targets", nameof(targets));
                    for (int t = 0; t < outputs.Length; t++)
                    {
                        if (targets[s][t] == null) continue;
                        collector?.Add(outputs[t], targets[s][t]);
                        for (int i = 0; i < outputs[t].Length; i++)
                        {
                            float predicted = outputs[t][i], target = targets[s][t][i];
                            loss += softMax ? -target * Math.Log(Math.Max(predicted, 1e-7)) : 0.5 * (predicted - target) * (predicted - target);
                        }
                    }

                    if (accuracy) (correct, counted) = Count(outputs, targets[s], correct, counted);
                }

                return ((Quad)(loss / samples.Count), accuracy ? (Quad)(counted == 0 ? 0 : (double)correct / counted) : null);
            }
            finally
            {
                if (modal != null) modal.Training = training;
            }
        }

        private static (int Correct, int Counted) Count(Quad[][] outputs, Quad[][] targets, int correct, int counted)
        {
            for (int t = 0; t < Math.Min(outputs.Length, targets.Length); t++)
            {
                if (targets[t] == null) continue;
                counted++;
                if (IsCorrect(outputs[t], targets[t])) correct++;
            }

            return (correct, counted);
        }

        private static byte[] SaveModel(Action<Stream> save)
        {
            using var stream = new MemoryStream();
            save(stream);
            return stream.ToArray();
        }

        private static object LoadModel(byte[] bytes, Func<Stream, object> load)
        {
            using var stream = new MemoryStream(bytes);
            return load(stream);
        }

        private static void Shuffle(List<int> order, Random random)
        {
            for (int i = order.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        private static byte[] Snapshot(INetwork network)
        {
            using var stream = new MemoryStream();
            NetworkSerializer.Save(network, stream);
            return stream.ToArray();
        }

        private static TNetwork Restore<TNetwork>(byte[] snapshot)
            where TNetwork : INetwork
        {
            using var stream = new MemoryStream(snapshot);
            return NetworkSerializer.Load<TNetwork>(stream);
        }
    }
}
