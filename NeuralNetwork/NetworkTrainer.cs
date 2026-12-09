using System;
using System.Collections.Generic;
using System.IO;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;

namespace ANN.Net
{
    /// <summary>
    /// Training loop for networks that learn from targets: epochs over shuffled samples, sample by sample or in
    /// mini-batches, the loss of validation data after every epoch, early stopping and the best network
    /// </summary>
    public static class NetworkTrainer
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
            if (training.Count == 0) throw new ArgumentException("The validation split leaves no training samples", nameof(options));

            Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> trainBatch = BatchTrainer(network, options.BatchSize);
            var random = options.Seed.HasValue ? new Random(options.Seed.Value) : new Random();
            var history = new List<EpochResult>();
            Quad? best = null;
            int bestEpoch = 0, sinceBest = 0;
            byte[] snapshot = null;
            bool stoppedEarly = false, diverged = false, cancelled = false;

            for (int epoch = 1; epoch <= options.Epochs; epoch++)
            {
                if (options.Shuffle) Shuffle(training, random);

                (Quad trainingLoss, Quad? trainingAccuracy) = Epoch(network, inputs, targets, training, options, trainBatch);
                Quad? validationLoss = null, validationAccuracy = null;
                if (validationInputs != null)
                {
                    (Quad loss, Quad? accuracy) = Evaluate(network, validationInputs, validationTargets, options.Accuracy);
                    validationLoss = loss;
                    validationAccuracy = accuracy;
                }

                Quad monitored = validationLoss ?? trainingLoss;
                diverged = !float.IsFinite((float)trainingLoss) || !float.IsFinite((float)monitored);
                bool improved = !diverged && (best == null || (float)monitored < (float)best.Value - options.MinDelta);
                if (improved)
                {
                    best = monitored;
                    bestEpoch = epoch;
                    sinceBest = 0;
                    if (options.KeepBestNetwork) snapshot = Snapshot(network);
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
                    Improved = improved
                };
                history.Add(result);

                if (diverged) break;
                if (options.EpochCompleted != null && !options.EpochCompleted(result))
                {
                    cancelled = true;
                    break;
                }

                if (options.Patience.HasValue && sinceBest > options.Patience.Value)
                {
                    stoppedEarly = true;
                    break;
                }
            }

            return new TrainingResult<TNetwork>
            {
                History = history,
                BestEpoch = bestEpoch,
                BestLoss = best,
                BestNetwork = snapshot == null ? default : Restore<TNetwork>(snapshot),
                StoppedEarly = stoppedEarly,
                Diverged = diverged,
                Cancelled = cancelled
            };
        }

        /// <summary>
        /// Mean loss of the samples, propagated outside training mode without training; with the accuracy when
        /// <paramref name="accuracy"/> is set
        /// </summary>
        public static (Quad Loss, Quad? Accuracy) Evaluate(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, bool accuracy = false)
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

        /// <summary>
        /// TrainBatch of the network for batches of more than one sample
        /// </summary>
        private static Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> BatchTrainer(INetwork network, int batchSize)
        {
            if (batchSize == 1) return null;

            return network switch
            {
                IMatrixNetwork matrix => matrix.TrainBatch,
                IConvolutionalNetwork convolutional => convolutional.TrainBatch,
                _ => throw new NotSupportedException($"A {network.GetType().Name} trains sample by sample; use a batch size of 1")
            };
        }

        private static (Quad Loss, Quad? Accuracy) Epoch(INetwork network, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, List<int> order,
                                                          TrainingOptions options, Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>, BatchOptions, Quad> trainBatch)
        {
            double loss = 0;
            int correct = 0;

            if (trainBatch == null)
            {
                foreach (int i in order)
                {
                    Quad[] outputs = network.Propagate(inputs[i]);
                    if (options.Accuracy && IsCorrect(outputs, targets[i])) correct++;
                    loss += (float)network.Backpropagate(targets[i]);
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

                    // the accuracy of the weights before the step, measured on the samples it trains on
                    if (options.Accuracy)
                    {
                        for (int k = 0; k < size; k++)
                        {
                            if (IsCorrect(network.Propagate(batchInputs[k]), batchTargets[k])) correct++;
                        }
                    }

                    loss += (float)trainBatch(batchInputs, batchTargets, options.BatchOptions) * (double)size;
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
