using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Models;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Distillation;
using ANN.Net.Serialization;

namespace ANN.Net
{
    /// <summary>
    /// Knowledge distillation: a student network learns to imitate a teacher, from the teacher's outputs and, where
    /// there are any, the labels
    /// </summary>
    public static partial class NetworkTrainer
    {
        /// <summary>
        /// Trains <paramref name="student"/> to imitate <paramref name="teacher"/> (knowledge distillation, Hinton et al.
        /// 2015), mixed with ordinary training on <paramref name="targets"/>; see <see cref="DistillationOptions"/> for the
        /// loss. The teacher is any function from the inputs to its outputs: probabilities (the default) or logits for a
        /// student with a soft-max output, the values to match for a student without one. It is called once per training
        /// input, one input after the other, before the first epoch.
        /// The labels may be null, or null for single inputs: those are distilled with α = 1 (transfer data). Students are
        /// neuron-graph, graph, matrix and convolutional networks; a soft-max student must use the exponential soft-max
        /// (<c>NetworkSettings.SoftMaxType = SoftMaxType.Exponential</c> for neuron-graph and matrix networks).
        /// Epochs, batches, shuffling, the learning rate schedule, early stopping and the best network are those of
        /// <see cref="Fit{TNetwork}"/>. The training loss is the mean distillation loss; the training accuracy that of
        /// the labelled samples (null without any). Validation (validation data with labels, or a validation split whose
        /// samples all have labels) measures the hard loss outside training mode: the cross entropy of the student's
        /// distribution for a soft-max student, half the squared error otherwise, with the accuracy
        /// </summary>
        public static TrainingResult<TStudent> Distill<TStudent>(TStudent student, Func<Quad[], Quad[]> teacher, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets,
                                                                 DistillationOptions options = null)
            where TStudent : INetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            return DistillVectors(student, inputs, targets, options, samples => samples.Select(x => teacher(x)).ToArray(), nameof(teacher));
        }

        /// <summary>
        /// <see cref="Distill{TStudent}(TStudent, Func{Quad[], Quad[]}, IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]}, DistillationOptions)"/>
        /// with a trained network as the teacher, propagated outside training mode (no dropout)
        /// </summary>
        public static TrainingResult<TStudent> Distill<TStudent>(TStudent student, INetwork teacher, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets,
                                                                 DistillationOptions options = null)
            where TStudent : INetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            if (ReferenceEquals(teacher, student)) throw new ArgumentException("The teacher must be another network than the student", nameof(teacher));
            return DistillVectors(student, inputs, targets, options,
                                  samples => WithoutTraining(teacher, () => samples.Select(x => (Quad[])teacher.Propagate(x)?.Clone()).ToArray()), nameof(teacher));
        }

        /// <summary>
        /// <see cref="Distill{TStudent}(TStudent, Func{Quad[], Quad[]}, IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]}, DistillationOptions)"/>
        /// with a compact network or an ONNX model (<c>OnnxImporter.Load</c>) as the teacher, propagated on several threads
        /// </summary>
        public static TrainingResult<TStudent> Distill<TStudent>(TStudent student, ICompactNetwork teacher, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets,
                                                                 DistillationOptions options = null)
            where TStudent : INetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            return DistillVectors(student, inputs, targets, options, samples => teacher.PropagateBatch(samples.Select(Floats).ToList()).Select(Quads).ToArray(), nameof(teacher));
        }

        /// <summary>
        /// Knowledge distillation of a sequence network (a transformer or a recurrent network) with one output vector per
        /// position: the loss of <see cref="DistillationOptions"/> at every position, summed over the positions of a
        /// sequence. The teacher gives one output vector per position of a sequence. Labels may be null, null for a
        /// sequence or null for a position: those positions are distilled with α = 1. Batches, validation (with labels;
        /// positions without a label add nothing) and the best network are those of <see cref="FitSequences{TNetwork}"/>;
        /// see <see cref="Distill{TStudent}(TStudent, Func{Quad[], Quad[]}, IReadOnlyList{Quad[]}, IReadOnlyList{Quad[]}, DistillationOptions)"/>
        /// </summary>
        public static TrainingResult<TStudent> DistillSequences<TStudent>(TStudent student, Func<Quad[][], Quad[][]> teacher, IReadOnlyList<Quad[][]> sequences,
                                                                          IReadOnlyList<Quad[][]> targets, DistillationOptions options = null,
                                                                          IReadOnlyList<Quad[][]> validationSequences = null, IReadOnlyList<Quad[][]> validationTargets = null)
            where TStudent : ISequenceNetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            return DistillSequenceSamples(student, sequences, targets, options, validationSequences, validationTargets, samples => samples.Select(x => teacher(x)).ToArray(),
                                          nameof(teacher));
        }

        /// <summary>
        /// <see cref="DistillSequences{TStudent}(TStudent, Func{Quad[][], Quad[][]}, IReadOnlyList{Quad[][]}, IReadOnlyList{Quad[][]}, DistillationOptions, IReadOnlyList{Quad[][]}, IReadOnlyList{Quad[][]})"/>
        /// with a trained sequence network as the teacher, propagated outside training mode
        /// </summary>
        public static TrainingResult<TStudent> DistillSequences<TStudent>(TStudent student, ISequenceNetwork teacher, IReadOnlyList<Quad[][]> sequences,
                                                                          IReadOnlyList<Quad[][]> targets, DistillationOptions options = null,
                                                                          IReadOnlyList<Quad[][]> validationSequences = null, IReadOnlyList<Quad[][]> validationTargets = null)
            where TStudent : ISequenceNetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            if (ReferenceEquals(teacher, student)) throw new ArgumentException("The teacher must be another network than the student", nameof(teacher));
            return DistillSequenceSamples(student, sequences, targets, options, validationSequences, validationTargets,
                                          samples => WithoutTraining(teacher, () => samples.Select(x => teacher.Propagate(x)?.Select(v => (Quad[])v?.Clone()).ToArray()).ToArray()),
                                          nameof(teacher));
        }

        /// <summary>
        /// <see cref="DistillSequences{TStudent}(TStudent, Func{Quad[][], Quad[][]}, IReadOnlyList{Quad[][]}, IReadOnlyList{Quad[][]}, DistillationOptions, IReadOnlyList{Quad[][]}, IReadOnlyList{Quad[][]})"/>
        /// with a compact transformer as the teacher, propagated on several threads
        /// </summary>
        public static TrainingResult<TStudent> DistillSequences<TStudent>(TStudent student, ICompactSequenceNetwork teacher, IReadOnlyList<Quad[][]> sequences,
                                                                          IReadOnlyList<Quad[][]> targets, DistillationOptions options = null,
                                                                          IReadOnlyList<Quad[][]> validationSequences = null, IReadOnlyList<Quad[][]> validationTargets = null)
            where TStudent : ISequenceNetwork
        {
            ArgumentNullException.ThrowIfNull(teacher);
            return DistillSequenceSamples(student, sequences, targets, options, validationSequences, validationTargets,
                                          samples => teacher.PropagateBatch(samples.Select(x => x.Select(Floats).ToArray()).ToList()).Select(x => x.Select(Quads).ToArray()).ToArray(),
                                          nameof(teacher));
        }

        private static TrainingResult<TStudent> DistillVectors<TStudent>(TStudent student, IReadOnlyList<Quad[]> inputs, IReadOnlyList<Quad[]> targets, DistillationOptions options,
                                                                         Func<IReadOnlyList<Quad[]>, IReadOnlyList<Quad[]>> teach, string teacherName)
            where TStudent : INetwork
        {
            if (student == null) throw new ArgumentNullException(nameof(student));
            ArgumentNullException.ThrowIfNull(inputs);
            options ??= new DistillationOptions();
            TrainingOptions training = options.Training ?? new TrainingOptions();
            CheckDistillation(options);
            IDistillationStudent<Quad[], Quad[]> hook = StudentOf<Quad[], Quad[]>(student);
            bool softMax = IsSoftMax(hook, student);
            if (targets != null && targets.Count != inputs.Count) throw new ArgumentException("Every input needs a label, or null for an unlabelled one", nameof(targets));

            IReadOnlyList<Quad[]> labels = targets ?? new Quad[inputs.Count][];
            Validate(inputs, labels, training);
            CheckBatches(hook, training);
            if (inputs.Any(x => x == null)) throw new ArgumentException("An input is null", nameof(inputs));
            CheckLabels(labels, hook.LogitCount, nameof(targets));

            (List<int> order, IReadOnlyList<Quad[]> validationInputs, IReadOnlyList<Quad[]> validationTargets) = Split(inputs, labels, training);
            if (validationTargets != null)
            {
                if (validationTargets.Any(x => x == null)) throw new ArgumentException("Every validation sample needs a label", nameof(options));
                CheckLabels(validationTargets, hook.LogitCount, nameof(options));
            }

            // the teacher once per training input, kept by the index of the input, whatever order the epochs visit
            IReadOnlyList<Quad[]> taught = teach(order.Select(i => inputs[i]).ToArray());
            CheckTaught(taught?.Count, order.Count, teacherName);
            var teacherTargets = new double[inputs.Count][];
            for (int k = 0; k < order.Count; k++)
            {
                teacherTargets[order[k]] = TeacherTarget(taught[k], hook.LogitCount, softMax, options, $"input {order[k]}", teacherName);
            }

            (double Loss, Quad[] Gradients, int Correct, int Counted) LossOf(int i, Quad[] logits) => OutputLoss(logits, teacherTargets[i], labels[i], softMax, options);

            Evaluation.MetricCollector collector = Evaluation.MetricCollector.For(training);
            return Run(student, order, training, Optimizers(student),
                       (epochOrder, updated) => DistillEpoch(hook, inputs, epochOrder, training, LossOf, updated),
                       validationInputs == null
                           ? null
                           : () => EvaluateSequences(student, validationInputs, validationTargets.Select(x => new[] { x }).ToArray(), x => new[] { student.Propagate(x) },
                                                     softMax, training.Accuracy, collector),
                       () => Snapshot(student), Restore<TStudent>, collector);
        }

        private static TrainingResult<TStudent> DistillSequenceSamples<TStudent>(TStudent student, IReadOnlyList<Quad[][]> sequences, IReadOnlyList<Quad[][]> targets,
                                                                                 DistillationOptions options, IReadOnlyList<Quad[][]> validationSequences,
                                                                                 IReadOnlyList<Quad[][]> validationTargets,
                                                                                 Func<IReadOnlyList<Quad[][]>, IReadOnlyList<Quad[][]>> teach, string teacherName)
            where TStudent : ISequenceNetwork
        {
            if (student == null) throw new ArgumentNullException(nameof(student));
            ArgumentNullException.ThrowIfNull(sequences);
            options ??= new DistillationOptions();
            CheckDistillation(options);
            IDistillationStudent<Quad[][], Quad[][]> hook = StudentOf<Quad[][], Quad[][]>(student);
            bool softMax = IsSoftMax(hook, student);
            if (targets != null && targets.Count != sequences.Count) throw new ArgumentException("Every sequence needs labels, or null for an unlabelled one", nameof(targets));

            IReadOnlyList<Quad[][]> labels = targets ?? new Quad[sequences.Count][][];
            TrainingOptions training = options.Training;
            CheckSamples(sequences, labels, validationSequences, validationTargets, ref training);
            CheckBatches(hook, training);
            for (int s = 0; s < sequences.Count; s++)
            {
                if (sequences[s] == null || sequences[s].Length == 0) throw new ArgumentException($"Sequence {s} is empty", nameof(sequences));
                CheckSequenceLabels(labels[s], sequences[s].Length, hook.LogitCount, $"sequence {s}", nameof(targets));
            }

            for (int s = 0; s < (validationSequences?.Count ?? 0); s++)
            {
                if (validationTargets[s] == null) throw new ArgumentException($"Validation sequence {s} needs labels", nameof(validationTargets));
                CheckSequenceLabels(validationTargets[s], validationSequences[s]?.Length ?? 0, hook.LogitCount, $"validation sequence {s}", nameof(validationTargets));
            }

            var (order, split) = SplitIndexes(sequences.Count, training, validationSequences != null);
            if (split.Any(i => labels[i] == null)) throw new ArgumentException("Every sequence of the validation split needs labels", nameof(targets));

            // the teacher once per training sequence, kept by the index of the sequence
            IReadOnlyList<Quad[][]> taught = teach(order.Select(i => sequences[i]).ToArray());
            CheckTaught(taught?.Count, order.Count, teacherName);
            var teacherTargets = new double[sequences.Count][][];
            for (int k = 0; k < order.Count; k++)
            {
                int index = order[k];
                Quad[][] positions = taught[k];
                if (positions == null || positions.Length != sequences[index].Length)
                    throw new ArgumentException($"The teacher gave {positions?.Length ?? 0} output vectors for the {sequences[index].Length} positions of sequence {index}", teacherName);

                teacherTargets[index] = positions.Select((x, t) => TeacherTarget(x, hook.LogitCount, softMax, options, $"position {t} of sequence {index}", teacherName)).ToArray();
            }

            (double Loss, Quad[][] Gradients, int Correct, int Counted) LossOf(int i, Quad[][] logits)
            {
                double[][] teacher = teacherTargets[i];
                if (logits.Length != teacher.Length) throw new InvalidOperationException($"The student gave {logits.Length} output vectors for the {teacher.Length} positions of sequence {i}");

                var gradients = new Quad[logits.Length][];
                double loss = 0;
                int correct = 0, counted = 0;
                for (int t = 0; t < logits.Length; t++)
                {
                    (double value, gradients[t], int right, int labelled) = OutputLoss(logits[t], teacher[t], labels[i]?[t], softMax, options);
                    loss += value;
                    correct += right;
                    counted += labelled;
                }

                return (loss, gradients, correct, counted);
            }

            Evaluation.MetricCollector collector = Evaluation.MetricCollector.For(training);
            (Quad, Quad?) Validate() => validationSequences != null
                ? EvaluateSequences(student, validationSequences, validationTargets, student.Propagate, softMax, training.Accuracy, collector)
                : EvaluateSequences(student, split.Select(i => sequences[i]).ToArray(), split.Select(i => labels[i]).ToArray(), student.Propagate, softMax, training.Accuracy,
                                    collector);

            return Run(student, order, training, student.Optimizers,
                       (epochOrder, updated) => DistillEpoch(hook, sequences, epochOrder, training, LossOf, updated),
                       validationSequences == null && split.Count == 0 ? null : Validate,
                       () => SaveModel(s => ModelSerializer.Save(student, s)), bytes => (TStudent)LoadModel(bytes, ModelSerializer.LoadSequence), collector);
        }

        /// <summary>
        /// One epoch of distillation: sample by sample through the student's logits, or batch by batch on its replicas.
        /// The loss is the mean per sample; the accuracy that of the labelled outputs, measured before their step
        /// </summary>
        private static (Quad Loss, Quad? Accuracy) DistillEpoch<TSample, TOutput>(IDistillationStudent<TSample, TOutput> student, IReadOnlyList<TSample> samples, List<int> order,
                                                                                  TrainingOptions options,
                                                                                  Func<int, TOutput, (double Loss, TOutput Gradients, int Correct, int Counted)> lossOf,
                                                                                  Action updated)
        {
            double loss = 0;
            int correct = 0, counted = 0;
            if (!Batched(options))
            {
                foreach (int i in order)
                {
                    (double value, TOutput gradients, int right, int labelled) = lossOf(i, student.PropagateLogits(samples[i]));
                    student.BackpropagateLogits(gradients);
                    loss += value;
                    correct += right;
                    counted += labelled;
                    updated();
                }
            }
            else
            {
                for (int start = 0; start < order.Count; start += options.BatchSize)
                {
                    List<int> batch = order.GetRange(start, Math.Min(options.BatchSize, order.Count - start));
                    var right = new int[batch.Count];
                    var labelled = new int[batch.Count];
                    Quad mean = student.TrainLogits(batch.Select(i => samples[i]).ToArray(), (int k, TOutput logits, out TOutput gradients) =>
                    {
                        (double value, gradients, right[k], labelled[k]) = lossOf(batch[k], logits);
                        return (Quad)value;
                    }, BatchOptionsAt(options, start, order.Count, out bool update));

                    loss += (float)mean * (double)batch.Count;
                    correct += right.Sum();
                    counted += labelled.Sum();
                    if (update) updated();
                }
            }

            return ((Quad)(loss / order.Count), options.Accuracy && counted > 0 ? (Quad)((double)correct / counted) : null);
        }

        /// <summary>
        /// The loss of one output vector, its gradient with respect to the logits, and whether it is labelled and right
        /// </summary>
        private static (double Loss, Quad[] Gradients, int Correct, int Counted) OutputLoss(Quad[] logits, double[] teacher, Quad[] label, bool softMax, DistillationOptions options)
        {
            var gradients = new Quad[logits.Length];
            Quad[] outputs = logits;
            double loss = softMax
                ? DistillationLoss.Classification(logits, teacher, label, options.Temperature, options.Alpha, gradients, out outputs)
                : DistillationLoss.Regression(logits, teacher, label, options.Alpha, gradients);
            return (loss, gradients, label != null && IsCorrect(outputs, label) ? 1 : 0, label == null ? 0 : 1);
        }

        private static bool Batched(TrainingOptions options) => TrainsInBatches(options);

        private static void CheckDistillation(DistillationOptions options)
        {
            if (!(options.Temperature >= 1) || float.IsInfinity(options.Temperature))
                throw new ArgumentOutOfRangeException(nameof(options), options.Temperature, "The temperature must be a finite number of at least 1");
            if (!(options.Alpha >= 0 && options.Alpha <= 1)) throw new ArgumentOutOfRangeException(nameof(options), options.Alpha, "Alpha must be in [0, 1]");
            if (!Enum.IsDefined(options.TeacherOutputs)) throw new ArgumentOutOfRangeException(nameof(options), options.TeacherOutputs, "Unknown kind of teacher outputs");
        }

        private static IDistillationStudent<TSample, TOutput> StudentOf<TSample, TOutput>(object student) =>
            student as IDistillationStudent<TSample, TOutput>
            ?? throw new NotSupportedException($"A {student.GetType().Name} cannot be distilled into; students are neuron-graph, graph, matrix and convolutional networks " +
                                               "(Distill), transformers and recurrent networks (DistillSequences)");

        /// <summary>
        /// Whether the student is distilled through its soft-max (true) or its outputs (false); refuses the others
        /// </summary>
        private static bool IsSoftMax<TSample, TOutput>(IDistillationStudent<TSample, TOutput> hook, object student) => hook.OutputKind switch
        {
            StudentOutput.SoftMax => true,
            StudentOutput.Linear => false,
            StudentOutput.DivideBySum => throw new ArgumentException(
                $"The soft-max of the {student.GetType().Name} divides by the sum of its outputs, but distillation needs the exponential soft-max: build the student " +
                "with NetworkSettings.SoftMaxType = SoftMaxType.Exponential", nameof(student)),
            _ => throw new ArgumentException(
                $"The {student.GetType().Name} gives its outputs in the scale of its min-max normalization; distill a student without ShouldNormalize", nameof(student))
        };

        private static void CheckBatches<TSample, TOutput>(IDistillationStudent<TSample, TOutput> student, TrainingOptions options)
        {
            Data.Augmentation.TrainingAugmentation.Reject(options, "Distillation");
            if (Batched(options) && !student.CanTrainBatches)
                throw new NotSupportedException($"A {student.GetType().Name} trains sample by sample; use a batch size of 1 without gradient clipping");
        }

        private static void CheckLabels(IReadOnlyList<Quad[]> labels, int count, string name)
        {
            for (int i = 0; i < labels.Count; i++)
            {
                if (labels[i] != null && labels[i].Length != count) throw new ArgumentException($"Label {i} has {labels[i].Length} values but the student has {count} outputs", name);
            }
        }

        private static void CheckSequenceLabels(Quad[][] labels, int length, int count, string sample, string name)
        {
            if (labels == null) return;
            if (labels.Length != length) throw new ArgumentException($"The labels of {sample} have {labels.Length} positions but the sequence has {length}", name);
            for (int t = 0; t < labels.Length; t++)
            {
                if (labels[t] != null && labels[t].Length != count)
                    throw new ArgumentException($"The label of position {t} of {sample} has {labels[t].Length} values but the student has {count} outputs", name);
            }
        }

        private static void CheckTaught(int? count, int expected, string teacherName)
        {
            if (count != expected) throw new ArgumentException($"The teacher gave {count ?? 0} outputs for {expected} samples", teacherName);
        }

        /// <summary>
        /// The tempered distribution of the teacher for a soft-max student, its outputs otherwise
        /// </summary>
        private static double[] TeacherTarget(Quad[] outputs, int count, bool softMax, DistillationOptions options, string sample, string teacherName)
        {
            if (outputs == null) throw new ArgumentException($"The teacher gave no outputs for {sample}", teacherName);
            if (outputs.Length != count) throw new ArgumentException($"The teacher gave {outputs.Length} outputs for {sample} but the student has {count}", teacherName);

            try
            {
                return softMax ? DistillationLoss.SoftTargets(outputs, options.Temperature, options.TeacherOutputs) : DistillationLoss.Values(outputs);
            }
            catch (ArgumentException e)
            {
                throw new ArgumentException($"{e.Message} ({sample})", teacherName, e);
            }
        }

        /// <summary>
        /// The work done with <paramref name="network"/> outside training mode, which is as before afterwards
        /// </summary>
        private static T WithoutTraining<T>(object network, Func<T> work)
        {
            ITrainingMode modal = network as ITrainingMode;
            bool training = modal?.Training ?? false;
            if (modal != null) modal.Training = false;
            try
            {
                return work();
            }
            finally
            {
                if (modal != null) modal.Training = training;
            }
        }

        private static float[] Floats(Quad[] values) => values?.Select(x => (float)x).ToArray();

        private static Quad[] Quads(float[] values) => values?.Select(x => (Quad)x).ToArray();
    }
}
