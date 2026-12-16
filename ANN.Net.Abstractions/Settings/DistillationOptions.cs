using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// How <c>NetworkTrainer.Distill</c> trains a student network to imitate a teacher (knowledge distillation,
    /// Hinton et al. 2015). For a student with an exponential soft-max output the loss of a sample is
    /// α · T² · KL(softmax(z_t / T) ‖ softmax(z_s / T)) + (1 − α) · CE(y, softmax(z_s)), where z_t and z_s are the
    /// logits of teacher and student and y the label; a sample without a label is distilled with α = 1. For a student
    /// without a soft-max it is α · ½‖o_s − o_t‖² + (1 − α) · ½‖o_s − y‖² of the outputs
    /// </summary>
    public sealed class DistillationOptions
    {
        /// <summary>
        /// T, at least 1: how much the distributions are softened before they are compared, so that the small
        /// probabilities of the teacher (which classes it finds alike) count. 1 compares the distributions as they are.
        /// Not used without a soft-max
        /// </summary>
        public float Temperature { get; set; } = 4;

        /// <summary>
        /// α in [0, 1]: the weight of imitating the teacher; 1 − α is that of the labels. 0 is ordinary training on the
        /// labels with the cross entropy
        /// </summary>
        public float Alpha { get; set; } = 0.9f;

        /// <summary>
        /// Whether the teacher gives probabilities (the default) or logits
        /// </summary>
        public TeacherOutputType TeacherOutputs { get; set; } = TeacherOutputType.Probabilities;

        /// <summary>
        /// Epochs, mini-batches, shuffling, validation, early stopping and the learning rate schedule, as for
        /// <c>NetworkTrainer.Fit</c>; null uses the defaults of <see cref="TrainingOptions"/>
        /// </summary>
        public TrainingOptions Training { get; set; }
    }
}
