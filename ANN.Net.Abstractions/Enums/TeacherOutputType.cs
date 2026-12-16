namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// What the teacher of a knowledge distillation gives for every sample of a soft-max student
    /// </summary>
    public enum TeacherOutputType
    {
        /// <summary>
        /// A probability distribution, as networks with a soft-max output, compact networks and most ONNX classifiers
        /// give it. The logits are taken as ln p up to a constant, with p clamped at 1e-12, which gives the same
        /// tempered distribution softmax(z / T) = p^(1/T) / Σ p^(1/T)
        /// </summary>
        Probabilities = 0,

        /// <summary>
        /// The values before the soft-max (logits)
        /// </summary>
        Logits = 1
    }
}
