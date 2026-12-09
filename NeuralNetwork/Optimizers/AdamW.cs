namespace ANN.Net.Optimizers
{
    /// <summary>
    /// Adam with decoupled weight decay (Loshchilov and Hutter, 2019): <see cref="Adam"/> whose
    /// <see cref="Abstractions.Optimizers.LearningRateOptimizer.WeightDecay"/> starts at 0.01
    /// </summary>
    internal sealed class AdamW : Adam
    {
        public const float DefaultWeightDecay = 0.01f;

        public AdamW()
        {
            WeightDecay = DefaultWeightDecay;
        }
    }
}
