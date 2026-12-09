namespace ANN.Net.Abstractions.Enums
{
    public enum OptimizerTypes
    {
        Normal = 0,
        Adam = 1,
        AdaMax = 2,
        Nadam = 3,
        AmsGrad = 4,
        RMSprop = 5,
        Momentum = 6,
        Nesterov = 7,

        /// <summary>
        /// Adam with decoupled weight decay (Loshchilov and Hutter), 0.01 unless
        /// <see cref="Optimizers.LearningRateOptimizer.WeightDecay"/> is set; the usual optimizer of transformers
        /// </summary>
        AdamW = 8
    }
}
