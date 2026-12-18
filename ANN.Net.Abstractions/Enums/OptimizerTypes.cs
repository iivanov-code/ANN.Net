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
        AdamW = 8,

        /// <summary>
        /// Adagrad (Duchi, Hazan and Singer, 2011) as <c>torch.optim.Adagrad</c>: divides the step by the root of the sum of
        /// all squared gradients so far (ε = 1e-10, no learning rate decay, the sum starts at 0)
        /// </summary>
        Adagrad = 9,

        /// <summary>
        /// Adadelta (Zeiler, 2012) as <c>torch.optim.Adadelta</c>: the step is the gradient times the root of the
        /// moving average of the squared steps over that of the squared gradients (ρ = 0.9, ε = 1e-6), times the learning
        /// rate (1 in the paper and in PyTorch)
        /// </summary>
        Adadelta = 10,

        /// <summary>
        /// Lion (Chen et al., 2023): steps of the learning rate in the direction of the sign of an interpolation of the
        /// momentum and the gradient (β1 = 0.9), the momentum a moving average of the gradients (β2 = 0.99). Every step
        /// has the same size, so it takes a learning rate 3 to 10 times smaller than AdamW; the weight decay is decoupled
        /// </summary>
        Lion = 11,

        /// <summary>
        /// LAMB (You et al., 2020): the Adam step (β1 = 0.9, β2 = 0.999, ε = 1e-6) plus weight decay × value, scaled by the
        /// trust ratio ‖values‖ / ‖step‖ of the whole tensor, so every layer moves by about the same fraction of its
        /// weights. The weight decay is part of the step and goes through the trust ratio, as in the paper. A tensor of one
        /// value, and the one optimizer per value of layered and graph networks, take the trust ratio 1, where LAMB is
        /// Adam with the weight decay added to the step (AdamW)
        /// </summary>
        Lamb = 12
    }
}
