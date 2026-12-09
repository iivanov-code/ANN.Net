namespace ANN.Net.Abstractions.Optimizers
{
    public abstract class LearningRateOptimizer
    {
        private float weightDecay;

        public Rate LearningRate { get; set; }

        /// <summary>
        /// Decoupled weight decay (Loshchilov and Hutter): every step first shrinks the values by
        /// learning rate × weight decay of themselves, then applies the update of the optimizer, so the decay does not
        /// pass through the moving averages of Adam-like optimizers. 0 (the default) turns it off; with Adam this is
        /// AdamW. Applies to every value the optimizer updates, biases included
        /// </summary>
        public float WeightDecay
        {
            get => weightDecay;
            set
            {
                if (!(value >= 0) || float.IsInfinity(value))
                    throw new System.ArgumentOutOfRangeException(nameof(value), value, "Must be a non-negative number");

                weightDecay = value;
            }
        }

        /// <summary>
        /// What every value is multiplied by before a step: 1 - learning rate × weight decay
        /// </summary>
        protected Quad DecayFactor => 1 - ((float)LearningRate * weightDecay);

        /// <summary>
        /// The value shrunk by the weight decay, before the update of the optimizer is applied to it
        /// </summary>
        protected Quad Decay(Quad value) => weightDecay == 0 ? value : value * DecayFactor;
    }
}
