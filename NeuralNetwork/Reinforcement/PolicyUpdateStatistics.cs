namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// What an actor-critic or PPO update did, averaged over the samples it trained on
    /// </summary>
    public sealed class PolicyUpdateStatistics
    {
        /// <summary>
        /// Policy loss before every step, without the entropy bonus
        /// </summary>
        public Quad PolicyLoss { get; set; }

        /// <summary>
        /// Loss of the critic before every step, without the value coefficient
        /// </summary>
        public Quad ValueLoss { get; set; }

        /// <summary>
        /// Mean entropy of the policy in the states of the rollout
        /// </summary>
        public Quad Entropy { get; set; }

        /// <summary>
        /// Approximate KL(π_old ‖ π_θ) of the samples (the k3 estimator), 0 for actor-critic
        /// </summary>
        public Quad ApproximateKullbackLeibler { get; set; }

        /// <summary>
        /// Share of the samples whose ratio was clipped, 0 for actor-critic
        /// </summary>
        public Quad ClipFraction { get; set; }

        /// <summary>
        /// Epochs over the rollout that were started
        /// </summary>
        public int Epochs { get; set; }

        /// <summary>
        /// Minibatches that took a step
        /// </summary>
        public int Minibatches { get; set; }

        /// <summary>
        /// The approximate KL went over the target and the update stopped early
        /// </summary>
        public bool StoppedEarly { get; set; }
    }
}
