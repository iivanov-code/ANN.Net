using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A restricted Boltzmann machine: visible and hidden units, every visible unit connected to every hidden unit by a
    /// weight that works in both directions, and no connections within a group
    /// </summary>
    public class RestrictedBoltzmannMachineSettings
    {
        public int VisibleCount { get; set; }

        public int HiddenCount { get; set; }

        public VisibleUnitType VisibleType { get; set; } = VisibleUnitType.Binary;

        /// <summary>
        /// Steps k of Gibbs sampling in every training update: CD-k, or how far the persistent chains move
        /// </summary>
        public int GibbsSteps { get; set; } = 1;

        /// <summary>
        /// 0 trains with contrastive divergence, which starts the negative phase at every training sample. More trains
        /// with persistent contrastive divergence: that many fantasy chains keep running from one update to the next and
        /// give the negative phase, which approaches the true gradient more closely
        /// </summary>
        public int PersistentChains { get; set; }

        /// <summary>
        /// Standard deviation of the random starting weights; the biases start at 0
        /// </summary>
        public float InitialWeightScale { get; set; } = 0.01f;

        public OptimizerTypes OptimizerType { get; set; } = OptimizerTypes.Normal;

        /// <summary>
        /// Loss of <see cref="Interfaces.INetwork.Backpropagate"/>, which fine-tunes the hidden probabilities towards
        /// targets; contrastive divergence training does not use it
        /// </summary>
        public LossFunctionTypes LossType { get; set; } = LossFunctionTypes.Squared;

        public LossOptions LossOptions { get; set; }

        /// <summary>
        /// Seed of the starting weights and of the sampling; random when null
        /// </summary>
        public int? Seed { get; set; }
    }
}
