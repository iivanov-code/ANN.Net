using System.ComponentModel;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// Subword regularization of unigram tokenizers: every encoding draws one of the segmentations of the text instead
    /// of always returning the most likely one, which makes a network trained on the ids more robust
    /// </summary>
    public class SubwordSamplingSettings
    {
        /// <summary>
        /// Smoothing of the distribution the segmentations are drawn from: a segmentation is drawn with probability
        /// proportional to its likelihood raised to this power. Small values make the draws nearly uniform, large values
        /// approach the most likely segmentation. Must be positive
        /// </summary>
        [DefaultValue(0.1)]
        public double Alpha { get; set; } = 0.1;

        /// <summary>
        /// Draw among the this many most likely segmentations; 0 or a negative value draws among all segmentations
        /// (forward filtering, backward sampling). 1 always gives the most likely segmentation
        /// </summary>
        [DefaultValue(-1)]
        public int NBestSize { get; set; } = -1;

        /// <summary>
        /// Seed of the random draws; null gives different draws on every run
        /// </summary>
        public int? Seed { get; set; }
    }
}
