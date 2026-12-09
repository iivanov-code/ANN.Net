namespace ANN.Net.Abstractions.Interfaces
{
    /// <summary>
    /// A network whose layers behave differently while it trains, such as dropout, which drops values only in training,
    /// and batch normalization, which uses the statistics of the current sample only in training
    /// </summary>
    public interface ITrainingMode
    {
        /// <summary>
        /// Training mode (the default). Set to false for inference and to measure validation loss: dropout then passes
        /// every value unchanged and batch normalization uses its running averages
        /// </summary>
        bool Training { get; set; }
    }
}
