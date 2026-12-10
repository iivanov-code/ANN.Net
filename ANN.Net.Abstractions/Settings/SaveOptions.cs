namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// What a saved network holds besides its structure and weights
    /// </summary>
    public sealed class SaveOptions
    {
        /// <summary>
        /// Also saves what the optimizers remember between steps (the moving averages of Adam and the like, and the
        /// step counts), so training continues after loading exactly as if it had not stopped: a checkpoint. Without it
        /// the optimizers of a loaded network start afresh. Plain gradient descent keeps nothing; Adam doubles the size
        /// of the file
        /// </summary>
        public bool OptimizerState { get; set; }
    }
}
