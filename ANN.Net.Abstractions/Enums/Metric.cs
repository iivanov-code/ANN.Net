namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// A measure of predictions against targets, computed by <c>ClassificationReport</c> or <c>RegressionReport</c> and
    /// by <c>NetworkTrainer.Fit</c> on the validation data when <c>TrainingOptions.Metrics</c> names it. The values up to
    /// <see cref="LogLoss"/> are classification metrics, the others regression metrics
    /// </summary>
    public enum Metric
    {
        /// <summary>
        /// Fraction of samples whose predicted class is the target class. Higher is better
        /// </summary>
        Accuracy = 0,

        /// <summary>
        /// Fraction of samples whose target class is among the k highest scores (<c>TrainingOptions.TopK</c>). Higher is better
        /// </summary>
        TopKAccuracy = 1,

        /// <summary>
        /// Unweighted mean of the precision of the classes that occur in the targets or predictions. Higher is better
        /// </summary>
        MacroPrecision = 2,

        /// <summary>
        /// Unweighted mean of the recall of the classes that occur in the targets or predictions. Higher is better
        /// </summary>
        MacroRecall = 3,

        /// <summary>
        /// Unweighted mean of the F1 score of the classes that occur in the targets or predictions. Higher is better
        /// </summary>
        MacroF1 = 4,

        /// <summary>
        /// Precision of all true and false positives pooled; equal to the accuracy, as every sample has one class. Higher is better
        /// </summary>
        MicroPrecision = 5,

        /// <summary>
        /// Recall of all true positives and false negatives pooled; equal to the accuracy. Higher is better
        /// </summary>
        MicroRecall = 6,

        /// <summary>
        /// F1 score of all counts pooled; equal to the accuracy. Higher is better
        /// </summary>
        MicroF1 = 7,

        /// <summary>
        /// Mean of the precision of the classes weighted by how many targets they have. Higher is better
        /// </summary>
        WeightedPrecision = 8,

        /// <summary>
        /// Mean of the recall of the classes weighted by how many targets they have. Higher is better
        /// </summary>
        WeightedRecall = 9,

        /// <summary>
        /// Mean of the F1 score of the classes weighted by how many targets they have. Higher is better
        /// </summary>
        WeightedF1 = 10,

        /// <summary>
        /// Precision of class 1, the positive class of a binary problem. Higher is better
        /// </summary>
        BinaryPrecision = 11,

        /// <summary>
        /// Recall of class 1, the positive class of a binary problem. Higher is better
        /// </summary>
        BinaryRecall = 12,

        /// <summary>
        /// F1 score of class 1, the positive class of a binary problem. Higher is better
        /// </summary>
        BinaryF1 = 13,

        /// <summary>
        /// Area under the ROC curve: of class 1 for two classes, the macro average of one class against the rest for
        /// more. Higher is better
        /// </summary>
        RocAuc = 14,

        /// <summary>
        /// Average precision, the area under the precision-recall curve: of class 1 for two classes, the macro average of
        /// one class against the rest for more. Higher is better
        /// </summary>
        AveragePrecision = 15,

        /// <summary>
        /// Mean negative log-likelihood of the target classes (cross entropy). Lower is better
        /// </summary>
        LogLoss = 16,

        /// <summary>
        /// Mean absolute error, averaged over the outputs. Lower is better
        /// </summary>
        MeanAbsoluteError = 17,

        /// <summary>
        /// Mean squared error, averaged over the outputs. Lower is better
        /// </summary>
        MeanSquaredError = 18,

        /// <summary>
        /// Square root of the mean squared error of every output, averaged over the outputs. Lower is better
        /// </summary>
        RootMeanSquaredError = 19,

        /// <summary>
        /// Coefficient of determination, averaged over the outputs. Higher is better
        /// </summary>
        R2 = 20,

        /// <summary>
        /// Mean absolute percentage error as a fraction (0.1 is 10%), skipping zero targets, averaged over the outputs.
        /// Lower is better
        /// </summary>
        MeanAbsolutePercentageError = 21,
    }
}
