using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Reinforcement;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// One step on a loss of the outputs of several sequences together, for the policy updates of reinforcement learning
    /// </summary>
    internal sealed partial class TransformerNetwork : ISequenceGradientTrainer
    {
        Quad ISequenceGradientTrainer.TrainOutputs(IReadOnlyList<Quad[][]> sequences, SequenceBatchLoss loss, BatchOptions options)
        {
            this.trainer ??= new BatchTrainer<TransformerNetwork>(context => new TransformerNetwork(this, context));
            int dimension = this.settings.OutputDimension;
            return this.trainer.TrainOutputs(sequences.Count, options, (replica, i) => SequenceVectors.Flatten(replica.Propagate(sequences[i])),
                                             SequenceVectors.Flat(loss, dimension),
                                             (replica, _, gradients) => replica.BackpropagateGradient(SequenceVectors.Split(gradients, dimension)));
        }
    }
}
