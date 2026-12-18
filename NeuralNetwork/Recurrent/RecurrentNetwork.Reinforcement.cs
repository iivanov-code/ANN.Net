using System.Collections.Generic;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Optimizers;
using ANN.Net.Reinforcement;

namespace ANN.Net.Recurrent
{
    /// <summary>
    /// One step on a loss of the outputs of several sequences together, for the policy updates of reinforcement learning
    /// </summary>
    internal sealed partial class RecurrentNetwork : ISequenceGradientTrainer
    {
        Quad ISequenceGradientTrainer.TrainOutputs(IReadOnlyList<Quad[][]> sequences, SequenceBatchLoss loss, BatchOptions options)
        {
            trainer ??= new BatchTrainer<RecurrentNetwork>(context => new RecurrentNetwork(this, context));
            int dimension = settings.OutputDimension;
            return trainer.TrainOutputs(sequences.Count, options, (replica, i) => SequenceVectors.Flatten(replica.Propagate(sequences[i])),
                                        SequenceVectors.Flat(loss, dimension),
                                        (replica, _, gradients) =>
                                        {
                                            // Backpropagate passes (output - target) back as the gradient of the logits
                                            Quad[][] split = SequenceVectors.Split(gradients, dimension);
                                            var targets = new Quad[split.Length][];
                                            for (int t = 0; t < split.Length; t++)
                                            {
                                                Quad[] values = replica.Values[t];
                                                Quad[] logits = settings.OutputApplySoftMax ? Utils.GradientUtils.ThroughSoftMax(split[t], values) : split[t];
                                                targets[t] = new Quad[dimension];
                                                for (int k = 0; k < dimension; k++) targets[t][k] = values[k] - logits[k];
                                            }

                                            replica.Backpropagate(targets);
                                        });
        }
    }
}
