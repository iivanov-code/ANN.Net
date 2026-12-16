using System;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// The same values with another shape, for example the output of a dense layer as an image or a volume
    /// </summary>
    [Serializable]
    internal sealed class ReshapeLayer : IConvolutionalLayer
    {
        public ReshapeLayer(Shape inputShape, Shape outputShape)
        {
            if (outputShape.Channels < 1 || outputShape.Depth < 1 || outputShape.Height < 1 || outputShape.Width < 1)
                throw new ArgumentException("The shape needs at least one channel, frame, row and column", nameof(outputShape));
            if (outputShape.Size != inputShape.Size)
                throw new ArgumentException($"The {inputShape.Size} values of the previous layer do not fill {outputShape}", nameof(outputShape));

            InputShape = inputShape;
            OutputShape = outputShape;
        }

        public IConvolutionalLayer Replicate(Optimizers.ReplicaContext context) => this;

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public Quad[] Propagate(Quad[] input) => input;

        public Quad[] Backpropagate(Quad[] outputGradient) => outputGradient;
    }
}
