using System;
using ANN.Net.Optimizers;
using ANN.Net.Utils;

namespace ANN.Net.Convolutional
{
    /// <summary>
    /// Inverted dropout of every value while the network trains; the values pass unchanged otherwise
    /// </summary>
    [Serializable]
    internal sealed class DropoutLayer : IConvolutionalLayer
    {
        private readonly NetworkMode mode;

        public DropoutLayer(Shape shape, float rate, NetworkMode mode)
            : this(shape, rate == 0 ? new Dropout(0, 0) : Dropout.Create(rate), mode)
        {
        }

        public DropoutLayer(Shape shape, Dropout dropout, NetworkMode mode)
        {
            InputShape = shape;
            OutputShape = shape;
            Dropout = dropout ?? throw new ArgumentNullException(nameof(dropout));
            this.mode = mode ?? throw new ArgumentNullException(nameof(mode));
        }

        public IConvolutionalLayer Replicate(ReplicaContext context) => new DropoutLayer(InputShape, Dropout.Replicate(context), mode);

        public Shape InputShape { get; }

        public Shape OutputShape { get; }

        public Dropout Dropout { get; private set; }

        /// <summary>
        /// The masks of a saved network
        /// </summary>
        public void RestoreSeed(ulong seed) => Dropout = new Dropout(Rate, seed);

        public float Rate => Dropout.Rate;

        public Quad[] Propagate(Quad[] input) => Dropout.Apply(input, mode.Training);

        public Quad[] Backpropagate(Quad[] outputGradient) => Dropout.Backpropagate(outputGradient);
    }
}
