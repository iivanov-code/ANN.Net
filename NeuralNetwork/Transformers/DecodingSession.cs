using System;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Transformers
{
    /// <summary>
    /// <see cref="IDecodingSession"/> over a function that computes the output of the input at a position from what the
    /// earlier positions left in its caches
    /// </summary>
    internal sealed class DecodingSession : IDecodingSession
    {
        private readonly int inputDimension;
        private readonly Func<Quad[], int, Quad[]> step;

        /// <param name="start">Positions already in the caches, such as a prompt propagated at once</param>
        public DecodingSession(int maxLength, int inputDimension, Func<Quad[], int, Quad[]> step, int start = 0)
        {
            this.MaxLength = maxLength;
            this.Length = start;
            this.inputDimension = inputDimension;
            this.step = step;
        }

        public int Length { get; private set; }

        public int MaxLength { get; }

        public Quad[] Next(Quad[] input)
        {
            ArgumentNullException.ThrowIfNull(input);
            if (input.Length != this.inputDimension)
                throw new ArgumentException($"Expected vectors of size {this.inputDimension} but found {input.Length}", nameof(input));
            if (this.Length >= this.MaxLength)
                throw new InvalidOperationException($"The session has decoded the maximum of {this.MaxLength} positions");

            Quad[] output = this.step(input, this.Length);
            this.Length++;
            return output;
        }
    }
}
