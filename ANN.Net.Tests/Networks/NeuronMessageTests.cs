using System;
using ANN.Net.Abstractions.Arguments;
using Xunit;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// <see cref="NeuronPropagateEventArgs"/> keeps its value in a field and creates <see cref="PropagateEventArgs.Values"/>
    /// only when it is read; both stay views of the same value
    /// </summary>
    public class NeuronMessageTests
    {
        [Fact]
        public void Value_AndValues_AreTheSameValue()
        {
            var message = new NeuronPropagateEventArgs(2.5f);
            Assert.Equal(2.5f, (float)message.Value);
            Assert.True(message.ShouldActivate);

            Quad[] values = message.Values;
            Assert.Equal(new[] { 2.5f }, Array.ConvertAll(values, x => (float)x));
            Assert.Same(values, message.Values);

            values[0] = 4;
            Assert.Equal(4f, (float)message.Value);

            message.Value = 6;
            Assert.Equal(6f, (float)message.Values[0]);
            Assert.Equal(12f, (float)message.ApplyWeight(2).Value);
            Assert.Equal(13f, (float)message.SumValue(1).Values[0]);

            message.Values = new Quad[] { 7 };
            Assert.Equal(7f, (float)message.Value);
            Assert.Throws<ArgumentException>(() => message.Values = new Quad[2]);
        }
    }
}
