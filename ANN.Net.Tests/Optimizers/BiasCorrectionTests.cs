using System;
using System.Linq;
using System.Threading.Tasks;
using ANN.Net.Optimizers;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// The shared table of 1 - β^t that Adam, AMSGrad, Nadam and AdaMax read instead of calling Math.Pow per update
    /// </summary>
    public class BiasCorrectionTests
    {
        private static float Formula(float beta, uint t) => 1 - (Quad)Math.Pow(beta, t);

        [Theory]
        [InlineData(0.9f)]
        [InlineData(0.999f)]
        [InlineData(0.5f)]
        public void Table_IsBitIdenticalToTheFormula_BeforeAndAfterItSaturates(float beta)
        {
            BiasCorrection table = BiasCorrection.For(beta);
            for (uint t = 0; t < 40_000; t++)
            {
                Assert.Equal(Formula(beta, t), (float)table.Of(t));
            }

            foreach (uint t in new uint[] { 100_000, 5_000_000, uint.MaxValue - 1 })
            {
                Assert.Equal(Formula(beta, t), (float)table.Of(t));
            }
        }

        [Fact]
        public void Table_GrowsSafelyFromSeveralThreads()
        {
            // a β no other test uses, so the table starts empty
            const float beta = 0.9993f;
            BiasCorrection table = BiasCorrection.For(beta);
            float[][] seen = new float[8][];
            Parallel.For(0, seen.Length, k => seen[k] = Enumerable.Range(1, 20_000).Select(t => (float)table.Of((uint)(((t * (k + 3)) % 20_000) + 1))).ToArray());

            for (int k = 0; k < seen.Length; k++)
            {
                for (int t = 1; t <= 20_000; t++)
                {
                    uint step = (uint)(((t * (k + 3)) % 20_000) + 1);
                    Assert.Equal(Formula(beta, step), seen[k][t - 1]);
                }
            }
        }
    }
}
