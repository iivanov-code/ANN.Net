using System;
using System.Collections.Concurrent;
using System.Threading;

namespace ANN.Net.Optimizers
{
    /// <summary>
    /// 1 - β^t of step t, computed once for all optimizers with the same β instead of with Math.Pow at every update of
    /// every weight. Every value is computed with the same expression the optimizers used, so it is bit-identical. In
    /// single precision β^t soon vanishes against 1 (after about 16,600 steps for β = 0.999), and from then on the
    /// correction is exactly 1, so the table stops growing there
    /// </summary>
    internal sealed class BiasCorrection
    {
        private static readonly ConcurrentDictionary<float, BiasCorrection> Tables = new ConcurrentDictionary<float, BiasCorrection>();

        private readonly float beta;
        private readonly object growing = new object();
        private Quad[] values = { 0 };
        private uint saturated = uint.MaxValue;

        private BiasCorrection(float beta)
        {
            this.beta = beta;
        }

        public static BiasCorrection For(Quad beta) => Tables.GetOrAdd(beta, b => new BiasCorrection(b));

        /// <summary>
        /// 1 - β^t
        /// </summary>
        public Quad Of(uint t)
        {
            Quad[] known = Volatile.Read(ref values);
            if (t < known.Length) return known[t];
            if (t >= Volatile.Read(ref saturated)) return 1;
            return Grow(t);
        }

        private Quad Grow(uint t)
        {
            lock (growing)
            {
                Quad[] known = values;
                if (t < known.Length) return known[t];
                if (t >= saturated) return 1;

                int length = (int)Math.Min(Math.Max((long)known.Length * 2, (long)t + 1), 1 << 24);
                var grown = new Quad[length];
                known.CopyTo(grown, 0);
                for (int i = known.Length; i < length; i++)
                {
                    grown[i] = 1 - (Quad)Math.Pow(beta, i);
                    if (grown[i] == 1)
                    {
                        // every later step gives 1 too
                        Array.Resize(ref grown, i + 1);
                        Volatile.Write(ref saturated, (uint)i);
                        break;
                    }
                }

                Volatile.Write(ref values, grown);
                return t < grown.Length ? grown[t] : t >= saturated ? 1 : 1 - (Quad)Math.Pow(beta, t);
            }
        }
    }
}
