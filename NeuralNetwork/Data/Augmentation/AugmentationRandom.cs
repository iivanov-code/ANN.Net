using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// The random numbers of augmentation: xoshiro256** seeded through SplitMix64. Its whole state is four numbers, so a
    /// training run can save it and continue with exactly the numbers it would have drawn next, however many it drew
    /// </summary>
    internal sealed class AugmentationRandom : Random
    {
        private ulong s0, s1, s2, s3;

        public AugmentationRandom(int seed)
        {
            ulong x = unchecked((ulong)(uint)seed);
            s0 = SplitMix(ref x);
            s1 = SplitMix(ref x);
            s2 = SplitMix(ref x);
            s3 = SplitMix(ref x);
        }

        /// <summary>
        /// The seed, or one drawn from the shared random numbers
        /// </summary>
        public static AugmentationRandom Create(int? seed) => new AugmentationRandom(seed ?? Utils.NetworkUtils.Rand.Next());

        /// <summary>
        /// The four numbers of the state; setting them continues from a saved state
        /// </summary>
        public ulong[] State
        {
            get => new[] { s0, s1, s2, s3 };
            set
            {
                ArgumentNullException.ThrowIfNull(value);
                if (value.Length != 4) throw new ArgumentException("The state holds four numbers", nameof(value));
                if ((value[0] | value[1] | value[2] | value[3]) == 0) throw new ArgumentException("The state cannot be all zeros", nameof(value));
                (s0, s1, s2, s3) = (value[0], value[1], value[2], value[3]);
            }
        }

        private static ulong SplitMix(ref ulong x)
        {
            unchecked
            {
                ulong z = x += 0x9E3779B97F4A7C15UL;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                return z ^ (z >> 31);
            }
        }

        private ulong NextBits()
        {
            unchecked
            {
                ulong result = RotateLeft(s1 * 5, 7) * 9;
                ulong t = s1 << 17;
                s2 ^= s0;
                s3 ^= s1;
                s1 ^= s2;
                s0 ^= s3;
                s2 ^= t;
                s3 = RotateLeft(s3, 45);
                return result;
            }
        }

        private static ulong RotateLeft(ulong x, int k) => (x << k) | (x >> (64 - k));

        protected override double Sample() => (NextBits() >> 11) * (1.0 / (1UL << 53));

        public override double NextDouble() => Sample();

        public override float NextSingle() => (NextBits() >> 40) * (1f / (1U << 24));

        public override int Next() => (int)(NextBits() >> 33);

        public override int Next(int maxValue)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(maxValue);
            return (int)(Sample() * maxValue);
        }

        public override int Next(int minValue, int maxValue)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(minValue, maxValue);
            return (int)(minValue + (long)(Sample() * ((long)maxValue - minValue)));
        }

        public override long NextInt64() => (long)(NextBits() >> 1);

        public override long NextInt64(long maxValue) => NextInt64(0, maxValue);

        public override long NextInt64(long minValue, long maxValue)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(minValue, maxValue);
            ulong range = unchecked((ulong)(maxValue - minValue));
            return range == 0 ? minValue : unchecked(minValue + (long)(NextBits() % range));
        }

        public override void NextBytes(byte[] buffer)
        {
            ArgumentNullException.ThrowIfNull(buffer);
            NextBytes(buffer.AsSpan());
        }

        public override void NextBytes(Span<byte> buffer)
        {
            for (int i = 0; i < buffer.Length; i++) buffer[i] = (byte)(NextBits() >> 56);
        }
    }

    /// <summary>
    /// Draws of the distributions augmentation needs, from any random numbers
    /// </summary>
    internal static class Draw
    {
        public static double Uniform(Random random, double low, double high) => low + ((high - low) * random.NextDouble());

        /// <summary>
        /// Whether a step of chance <paramref name="probability"/> applies; no number is drawn for 0 and 1
        /// </summary>
        public static bool Chance(Random random, float probability) => probability >= 1 || (probability > 0 && random.NextDouble() < probability);

        /// <summary>
        /// Standard normal by Box-Muller, two numbers per draw
        /// </summary>
        public static double Gaussian(Random random)
        {
            double u1 = 1 - random.NextDouble(), u2 = random.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
        }

        /// <summary>
        /// Gamma(<paramref name="shape"/>, 1) by Marsaglia and Tsang, boosted for shapes below 1
        /// </summary>
        public static double Gamma(Random random, double shape)
        {
            if (shape < 1)
            {
                double u = 1 - random.NextDouble();
                return Gamma(random, shape + 1) * Math.Pow(u, 1 / shape);
            }

            double d = shape - (1.0 / 3), c = 1 / Math.Sqrt(9 * d);
            while (true)
            {
                double x, v;
                do
                {
                    x = Gaussian(random);
                    v = 1 + (c * x);
                }
                while (v <= 0);

                v = v * v * v;
                double w = 1 - random.NextDouble();
                if (w < 1 - (0.0331 * x * x * x * x) || Math.Log(w) < (0.5 * x * x) + (d * (1 - v + Math.Log(v)))) return d * v;
            }
        }

        /// <summary>
        /// Beta(<paramref name="a"/>, <paramref name="b"/>) as the share of the first of two gamma draws
        /// </summary>
        public static double Beta(Random random, double a, double b)
        {
            double x = Gamma(random, a), y = Gamma(random, b);
            return x + y == 0 ? 0.5 : x / (x + y);
        }

        /// <summary>
        /// A random order of 0 .. <paramref name="count"/> - 1 (Fisher-Yates)
        /// </summary>
        public static int[] Permutation(Random random, int count)
        {
            var order = new int[count];
            for (int i = 0; i < count; i++) order[i] = i;
            for (int i = count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            return order;
        }
    }
}
