using System;

namespace ANN.Net.Utils
{
    /// <summary>
    /// Seeded random numbers that count how many they gave, so a saved network continues with the numbers it would have
    /// drawn next: it is rebuilt from the seed and skips that many. The numbers are those of <see cref="Random(int)"/>
    /// with the same seed
    /// </summary>
    internal sealed class ReplayableRandom : Random
    {
        public ReplayableRandom(int seed)
            : base(seed)
        {
            Seed = seed;
        }

        /// <summary>
        /// The seed, or one drawn from the shared random numbers
        /// </summary>
        public static ReplayableRandom Create(int? seed) => new ReplayableRandom(seed ?? NetworkUtils.Rand.Next());

        /// <summary>
        /// Continues after <paramref name="draws"/> numbers of seed <paramref name="seed"/>
        /// </summary>
        public static ReplayableRandom Resume(int seed, long draws)
        {
            if (draws < 0) throw new System.IO.InvalidDataException("The count of random numbers cannot be negative");

            var random = new ReplayableRandom(seed);
            for (long i = 0; i < draws; i++) random.Sample();
            return random;
        }

        public int Seed { get; }

        public long Draws { get; private set; }

        // NextDouble, Next(max) and Next(min, max) with ranges below 2^31 take one sample each; Next() would read the
        // generator directly, so it goes through Sample as well
        protected override double Sample()
        {
            Draws++;
            return base.Sample();
        }

        public override int Next() => (int)(Sample() * int.MaxValue);

        public override long NextInt64() => throw new NotSupportedException();

        public override long NextInt64(long maxValue) => throw new NotSupportedException();

        public override long NextInt64(long minValue, long maxValue) => throw new NotSupportedException();

        public override float NextSingle() => (float)Sample();

        public override void NextBytes(byte[] buffer) => throw new NotSupportedException();

        public override void NextBytes(Span<byte> buffer) => throw new NotSupportedException();
    }
}
