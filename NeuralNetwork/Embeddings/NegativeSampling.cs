using System;
using System.Collections.Generic;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Embeddings
{
    /// <summary>
    /// Training pieces shared by the embedding networks that learn with negative sampling:
    /// token counts, subsampling of frequent tokens, context windows, noise draws, scores and losses
    /// </summary>
    internal static class NegativeSampling
    {
        private const double LOG_EPSILON = 1e-7;
        private const int NEGATIVE_REDRAW_ATTEMPTS = 10;

        /// <summary>
        /// Number of occurrences of every token id in the sequences; returns the total count
        /// </summary>
        public static long CountTokens(IReadOnlyList<int[]> sequences, long[] counts)
        {
            long totalCount = 0;
            foreach (int[] sequence in sequences)
            {
                foreach (int token in sequence)
                {
                    counts[token]++;
                    totalCount++;
                }
            }

            return totalCount;
        }

        /// <summary>
        /// Drops frequent tokens with the keep probability (sqrt(f / t) + 1) * t / f of the reference implementation
        /// </summary>
        public static int[] Subsample(int[] sequence, long[] counts, long totalCount, double threshold, Random random)
        {
            if (threshold <= 0)
            {
                return sequence;
            }

            List<int> kept = new List<int>(sequence.Length);
            foreach (int token in sequence)
            {
                double frequency = (double)counts[token] / totalCount;
                double keepProbability = (Math.Sqrt(frequency / threshold) + 1) * threshold / frequency;
                if (keepProbability >= 1 || random.NextDouble() < keepProbability)
                {
                    kept.Add(token);
                }
            }

            return kept.Count == sequence.Length ? sequence : kept.ToArray();
        }

        /// <summary>
        /// Slides the context window over the tokens and calls <paramref name="train"/> with the input tokens and the
        /// real output token of every sample: the center token and one context token for skip-gram, the whole context
        /// and the center token for continuous bag of words. Returns the sum of the losses <paramref name="train"/> returns
        /// and adds the number of samples to <paramref name="samplesCount"/>
        /// </summary>
        public static double ForEachSample(int[] tokens,
                                           Word2VecArchitecture architecture,
                                           int windowSize,
                                           bool useDynamicWindow,
                                           Random random,
                                           Func<int[], int, double> train,
                                           ref long samplesCount)
        {
            double totalLoss = 0;
            for (int center = 0; center < tokens.Length; center++)
            {
                int window = useDynamicWindow ? random.Next(1, windowSize + 1) : windowSize;

                int start = Math.Max(0, center - window);
                int end = Math.Min(tokens.Length - 1, center + window);

                if (architecture == Word2VecArchitecture.SkipGram)
                {
                    for (int position = start; position <= end; position++)
                    {
                        if (position == center) continue;

                        totalLoss += train(new[] { tokens[center] }, tokens[position]);
                        samplesCount++;
                    }
                }
                else
                {
                    int contextLength = end - start;
                    if (contextLength == 0) continue;

                    int[] context = new int[contextLength];
                    int index = 0;
                    for (int position = start; position <= end; position++)
                    {
                        if (position == center) continue;
                        context[index++] = tokens[position];
                    }

                    totalLoss += train(context, tokens[center]);
                    samplesCount++;
                }
            }

            return totalLoss;
        }

        /// <summary>
        /// The real output token followed by noise tokens; a noise token equal to the real one is redrawn a few times
        /// </summary>
        public static int[] DrawOutputTokens(int positiveToken, int negativeSamplesCount, NoiseDistribution noise, Random random)
        {
            int[] outputTokens = new int[1 + negativeSamplesCount];
            outputTokens[0] = positiveToken;
            for (int k = 1; k < outputTokens.Length; k++)
            {
                int negative = noise.Sample(random);
                for (int attempt = 1; attempt < NEGATIVE_REDRAW_ATTEMPTS && negative == positiveToken; attempt++)
                {
                    negative = noise.Sample(random);
                }

                outputTokens[k] = negative;
            }

            return outputTokens;
        }

        /// <summary>
        /// Targets of a sample drawn by <see cref="DrawOutputTokens"/>: 1 for the real output token, 0 for the noise
        /// </summary>
        public static Quad[] CreateSampleTargets(int negativeSamplesCount)
        {
            Quad[] targets = new Quad[1 + negativeSamplesCount];
            targets[0] = 1;
            return targets;
        }

        public static Quad Sigmoid(double logit)
        {
            return (Quad)(1.0 / (1.0 + Math.Exp(-logit)));
        }

        /// <summary>
        /// Binary cross entropy with the score clamped away from 0 and 1
        /// </summary>
        public static Quad Loss(Quad target, Quad score)
        {
            double probability = Math.Min(Math.Max((double)(float)score, LOG_EPSILON), 1 - LOG_EPSILON);
            return (Quad)(-(target * Math.Log(probability) + (1 - target) * Math.Log(1 - probability)));
        }

        /// <summary>
        /// Cosine of the angle between the vectors; 0 when either is the zero vector
        /// </summary>
        public static Quad CosineSimilarity(Quad[] first, Quad[] second)
        {
            double dot = 0;
            double firstNorm = 0;
            double secondNorm = 0;
            for (int d = 0; d < first.Length; d++)
            {
                double a = first[d];
                double b = second[d];
                dot += a * b;
                firstNorm += a * a;
                secondNorm += b * b;
            }

            if (firstNorm == 0 || secondNorm == 0)
            {
                return 0;
            }

            return (Quad)(dot / Math.Sqrt(firstNorm * secondNorm));
        }
    }
}
