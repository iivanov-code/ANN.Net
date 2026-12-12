using System;
using System.Linq;
using Microsoft.ML.OnnxRuntime;

namespace ANN.Net.Tests.Networks
{
    /// <summary>
    /// Runs ONNX models in ONNX Runtime on inputs of any rank, for the expected values of converted networks
    /// </summary>
    internal static class OnnxRuntimeRunner
    {
        /// <summary>
        /// Runs the model on one tensor and returns its first output with its shape
        /// </summary>
        public static (float[] Values, long[] Shape) Run(byte[] model, float[] data, long[] shape, string inputName = null)
        {
            using var sessionOptions = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL };
            using var session = new InferenceSession(model, sessionOptions);
            using OrtValue input = OrtValue.CreateTensorValueFromMemory(data, shape);
            using var runOptions = new RunOptions();
            using var results = session.Run(runOptions, new[] { inputName ?? session.InputNames[0] }, new[] { input }, session.OutputNames);
            return (results[0].GetTensorDataAsSpan<float>().ToArray(), results[0].GetTensorTypeAndShape().Shape);
        }

        /// <summary>
        /// Runs all samples, each of shape <paramref name="sampleShape"/>, as one batch along the first axis and returns
        /// the output of every sample
        /// </summary>
        public static float[][] RunBatch(byte[] model, float[][] samples, params long[] sampleShape)
        {
            float[] data = samples.SelectMany(x => x).ToArray();
            (float[] output, _) = Run(model, data, new long[] { samples.Length }.Concat(sampleShape).ToArray());
            int width = output.Length / samples.Length;
            return Enumerable.Range(0, samples.Length).Select(i => output.AsSpan(i * width, width).ToArray()).ToArray();
        }

        public static float[] Values(int seed, int count, float scale = 1f, float offset = 0f)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => (float)(((random.NextDouble() * 2) - 1) * scale) + offset).ToArray();
        }

        public static float[][] Samples(int seed, int count, int size) => Enumerable.Range(0, count).Select(i => Values(seed + (31 * i), size)).ToArray();
    }
}
