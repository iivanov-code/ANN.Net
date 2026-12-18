using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// A completion drawn by an <see cref="ISequencePolicy"/>, with the log-probability of every token under the
    /// policy that drew it
    /// </summary>
    public sealed class SequenceSample
    {
        public SequenceSample(int[] tokens, Quad[] logProbabilities)
        {
            Tokens = tokens ?? throw new ArgumentNullException(nameof(tokens));
            LogProbabilities = logProbabilities ?? throw new ArgumentNullException(nameof(logProbabilities));
            if (tokens.Length != logProbabilities.Length) throw new ArgumentException("Every token needs a log-probability", nameof(logProbabilities));
        }

        /// <summary>
        /// The completion, ending with the stop token when one was drawn
        /// </summary>
        public int[] Tokens { get; }

        public Quad[] LogProbabilities { get; }
    }

    /// <summary>
    /// Policy over token sequences for <see cref="GroupRelativePolicyOptimization"/> and
    /// <see cref="GroupSequencePolicyOptimization"/>: it continues a prompt token by token, gives the log-probabilities
    /// ln π(y_t | x, y_&lt;t) of a completion and trains on a loss of them. <see cref="LanguageModelPolicy"/> adapts a
    /// language model and <see cref="VectorSequencePolicy"/> a vector network
    /// </summary>
    public interface ISequencePolicy
    {
        /// <summary>
        /// Draws a completion of at most <paramref name="maxTokens"/> tokens from the policy (temperature 1, no top-k
        /// or top-p, so the recorded log-probabilities are those of the policy). It ends early after the stop token
        /// </summary>
        SequenceSample Sample(int[] prompt, int maxTokens, Random random);

        /// <summary>
        /// ln π(y_t | x, y_&lt;t) of every token of the completion, without training
        /// </summary>
        Quad[] LogProbabilities(int[] prompt, int[] completion);

        /// <summary>
        /// One training step on several completions together: the log-probabilities of their tokens under the current
        /// weights go to <paramref name="gradient"/>, which returns the gradient of the loss with respect to each, and
        /// the weights move against the sum of the gradients. Returns the log-probabilities
        /// </summary>
        Quad[][] Train(IReadOnlyList<int[]> prompts, IReadOnlyList<int[]> completions, Func<IReadOnlyList<Quad[]>, Quad[][]> gradient);
    }

    /// <summary>
    /// A token policy made of a <see cref="CategoricalPolicy"/> over the vocabulary and an encoder that turns the
    /// prompt and the completion so far into the state vector of the network, for policies that are not language
    /// models (or language models written as vector networks). A training step trains on all tokens of the completion
    /// together with <see cref="IVectorNetwork.TrainOutputs"/>
    /// </summary>
    public sealed class VectorSequencePolicy : ISequencePolicy
    {
        private readonly Func<int[], IReadOnlyList<int>, Quad[]> encode;

        /// <param name="encode">State vector from the prompt and the completion so far</param>
        /// <param name="stopToken">Token that ends a completion; null for none</param>
        public VectorSequencePolicy(CategoricalPolicy policy, Func<int[], IReadOnlyList<int>, Quad[]> encode, int? stopToken = null)
        {
            Policy = policy ?? throw new ArgumentNullException(nameof(policy));
            this.encode = encode ?? throw new ArgumentNullException(nameof(encode));
            StopToken = stopToken;
        }

        public CategoricalPolicy Policy { get; }

        public int? StopToken { get; }

        public SequenceSample Sample(int[] prompt, int maxTokens, Random random)
        {
            ArgumentNullException.ThrowIfNull(prompt);
            ArgumentNullException.ThrowIfNull(random);
            if (maxTokens < 0) throw new ArgumentOutOfRangeException(nameof(maxTokens), maxTokens, "Must not be negative");

            var tokens = new List<int>();
            var logProbabilities = new List<Quad>();
            while (tokens.Count < maxTokens)
            {
                Quad[] outputs = Policy.Network.Propagate(encode(prompt, tokens));
                int token = Policy.Sample(outputs, random);
                tokens.Add(token);
                logProbabilities.Add((Quad)Policy.LogProbability(outputs, token));
                if (token == StopToken) break;
            }

            return new SequenceSample(tokens.ToArray(), logProbabilities.ToArray());
        }

        public Quad[] LogProbabilities(int[] prompt, int[] completion)
        {
            ArgumentNullException.ThrowIfNull(prompt);
            ArgumentNullException.ThrowIfNull(completion);
            var logProbabilities = new Quad[completion.Length];
            for (int t = 0; t < completion.Length; t++)
                logProbabilities[t] = (Quad)Policy.LogProbability(Policy.Network.Propagate(encode(prompt, new ArraySegment<int>(completion, 0, t))), completion[t]);
            return logProbabilities;
        }

        public Quad[][] Train(IReadOnlyList<int[]> prompts, IReadOnlyList<int[]> completions, Func<IReadOnlyList<Quad[]>, Quad[][]> gradient)
        {
            SequenceBatch.Check(prompts, completions, gradient);

            // every token of every completion is one sample of the vector network
            var states = new List<Quad[]>();
            var owners = new List<(int Sequence, int Token)>();
            for (int i = 0; i < completions.Count; i++)
            {
                for (int t = 0; t < completions[i].Length; t++)
                {
                    states.Add(encode(prompts[i], new ArraySegment<int>(completions[i], 0, t)));
                    owners.Add((i, t));
                }
            }

            Quad[][] logProbabilities = completions.Select(x => new Quad[x.Length]).ToArray();
            if (states.Count == 0)
            {
                SequenceBatch.Gradients(gradient, logProbabilities, completions);
                return logProbabilities;
            }

            Policy.Network.TrainOutputs(states, (outputs, gradients) =>
            {
                for (int k = 0; k < outputs.Count; k++)
                {
                    (int i, int t) = owners[k];
                    logProbabilities[i][t] = (Quad)Policy.LogProbability(outputs[k], completions[i][t]);
                }

                Quad[][] tokenGradients = SequenceBatch.Gradients(gradient, logProbabilities, completions);
                double loss = 0;
                for (int k = 0; k < outputs.Count; k++)
                {
                    (int i, int t) = owners[k];
                    gradients[k] = new Quad[outputs[k].Length];
                    Policy.AddGradient(outputs[k], completions[i][t], tokenGradients[i][t], 0, gradients[k], null);
                    loss += tokenGradients[i][t] * (double)logProbabilities[i][t];
                }

                return (Quad)loss;
            }, BatchOptions);

            return logProbabilities;
        }

        /// <summary>
        /// Threads and gradient clipping of the training steps
        /// </summary>
        public Abstractions.Settings.BatchOptions BatchOptions { get; set; }
    }

    /// <summary>
    /// Checks of the batch training of the sequence policies
    /// </summary>
    internal static class SequenceBatch
    {
        public static void Check(IReadOnlyList<int[]> prompts, IReadOnlyList<int[]> completions, Func<IReadOnlyList<Quad[]>, Quad[][]> gradient)
        {
            ArgumentNullException.ThrowIfNull(prompts);
            ArgumentNullException.ThrowIfNull(completions);
            ArgumentNullException.ThrowIfNull(gradient);
            if (prompts.Count != completions.Count) throw new ArgumentException("Every completion needs its prompt", nameof(completions));
            for (int i = 0; i < prompts.Count; i++)
            {
                if (prompts[i] == null || completions[i] == null) throw new ArgumentException("Every prompt and completion must be given", nameof(completions));
            }
        }

        /// <summary>
        /// The gradients of the loss for the log-probabilities, checked for their shape
        /// </summary>
        public static Quad[][] Gradients(Func<IReadOnlyList<Quad[]>, Quad[][]> gradient, Quad[][] logProbabilities, IReadOnlyList<int[]> completions)
        {
            Quad[][] gradients = gradient(logProbabilities);
            if (gradients == null || gradients.Length != completions.Count) throw new InvalidOperationException("Every completion needs gradients");
            for (int i = 0; i < gradients.Length; i++)
            {
                if (gradients[i] == null || gradients[i].Length != completions[i].Length) throw new InvalidOperationException("Every token needs a gradient");
            }

            return gradients;
        }
    }
}
