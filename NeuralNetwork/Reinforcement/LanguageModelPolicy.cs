using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.LanguageModels;

namespace ANN.Net.Reinforcement
{
    /// <summary>
    /// A language model as an <see cref="ISequencePolicy"/>: the prompt (after the model's begin token) and the
    /// completion are propagated in one pass, and the gradient of the loss with respect to the log-probability of every
    /// completion token is passed back through the soft-max of the network. Transformers and recurrent networks compute
    /// the gradients of all completions of a training step with the weights before it and update every weight once,
    /// like <c>IVectorNetwork.TrainOutputs</c>; other sequence networks get one step per completion through
    /// <see cref="ISequenceNetwork.Backpropagate"/>, with targets whose cross-entropy gradient is the wanted one. The
    /// whole sequence must fit into the model's context: begin token + prompt + completion - 1 tokens at most
    /// <see cref="ILanguageModel.ContextLength"/>. Like <see cref="ILanguageModel.Train"/>, only the sequence network
    /// learns, not the token embeddings. Sampling and <see cref="LogProbabilities"/> run with dropout off, training with
    /// the network's training mode
    /// </summary>
    public sealed class LanguageModelPolicy : ISequencePolicy
    {
        private const double MinimumProbability = 1e-8;

        /// <summary>
        /// Uses the begin and end tokens of a model built by <c>NetworkFactory.BuildLanguageModel</c>; the end token stops
        /// a completion
        /// </summary>
        public LanguageModelPolicy(ILanguageModel model)
            : this(model, SpecialToken(model, true), SpecialToken(model, false))
        {
        }

        /// <param name="beginToken">Token put in front of the prompt unless it starts with it; null for none</param>
        /// <param name="stopToken">Token that ends a completion; null for none</param>
        public LanguageModelPolicy(ILanguageModel model, int? beginToken, int? stopToken)
        {
            Model = model ?? throw new ArgumentNullException(nameof(model));
            if (!model.Network.OutputApplySoftMax) throw new ArgumentException("The network must apply soft-max to its outputs", nameof(model));
            BeginToken = beginToken;
            StopToken = stopToken;
        }

        public ILanguageModel Model { get; }

        public int? BeginToken { get; }

        public int? StopToken { get; }

        public SequenceSample Sample(int[] prompt, int maxTokens, Random random)
        {
            ArgumentNullException.ThrowIfNull(random);
            if (maxTokens < 0) throw new ArgumentOutOfRangeException(nameof(maxTokens), maxTokens, "Must not be negative");
            List<int> sequence = Start(prompt);
            CheckLength(sequence.Count + maxTokens - 1);

            var tokens = new List<int>();
            var logProbabilities = new List<Quad>();
            using IDisposable inference = Inference();
            while (tokens.Count < maxTokens)
            {
                Quad[][] outputs = Model.Network.Propagate(Encode(sequence));
                Quad[] distribution = outputs[^1];
                int token = Draw(distribution, random);
                tokens.Add(token);
                sequence.Add(token);
                logProbabilities.Add((Quad)Math.Log(Math.Max((double)distribution[token], MinimumProbability)));
                if (token == StopToken) break;
            }

            return new SequenceSample(tokens.ToArray(), logProbabilities.ToArray());
        }

        public Quad[] LogProbabilities(int[] prompt, int[] completion)
        {
            using IDisposable inference = Inference();
            return Propagate(prompt, completion);
        }

        /// <summary>
        /// Threads and gradient clipping of the training steps of transformers and recurrent networks
        /// </summary>
        public BatchOptions BatchOptions { get; set; }

        public Quad[][] Train(IReadOnlyList<int[]> prompts, IReadOnlyList<int[]> completions, Func<IReadOnlyList<Quad[]>, Quad[][]> gradient)
        {
            SequenceBatch.Check(prompts, completions, gradient);

            var sequences = new List<Quad[][]>();
            var members = new List<int>();
            var firsts = new List<int>();
            for (int i = 0; i < completions.Count; i++)
            {
                List<int> tokens = Start(prompts[i]);
                if (completions[i].Length == 0) continue;
                CheckTokens(completions[i], nameof(completions));

                firsts.Add(tokens.Count - 1);
                for (int t = 0; t < completions[i].Length - 1; t++) tokens.Add(completions[i][t]);
                CheckLength(tokens.Count);
                sequences.Add(Encode(tokens));
                members.Add(i);
            }

            Quad[][] logProbabilities = completions.Select(x => new Quad[x.Length]).ToArray();
            if (sequences.Count == 0)
            {
                SequenceBatch.Gradients(gradient, logProbabilities, completions);
                return logProbabilities;
            }

            Quad Loss(IReadOnlyList<Quad[][]> outputs, Quad[][][] gradients)
            {
                for (int k = 0; k < outputs.Count; k++)
                {
                    int[] completion = completions[members[k]];
                    for (int t = 0; t < completion.Length; t++)
                        logProbabilities[members[k]][t] = (Quad)Math.Log(Math.Max((double)outputs[k][firsts[k] + t][completion[t]], MinimumProbability));
                }

                Quad[][] tokenGradients = SequenceBatch.Gradients(gradient, logProbabilities, completions);

                // gradient with respect to the probabilities: g_t / p at the drawn token of every completion position
                double loss = 0;
                for (int k = 0; k < outputs.Count; k++)
                {
                    int i = members[k];
                    gradients[k] = outputs[k].Select(x => new Quad[x.Length]).ToArray();
                    for (int t = 0; t < completions[i].Length; t++)
                    {
                        Quad[] distribution = outputs[k][firsts[k] + t];
                        int token = completions[i][t];
                        gradients[k][firsts[k] + t][token] = (Quad)(tokenGradients[i][t] / Math.Max((double)distribution[token], MinimumProbability));
                        loss += tokenGradients[i][t] * (double)logProbabilities[i][t];
                    }
                }

                return (Quad)loss;
            }

            if (Model.Network is ISequenceGradientTrainer trainer)
            {
                trainer.TrainOutputs(sequences, Loss, BatchOptions);
                return logProbabilities;
            }

            // other soft-max networks: the gradients of all sequences first, then one step per sequence with targets,
            // since Backpropagate passes (p - target) back as the gradient of the logits
            var propagated = sequences.Select(x => Model.Network.Propagate(x).Select(v => (Quad[])v.Clone()).ToArray()).ToList();
            var sequenceGradients = new Quad[propagated.Count][][];
            Loss(propagated, sequenceGradients);
            for (int k = 0; k < sequences.Count; k++)
            {
                Quad[][] values = Model.Network.Propagate(sequences[k]);
                var targets = new Quad[values.Length][];
                for (int p = 0; p < values.Length; p++)
                {
                    Quad[] logits = Utils.GradientUtils.ThroughSoftMax(sequenceGradients[k][p], values[p]);
                    targets[p] = new Quad[values[p].Length];
                    for (int v = 0; v < targets[p].Length; v++) targets[p][v] = values[p][v] - logits[v];
                }

                Model.Network.Backpropagate(targets);
            }

            return logProbabilities;
        }

        private Quad[] Propagate(int[] prompt, int[] completion)
        {
            ArgumentNullException.ThrowIfNull(completion);
            List<int> sequence = Start(prompt);
            int first = sequence.Count - 1;
            if (completion.Length == 0) return Array.Empty<Quad>();

            CheckTokens(completion, nameof(completion));
            for (int t = 0; t < completion.Length - 1; t++) sequence.Add(completion[t]);
            CheckLength(sequence.Count);

            Quad[][] outputs = Model.Network.Propagate(Encode(sequence));
            var logProbabilities = new Quad[completion.Length];
            for (int t = 0; t < completion.Length; t++)
                logProbabilities[t] = (Quad)Math.Log(Math.Max((double)outputs[first + t][completion[t]], MinimumProbability));
            return logProbabilities;
        }

        private List<int> Start(int[] prompt)
        {
            ArgumentNullException.ThrowIfNull(prompt);
            CheckTokens(prompt, nameof(prompt));
            var sequence = new List<int>(prompt.Length + 1);
            if (BeginToken.HasValue && (prompt.Length == 0 || prompt[0] != BeginToken.Value)) sequence.Add(BeginToken.Value);
            sequence.AddRange(prompt);
            if (sequence.Count == 0) throw new ArgumentException("The prompt must not be empty when no begin token is configured", nameof(prompt));
            return sequence;
        }

        private void CheckLength(int length)
        {
            if (length > Model.ContextLength)
                throw new ArgumentException($"The prompt and the completion need {length} positions but the context holds {Model.ContextLength}");
        }

        private void CheckTokens(int[] tokens, string name)
        {
            int size = Model.Tokenizer.VocabularySize;
            foreach (int token in tokens)
            {
                if (token < 0 || token >= size) throw new ArgumentOutOfRangeException(name, token, $"Outside the vocabulary of size {size}");
            }
        }

        private Quad[][] Encode(List<int> tokens)
        {
            if (Model.Embeddings != null) return Model.Embeddings.Embed(tokens.ToArray());

            int size = Model.Tokenizer.VocabularySize;
            var vectors = new Quad[tokens.Count][];
            for (int t = 0; t < vectors.Length; t++)
            {
                vectors[t] = new Quad[size];
                vectors[t][tokens[t]] = 1;
            }

            return vectors;
        }

        private IDisposable Inference()
        {
            if (Model.Network is not ITrainingMode modal || !modal.Training) return Utils.TrainingModeScope.None;
            modal.Training = false;
            return new Utils.TrainingModeScope(modal, true);
        }

        private static int Draw(Quad[] distribution, Random random)
        {
            double total = 0;
            foreach (Quad probability in distribution) total += Math.Max((double)probability, 0);
            double point = random.NextDouble() * total;
            for (int i = 0; i < distribution.Length; i++)
            {
                point -= Math.Max((double)distribution[i], 0);
                if (point < 0) return i;
            }

            return distribution.Length - 1;
        }

        private static int? SpecialToken(ILanguageModel model, bool begin)
        {
            ArgumentNullException.ThrowIfNull(model);
            if (model is not LanguageModel languageModel) return null;
            string name = begin ? languageModel.Settings.BeginToken : languageModel.Settings.EndToken;
            if (string.IsNullOrEmpty(name) || model.Tokenizer.SpecialTokens == null) return null;
            return model.Tokenizer.SpecialTokens.TryGetValue(name, out int token) ? token : null;
        }
    }
}
