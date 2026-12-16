using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Every way to split a text into pieces of a unigram model: the pieces are the nodes, a segmentation is a path from
    /// the start to the end. Gives the best paths, the expected piece counts (forward-backward) and random paths
    /// </summary>
    internal sealed class UnigramLattice
    {
        private readonly List<Node>[] beginNodes;
        private readonly List<Node>[] endNodes;
        private readonly List<Node> nodes = new List<Node>();

        public UnigramLattice(string text)
        {
            Text = text;
            beginNodes = new List<Node>[text.Length + 1];
            endNodes = new List<Node>[text.Length + 1];
            for (int i = 0; i <= text.Length; i++)
            {
                beginNodes[i] = new List<Node>();
                endNodes[i] = new List<Node>();
            }

            Bos = Add(0, 0, -1, 0);
            endNodes[0].Add(Bos);
            Eos = Add(text.Length, 0, -1, 0);
            beginNodes[text.Length].Add(Eos);
        }

        public string Text { get; }

        public Node Bos { get; }

        public Node Eos { get; }

        public int NodeCount => nodes.Count;

        public sealed class Node
        {
            public int Index { get; init; }

            public int Position { get; init; }

            public int Length { get; init; }

            public int Id { get; init; }

            public double Score { get; init; }
        }

        public void Insert(int position, int length, int id, double score)
        {
            Node node = Add(position, length, id, score);
            beginNodes[position].Add(node);
            endNodes[position + length].Add(node);
        }

        private Node Add(int position, int length, int id, double score)
        {
            var node = new Node { Index = nodes.Count, Position = position, Length = length, Id = id, Score = score };
            nodes.Add(node);
            return node;
        }

        /// <summary>
        /// Adds the pieces of <paramref name="model"/> that occur in the text, and an unknown node at every character no
        /// single-character piece covers
        /// </summary>
        public void Populate(UnigramModel model)
        {
            var candidates = new List<(int Length, int Value)>();
            for (int position = 0; position < Text.Length;)
            {
                int characterLength = TextRules.CodePointLength(Text, position);
                bool single = false;
                model.Candidates(Text, position, candidates);
                foreach (var (length, id) in candidates)
                {
                    Insert(position, length, id, model.NodeScore(id, length));
                    single |= length == characterLength;
                }

                if (!single && model.UnknownId >= 0) Insert(position, characterLength, model.UnknownId, model.UnknownScore);
                position += characterLength;
            }
        }

        /// <summary>
        /// The best path; empty when the end cannot be reached
        /// </summary>
        public List<Node> Viterbi()
        {
            var score = new double[nodes.Count];
            var previous = new Node[nodes.Count];
            for (int position = 0; position <= Text.Length; position++)
            {
                foreach (Node right in beginNodes[position])
                {
                    Node best = null;
                    double bestScore = 0;
                    foreach (Node left in endNodes[position])
                    {
                        if (left != Bos && previous[left.Index] == null) continue;

                        double candidate = score[left.Index] + right.Score;
                        if (best == null || candidate > bestScore)
                        {
                            best = left;
                            bestScore = candidate;
                        }
                    }

                    previous[right.Index] = best;
                    score[right.Index] = bestScore;
                }
            }

            var path = new List<Node>();
            if (previous[Eos.Index] == null) return path;

            for (Node node = previous[Eos.Index]; node != Bos; node = previous[node.Index]) path.Add(node);
            path.Reverse();
            return path;
        }

        /// <summary>
        /// Adds <paramref name="frequency"/> times the expected count of every piece over all paths to
        /// <paramref name="expected"/>; returns <paramref name="frequency"/> times the log of the total probability
        /// </summary>
        public double PopulateMarginal(double frequency, double[] expected)
        {
            double[] alpha = Forward(1.0);
            var beta = new double[nodes.Count];
            for (int position = Text.Length; position >= 0; position--)
            {
                foreach (Node left in endNodes[position])
                {
                    bool first = true;
                    foreach (Node right in beginNodes[position])
                    {
                        beta[left.Index] = LogSumExp(beta[left.Index], right.Score + beta[right.Index], first);
                        first = false;
                    }
                }
            }

            double z = alpha[Eos.Index];
            foreach (Node node in nodes)
            {
                if (node.Id < 0) continue;
                expected[node.Id] += frequency * Math.Exp(alpha[node.Index] + node.Score + beta[node.Index] - z);
            }

            return frequency * z;
        }

        /// <summary>
        /// Log of the summed (scaled) probabilities of the paths that reach every node, its own score left out
        /// </summary>
        private double[] Forward(double theta)
        {
            var alpha = new double[nodes.Count];
            for (int position = 0; position <= Text.Length; position++)
            {
                foreach (Node right in beginNodes[position])
                {
                    bool first = true;
                    foreach (Node left in endNodes[position])
                    {
                        alpha[right.Index] = LogSumExp(alpha[right.Index], theta * left.Score + alpha[left.Index], first);
                        first = false;
                    }
                }
            }

            return alpha;
        }

        /// <summary>
        /// A path drawn with probability proportional to its likelihood raised to <paramref name="theta"/> (forward
        /// filtering, backward sampling)
        /// </summary>
        public List<Node> Sample(double theta, Random random)
        {
            double[] alpha = Forward(theta);
            var path = new List<Node>();
            Node node = Eos;
            double z = alpha[node.Index];
            var probabilities = new List<double>();
            while (true)
            {
                List<Node> lefts = endNodes[node.Position];
                probabilities.Clear();
                foreach (Node left in lefts) probabilities.Add(Math.Exp(alpha[left.Index] + theta * left.Score - z));

                double draw = random.NextDouble() * probabilities.Sum();
                int chosen = lefts.Count - 1;
                for (int i = 0; i < lefts.Count; i++)
                {
                    draw -= probabilities[i];
                    if (draw < 0)
                    {
                        chosen = i;
                        break;
                    }
                }

                node = lefts[chosen];
                if (node == Bos) break;

                z = alpha[node.Index];
                path.Add(node);
            }

            path.Reverse();
            return path;
        }

        /// <summary>
        /// The <paramref name="count"/> best distinct paths with their scores, best first
        /// </summary>
        public List<(List<Node> Path, double Score)> NBest(int count)
        {
            // for every node its best partial paths: (score, previous node, rank of the partial path of the previous node)
            var best = new List<(double Score, Node Previous, int Rank)>[nodes.Count];
            best[Bos.Index] = new List<(double Score, Node Previous, int Rank)> { (0, null, 0) };
            var candidates = new List<(double Score, Node Previous, int Rank)>();
            for (int position = 0; position <= Text.Length; position++)
            {
                foreach (Node right in beginNodes[position])
                {
                    candidates.Clear();
                    foreach (Node left in endNodes[position])
                    {
                        List<(double Score, Node Previous, int Rank)> paths = best[left.Index];
                        if (paths == null) continue;
                        for (int rank = 0; rank < paths.Count; rank++) candidates.Add((paths[rank].Score + right.Score, left, rank));
                    }

                    // stable: of equal scores the earlier candidate first
                    best[right.Index] = candidates.Select((x, i) => (x, i)).OrderByDescending(x => x.x.Score).ThenBy(x => x.i)
                                                  .Take(count).Select(x => x.x).ToList();
                }
            }

            var result = new List<(List<Node> Path, double Score)>();
            List<(double Score, Node Previous, int Rank)> ends = best[Eos.Index] ?? new List<(double Score, Node Previous, int Rank)>();
            foreach (var end in ends)
            {
                var path = new List<Node>();
                Node node = end.Previous;
                int rank = end.Rank;
                while (node != Bos)
                {
                    path.Add(node);
                    var step = best[node.Index][rank];
                    node = step.Previous;
                    rank = step.Rank;
                }

                path.Reverse();
                result.Add((path, end.Score));
            }

            return result;
        }

        private static double LogSumExp(double x, double y, bool first)
        {
            if (first) return y;

            double maximum = Math.Max(x, y);
            double minimum = Math.Min(x, y);
            return maximum > minimum + 50 ? maximum : maximum + Math.Log(Math.Exp(minimum - maximum) + 1.0);
        }
    }
}
