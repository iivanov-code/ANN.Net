using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using ANN.Net.Abstractions.Settings;
using Xunit;

namespace ANN.Net.Tests.Optimizers
{
    /// <summary>
    /// Adagrad, Adadelta, Lion, LAMB and Lookahead in the model files of <see cref="ModelSerializer"/>: a checkpoint
    /// trains on exactly as the saved network would have
    /// </summary>
    public class ModelCheckpointTests
    {
        private static Quad[][] OneHot(params int[] tokens) => tokens.Select(t => Enumerable.Range(0, 5).Select(i => (Quad)(i == t ? 1 : 0)).ToArray()).ToArray();

        private static readonly int[][] Sequences = { new[] { 0, 1, 2, 3, 4, 0 }, new[] { 4, 3, 2, 1 }, new[] { 1, 1, 2, 2, 3 }, new[] { 2, 4, 1, 3, 0, 2, 4 } };

        private static ISequenceNetwork Transformer(OptimizerTypes optimizer) => NetworkFactory.BuildTransformer(new TransformerSettings
        {
            InputDimension = 5, ModelDimension = 8, HeadsCount = 2, FeedForwardDimension = 12, LayersCount = 2, OutputDimension = 5,
            MaxSequenceLength = 8, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = optimizer, Seed = 3
        });

        private static ISequenceNetwork Recurrent(OptimizerTypes optimizer) => NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
        {
            InputDimension = 5, HiddenDimension = 6, LayersCount = 2, OutputDimension = 5, CellType = NeuronType.LSTM, OutputApplySoftMax = true,
            OptimizerType = optimizer, Seed = 4
        });

        private static void Train(ISequenceNetwork network, int from, int steps, bool batch)
        {
            for (int step = from; step < from + steps; step++)
            {
                if (batch)
                {
                    network.TrainBatch(Sequences.Select(x => OneHot(x)).ToList(), Sequences.Select(x => OneHot(x.Skip(1).Append(x[0]).ToArray())).ToList(),
                                       new BatchOptions { ChunkSize = 1 });
                    continue;
                }

                int[] sequence = Sequences[step % Sequences.Length];
                network.Propagate(OneHot(sequence));
                network.Backpropagate(OneHot(sequence.Skip(1).Append(sequence[0]).ToArray()));
            }
        }

        private static int[] Bits(ISequenceNetwork network) =>
            Sequences.SelectMany(x => network.Propagate(OneHot(x))).SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)).ToArray();

        private static MemoryStream Saved(Action<Stream> save)
        {
            var stream = new MemoryStream();
            save(stream);
            stream.Position = 0;
            return stream;
        }

        private static void AssertResumes(ISequenceNetwork network, bool batch, float rate, int lookahead)
        {
            foreach (LearningRateOptimizer optimizer in network.Optimizers)
            {
                optimizer.LearningRate = rate;
                optimizer.LookaheadSteps = lookahead;
                optimizer.LookaheadAlpha = 0.6f;
            }

            // 7 steps: 3 into the second Lookahead cycle of 4
            Train(network, 0, 7, batch);
            ISequenceNetwork resumed = ModelSerializer.LoadSequence(Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })));
            ISequenceNetwork fresh = ModelSerializer.LoadSequence(Saved(s => ModelSerializer.Save(network, s)));
            Assert.All(resumed.Optimizers, x => Assert.Equal((lookahead, lookahead == 0 ? LearningRateOptimizer.DefaultLookaheadAlpha : 0.6f), (x.LookaheadSteps, x.LookaheadAlpha)));
            Assert.Equal(Bits(network), Bits(resumed));

            Train(network, 7, 6, batch);
            Train(resumed, 7, 6, batch);
            Train(fresh, 7, 6, batch);
            Assert.Equal(Bits(network), Bits(resumed));
            Assert.NotEqual(Bits(network), Bits(fresh));
        }

        private static float Rate(OptimizerTypes type) => type switch
        {
            OptimizerTypes.Adadelta => 1,
            OptimizerTypes.Adagrad => 0.05f,
            _ => 0.01f
        };

        public static TheoryData<OptimizerTypes, int, bool> Cases()
        {
            var data = new TheoryData<OptimizerTypes, int, bool>();
            foreach (OptimizerTypes type in new[] { OptimizerTypes.Adagrad, OptimizerTypes.Adadelta, OptimizerTypes.Lion, OptimizerTypes.Lamb })
            {
                data.Add(type, 0, false);
                data.Add(type, 4, true);
            }

            data.Add(OptimizerTypes.AdamW, 4, false);
            data.Add(OptimizerTypes.Normal, 4, true);
            return data;
        }

        [Theory]
        [MemberData(nameof(Cases))]
        public void Transformer_ResumesExactly(OptimizerTypes optimizer, int lookahead, bool batch) =>
            AssertResumes(Transformer(optimizer), batch, Rate(optimizer), lookahead);

        [Theory]
        [MemberData(nameof(Cases))]
        public void RecurrentNetwork_ResumesExactly(OptimizerTypes optimizer, int lookahead, bool batch) =>
            AssertResumes(Recurrent(optimizer), batch, Rate(optimizer), lookahead);

        [Theory]
        [InlineData(OptimizerTypes.Lamb, 0)]
        [InlineData(OptimizerTypes.Lamb, 3)]
        [InlineData(OptimizerTypes.Lion, 3)]
        public void Word2Vec_ResumesExactly(OptimizerTypes optimizer, int lookahead)
        {
            // word2vec updates the values of its rows one by one, so LAMB applies its trust ratio when the row's step ends
            IEmbeddingNetwork network = NetworkFactory.BuildWord2Vec(new Word2VecSettings
            {
                VocabularySize = 8, EmbeddingDimension = 6, Architecture = Word2VecArchitecture.SkipGram, WindowSize = 3, NegativeSamplesCount = 2,
                OptimizerType = optimizer
            });
            foreach (LearningRateOptimizer x in network.Optimizers)
            {
                x.LearningRate = 0.01f;
                x.LookaheadSteps = lookahead;
            }

            var corpus = new List<int[]> { new[] { 0, 1, 2, 3, 0, 1, 2, 3 }, new[] { 4, 5, 6, 7, 4, 5, 6, 7 }, new[] { 1, 2, 3, 0, 1, 2 } };
            float first = network.Train(corpus);
            Assert.True(float.IsFinite(first));

            IEmbeddingNetwork resumed = ModelSerializer.LoadEmbeddings(Saved(s => ModelSerializer.Save(network, s, new SaveOptions { OptimizerState = true })));
            for (int epoch = 0; epoch < 3; epoch++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(network.Train(corpus)), BitConverter.SingleToInt32Bits(resumed.Train(corpus)));
            }

            Assert.Equal(network.Embeddings.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)),
                         resumed.Embeddings.SelectMany(x => x).Select(x => BitConverter.SingleToInt32Bits(x)));
        }

        [Fact]
        public void ModelWithoutLookahead_IsWrittenInTheEarlierFormat()
        {
            ISequenceNetwork network = Transformer(OptimizerTypes.Adam);
            byte[] plain = Saved(s => ModelSerializer.Save(network, s)).ToArray();
            Assert.Equal(2, BitConverter.ToInt32(plain, 4));

            network.Optimizers.First().LookaheadSteps = 5;
            byte[] withLookahead = Saved(s => ModelSerializer.Save(network, s)).ToArray();
            Assert.Equal(3, BitConverter.ToInt32(withLookahead, 4));
            Assert.Equal(5, ModelSerializer.LoadSequence(new MemoryStream(withLookahead)).Optimizers.First().LookaheadSteps);
        }
    }
}
