using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Settings;
using ANN.Net.Maps;
using Xunit;

namespace ANN.Net.Tests.Maps
{
    /// <summary>
    /// Self-organizing maps built by <see cref="NetworkFactory.BuildSelfOrganizingMap"/>
    /// </summary>
    public class SelfOrganizingMapTests
    {
        private static SelfOrganizingMap Map(int inputs, int width, int height, SomTopology topology = SomTopology.Rectangular, bool toroidal = false,
                                             SomInitialization initialization = SomInitialization.Random, int seed = 1) =>
            (SelfOrganizingMap)NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings
            {
                InputSize = inputs, Width = width, Height = height, Topology = topology, Toroidal = toroidal, Initialization = initialization, Seed = seed
            });

        private static List<Quad[]> Uniform(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => new Quad[] { (Quad)random.NextDouble(), (Quad)random.NextDouble() }).ToList();
        }

        private static double PrototypeDistance(ISelfOrganizingMap map, int a, int b) =>
            Math.Sqrt(map.Prototype(a).Zip(map.Prototype(b), (x, y) => ((double)x - y) * ((double)x - y)).Sum());

        /// <summary>
        /// Mean prototype distance between grid neighbours divided by the mean over all pairs: small when the map is ordered
        /// </summary>
        private static double Order(ISelfOrganizingMap map)
        {
            var neighbours = new List<double>();
            var all = new List<double>();
            for (int a = 0; a < map.NodeCount; a++)
            {
                for (int b = a + 1; b < map.NodeCount; b++)
                {
                    double d = PrototypeDistance(map, a, b);
                    all.Add(d);
                    if (map.GridDistance(a, b) < 1.01) neighbours.Add(d);
                }
            }

            return neighbours.Average() / all.Average();
        }

        [Fact]
        public void Grids_HaveTheirNeighbours_AndToriWrapAround()
        {
            int Neighbours(ISelfOrganizingMap map, int node) => Enumerable.Range(0, map.NodeCount).Count(other => other != node && map.GridDistance(node, other) < 1.01);

            SelfOrganizingMap rectangular = Map(2, 5, 4), hexagonal = Map(2, 5, 4, SomTopology.Hexagonal);
            Assert.Equal(4, Neighbours(rectangular, (1 * 5) + 2));
            Assert.Equal(6, Neighbours(hexagonal, (1 * 5) + 2));
            Assert.Equal(6, Neighbours(hexagonal, (2 * 5) + 2));
            Assert.Equal(2, Neighbours(rectangular, 0));
            Assert.Equal(Math.Sqrt(2), rectangular.GridDistance(0, 6), 10);
            Assert.Equal((3, 2), rectangular.Coordinates(13));

            SelfOrganizingMap torus = Map(2, 5, 4, toroidal: true), hexagonalTorus = Map(2, 6, 4, SomTopology.Hexagonal, toroidal: true);
            Assert.Equal(1, torus.GridDistance(0, 4), 10);
            Assert.Equal(1, torus.GridDistance(0, 15), 10);
            Assert.All(Enumerable.Range(0, 20), node => Assert.Equal(4, Neighbours(torus, node)));
            Assert.All(Enumerable.Range(0, 24), node => Assert.Equal(6, Neighbours(hexagonalTorus, node)));
        }

        [Fact]
        public void BestMatchingUnit_IsTheNearestPrototype()
        {
            SelfOrganizingMap map = Map(3, 4, 4);
            map.Initialize(Enumerable.Range(0, 20).Select(i => new Quad[] { i, -i, i % 3 }).ToList());
            var random = new Random(2);
            for (int trial = 0; trial < 20; trial++)
            {
                Quad[] input = { (Quad)(random.NextDouble() * 20), (Quad)(-random.NextDouble() * 20), (Quad)(random.NextDouble() * 2) };
                Quad[] distances = map.Distances(input);
                int nearest = Array.IndexOf(distances, distances.Min());
                Assert.Equal(nearest, map.BestMatchingUnit(input));
                Assert.Equal(new Quad[] { map.Coordinates(nearest).X, map.Coordinates(nearest).Y }, map.Propagate(input));
                double expected = Math.Sqrt(map.Prototype(5).Zip(input, (p, x) => ((double)p - x) * ((double)p - x)).Sum());
                Assert.Equal(expected, distances[5], 4);
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void Map_UnfoldsOverUniformData(bool batch)
        {
            List<Quad[]> data = Uniform(500, 3);
            SelfOrganizingMap map = Map(2, 8, 8);
            map.Initialize(data);
            double before = map.QuantizationError(data), orderBefore = Order(map);

            double after = batch ? map.TrainBatch(data, 30) : map.Train(data, 30);
            double topographic = map.TopographicError(data), order = Order(map);
            Assert.True(after < 0.07 && after < before, $"Quantization error {after}, before training {before}");
            Assert.True(topographic < 0.1, $"Topographic error {topographic}");
            Assert.True(order < 0.25 && orderBefore > 0.8, $"Order {order}, before training {orderBefore}");
        }

        [Fact]
        public void BatchTraining_IsDeterministic()
        {
            List<Quad[]> data = Uniform(300, 4);
            SelfOrganizingMap first = Map(2, 6, 5, SomTopology.Hexagonal), second = Map(2, 6, 5, SomTopology.Hexagonal);
            first.TrainBatch(data, 15);
            second.TrainBatch(data, 15);
            Assert.Equal(first.Prototypes, second.Prototypes);
        }

        [Fact]
        public void RingData_OnAToroidalChain_GoesAroundTheRing()
        {
            var random = new Random(5);
            List<Quad[]> ring = Enumerable.Range(0, 400).Select(_ =>
            {
                double angle = random.NextDouble() * 2 * Math.PI;
                return new Quad[] { (Quad)Math.Cos(angle), (Quad)Math.Sin(angle) };
            }).ToList();
            SelfOrganizingMap chain = Map(2, 20, 1, toroidal: true);
            chain.TrainBatch(ring, 40);

            // neighbours on the chain, including its two ends, are neighbours on the ring
            double step = 2 * Math.Sin(Math.PI / 20);
            for (int node = 0; node < 20; node++) Assert.True(PrototypeDistance(chain, node, (node + 1) % 20) < 2 * step, $"Nodes {node} and {(node + 1) % 20} are apart");
            Assert.True(chain.TopographicError(ring) < 0.05);
        }

        /// <summary>
        /// Four clusters of colours: labelled nodes classify them, and the U-matrix is higher at the borders between them
        /// </summary>
        [Fact]
        public void Clusters_AreLabelled_AndTheUMatrixShowsTheirBorders()
        {
            var random = new Random(6);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            double[][] colours = { new[] { 0.9, 0.1, 0.1 }, new[] { 0.1, 0.9, 0.1 }, new[] { 0.1, 0.1, 0.9 }, new[] { 0.9, 0.9, 0.1 } };
            var data = new List<Quad[]>();
            var labels = new List<int>();
            for (int i = 0; i < 400; i++)
            {
                int label = i % 4;
                data.Add(colours[label].Select(c => (Quad)(c + (0.05 * Normal()))).ToArray());
                labels.Add(label);
            }

            SelfOrganizingMap map = Map(3, 8, 8, SomTopology.Hexagonal);
            map.TrainBatch(data, 30);
            map.Label(data, labels);
            Assert.All(map.NodeLabels, label => Assert.InRange(label, 0, 3));
            Assert.Equal(4, map.NodeLabels.Distinct().Count());

            var test = Enumerable.Range(0, 200).Select(i => (Input: colours[i % 4].Select(c => (Quad)(c + (0.05 * Normal()))).ToArray(), Label: i % 4)).ToList();
            Assert.All(test, t => Assert.Equal(t.Label, map.Classify(t.Input)));

            Quad[] u = map.UMatrix();
            bool Border(int node) => Enumerable.Range(0, map.NodeCount).Any(o => map.GridDistance(node, o) < 1.01 && o != node && map.NodeLabels[o] != map.NodeLabels[node]);
            double border = Enumerable.Range(0, map.NodeCount).Where(Border).Average(n => (double)u[n]);
            double inside = Enumerable.Range(0, map.NodeCount).Where(n => !Border(n)).Average(n => (double)u[n]);
            Assert.True(border > 2 * inside, $"U-matrix at borders {border}, inside clusters {inside}");
        }

        [Fact]
        public void LinearInitialization_SpreadsTheMapOverTheMainPlaneOfTheData()
        {
            // points on a tilted plane in three dimensions
            var random = new Random(7);
            double[] u = { 0.6, 0.8, 0 }, v = { 0, 0, 1 }, centre = { 2, -1, 0.5 };
            List<Quad[]> data = Enumerable.Range(0, 300).Select(_ =>
            {
                double a = (random.NextDouble() * 4) - 2, b = random.NextDouble() - 0.5;
                return Enumerable.Range(0, 3).Select(i => (Quad)(centre[i] + (a * u[i]) + (b * v[i]))).ToArray();
            }).ToList();
            double[] normal = { 0.8, -0.6, 0 };

            SelfOrganizingMap linear = Map(3, 10, 4, initialization: SomInitialization.Linear), randomMap = Map(3, 10, 4);
            linear.Initialize(data);
            randomMap.Initialize(data);
            for (int node = 0; node < linear.NodeCount; node++)
            {
                Quad[] p = linear.Prototype(node);
                Assert.Equal(0, Enumerable.Range(0, 3).Sum(i => ((double)p[i] - centre[i]) * normal[i]), 3);
            }

            // the grid spans both main directions, ±2 standard deviations of the data along each
            double Spread(double[] direction) => Enumerable.Range(0, linear.NodeCount)
                .Select(n => Enumerable.Range(0, 3).Sum(i => ((double)linear.Prototype(n)[i] - centre[i]) * direction[i])).Max();
            Assert.InRange(Spread(u), 0.9 * 2 * 4 / Math.Sqrt(12), 1.1 * 2 * 4 / Math.Sqrt(12));
            Assert.InRange(Spread(v), 0.9 * 2 / Math.Sqrt(12), 1.1 * 2 / Math.Sqrt(12));

            Assert.True(Order(linear) < 0.3, $"Order of the linear start {Order(linear)}");
            Assert.True(linear.QuantizationError(data) < randomMap.QuantizationError(data));
        }

        [Fact]
        public void SavedMap_LoadsWithItsPrototypesLabelsAndSettings()
        {
            List<Quad[]> data = Uniform(200, 8);
            SelfOrganizingMap map = Map(2, 6, 4, SomTopology.Hexagonal, toroidal: true, initialization: SomInitialization.Linear);
            map.Train(data, 5);
            map.Label(data, data.Select(x => x[0] > 0.5f ? 1 : 0).ToList());

            using var stream = new MemoryStream();
            map.Save(stream);
            stream.Position = 0;
            var loaded = (SelfOrganizingMap)Assert.IsAssignableFrom<ISelfOrganizingMap>(ANNetwork.Load(stream));

            Assert.Equal(map.Prototypes, loaded.Prototypes);
            Assert.Equal(map.NodeLabels, loaded.NodeLabels);
            Assert.Equal(SomTopology.Hexagonal, loaded.Topology);
            Assert.True(loaded.Toroidal);
            Assert.Equal(map.BestMatchingUnit(0.3f, 0.7f), loaded.BestMatchingUnit(0.3f, 0.7f));
            Assert.Equal(map.Classify(0.9f, 0.1f), loaded.Classify(0.9f, 0.1f));
        }

        [Fact]
        public void InvalidUse_IsRejected()
        {
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings { InputSize = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings { InputSize = 2, Width = 0 }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings
            {
                InputSize = 2, Topology = SomTopology.Hexagonal, Toroidal = true, Height = 5
            }));
            Assert.Throws<ArgumentException>(() => NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings { InputSize = 2, InitialLearningRate = 2 }));

            SelfOrganizingMap map = Map(2, 3, 3);
            Assert.Throws<ArgumentException>(() => map.Train(new List<Quad[]>(), 1));
            Assert.Throws<ArgumentOutOfRangeException>(() => map.TrainBatch(Uniform(5, 1), 0));
            Assert.Throws<ArgumentException>(() => map.BestMatchingUnit(1, 2, 3));
            Assert.Throws<ArgumentException>(() => map.Label(Uniform(5, 1), new[] { 1 }));
            Assert.Throws<ArgumentOutOfRangeException>(() => map.Prototype(9));
            Assert.Throws<NotSupportedException>(() => map.Backpropagate(1, 1));
            Assert.Throws<NotSupportedException>(() => NetworkCompactor.Compact(map));
        }
    }
}
