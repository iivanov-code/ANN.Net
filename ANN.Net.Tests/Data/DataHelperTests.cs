using System;
using System.Globalization;
using System.IO;
using System.Linq;
using ANN.Net.Data;
using Xunit;

namespace ANN.Net.Tests.Data
{
    /// <summary>
    /// Feature scaling, one-hot encoding, train/test splits, k-fold and CSV reading
    /// </summary>
    public class DataHelperTests
    {
        private static readonly Quad[][] Samples =
        {
            new Quad[] { 1, 10, 5 },
            new Quad[] { 2, 20, 5 },
            new Quad[] { 3, 30, 5 },
            new Quad[] { 6, 60, 5 }
        };

        [Fact]
        public void Standardizer_GivesZeroMeanAndUnitDeviation()
        {
            var scaler = new Standardizer();
            Quad[][] scaled = scaler.FitTransform(Samples);

            Assert.Equal(new[] { 3f, 30f, 5f }, scaler.Means);
            Assert.Equal((float)Math.Sqrt(3.5), scaler.Deviations[0], 5);
            for (int c = 0; c < 2; c++)
            {
                Assert.Equal(0, scaled.Average(x => (float)x[c]), 5);
                Assert.Equal(1, Math.Sqrt(scaled.Average(x => (float)x[c] * (float)x[c])), 5);
            }

            // a constant column is only centred
            Assert.All(scaled, x => Assert.Equal(0, (float)x[2]));
        }

        [Fact]
        public void Standardizer_InverseTransformRestoresTheSamples()
        {
            var scaler = new Standardizer();
            Quad[][] back = scaler.InverseTransform(scaler.FitTransform(Samples));

            for (int r = 0; r < Samples.Length; r++)
            {
                for (int c = 0; c < 3; c++) Assert.Equal((float)Samples[r][c], (float)back[r][c], 4);
            }
        }

        [Fact]
        public void Standardizer_FromGivenStatistics()
        {
            var scaler = new Standardizer(new[] { 1f, 2f }, new[] { 2f, 4f });

            Assert.Equal(new[] { 1f, 0.5f }, scaler.Transform(new Quad[] { 3, 4 }).Select(x => (float)x));
            Assert.Throws<ArgumentException>(() => scaler.Transform(new Quad[] { 1 }));
        }

        [Fact]
        public void MinMaxScaler_MapsToTheRange()
        {
            var scaler = new MinMaxScaler(-1, 1);
            Quad[][] scaled = scaler.FitTransform(Samples);

            Assert.Equal(new[] { -1f, -1f, 0f }, scaled[0].Select(x => (float)x));
            Assert.Equal(new[] { 1f, 1f, 0f }, scaled[3].Select(x => (float)x));
            Assert.Equal(-0.6f, (float)scaled[1][0], 5);

            Quad[] back = scaler.InverseTransform(scaled[1]);
            Assert.Equal(new[] { 2f, 20f, 5f }, back.Select(x => (float)Math.Round(x, 4)));
            Assert.Throws<ArgumentException>(() => new MinMaxScaler(1, 1));
        }

        [Fact]
        public void OneHot_EncodesAndDecodes()
        {
            Assert.Equal(new[] { 0f, 0f, 1f }, OneHot.Encode(2, 3).Select(x => (float)x));
            Assert.Equal(1, OneHot.Decode(new Quad[] { 0.2f, 0.5f, 0.5f }));
            Assert.Throws<ArgumentOutOfRangeException>(() => OneHot.Encode(3, 3));
            Assert.Equal(new[] { 0, 2, 1 }, OneHot.Encode(new[] { 0, 2, 1 }, 3).Select(OneHot.Decode));
        }

        [Fact]
        public void CategoryEncoder_SortsTheCategories()
        {
            var encoder = CategoryEncoder<string>.Fit(new[] { "dog", "cat", "dog", "bird" });

            Assert.Equal(new[] { "bird", "cat", "dog" }, encoder.Categories);
            Assert.Equal(new[] { 0f, 1f, 0f }, encoder.Encode("cat").Select(x => (float)x));
            Assert.Equal("dog", encoder.Decode(new Quad[] { 0.1f, 0.2f, 0.7f }));
            Assert.ThrowsAny<ArgumentException>(() => encoder.IndexOf("fish"));
        }

        [Fact]
        public void TrainTest_SplitsEverySampleOnce()
        {
            Fold fold = DataSplit.TrainTest(20, 0.25f, seed: 3);

            Assert.Equal(5, fold.Test.Count);
            Assert.Equal(15, fold.Training.Count);
            Assert.Equal(Enumerable.Range(0, 20), fold.Training.Concat(fold.Test).OrderBy(x => x));
            Assert.Equal(fold.Test, DataSplit.TrainTest(20, 0.25f, seed: 3).Test);
            Assert.NotEqual(Enumerable.Range(15, 5), fold.Test);
        }

        [Fact]
        public void TrainTest_WithoutShufflingKeepsTheOrder()
        {
            Fold fold = DataSplit.TrainTest(10, 0.3f, shuffle: false);

            Assert.Equal(new[] { 0, 1, 2 }, fold.Test);
            Assert.Equal(Enumerable.Range(3, 7), fold.Training);
        }

        [Fact]
        public void TrainTest_StratifiedKeepsTheClassShares()
        {
            int[] labels = Enumerable.Range(0, 40).Select(i => i < 30 ? 0 : 1).ToArray();
            Fold fold = DataSplit.TrainTest(40, 0.2f, seed: 1, labels: labels);

            Assert.Equal(6, fold.Test.Count(i => labels[i] == 0));
            Assert.Equal(2, fold.Test.Count(i => labels[i] == 1));
        }

        [Fact]
        public void TrainTest_SplitsInputsAndTargetsTogether()
        {
            int[] inputs = Enumerable.Range(0, 10).ToArray();
            string[] targets = inputs.Select(x => x.ToString(CultureInfo.InvariantCulture)).ToArray();

            var (trainingInputs, trainingTargets, testInputs, testTargets) = DataSplit.TrainTest(inputs, targets, 0.5f, seed: 2);

            Assert.Equal(trainingInputs.Select(x => x.ToString(CultureInfo.InvariantCulture)), trainingTargets);
            Assert.Equal(testInputs.Select(x => x.ToString(CultureInfo.InvariantCulture)), testTargets);
            Assert.Equal(5, testInputs.Count);
        }

        [Fact]
        public void KFold_PutsEverySampleInExactlyOneTestPart()
        {
            var folds = DataSplit.KFold(11, 3, seed: 4);

            Assert.Equal(3, folds.Count);
            Assert.Equal(Enumerable.Range(0, 11), folds.SelectMany(x => x.Test).OrderBy(x => x));
            Assert.All(folds, x => Assert.InRange(x.Test.Count, 3, 4));
            Assert.All(folds, x => Assert.Empty(x.Training.Intersect(x.Test)));
            Assert.All(folds, x => Assert.Equal(11, x.Training.Count + x.Test.Count));

            string[] letters = "abcdefghijk".Select(x => x.ToString()).ToArray();
            Assert.Equal(folds[0].Test.Select(i => letters[i]), folds[0].TestOf(letters));
            Assert.Equal(folds[0].Training.Select(i => letters[i]), folds[0].TrainingOf(letters));
        }

        [Fact]
        public void KFold_StratifiedBalancesTheClasses()
        {
            int[] labels = Enumerable.Range(0, 12).Select(i => i % 3 == 0 ? 1 : 0).ToArray();
            var folds = DataSplit.KFold(12, 4, seed: 1, labels: labels);

            Assert.All(folds, x => Assert.Equal(1, x.Test.Count(i => labels[i] == 1)));
            Assert.All(folds, x => Assert.Equal(2, x.Test.Count(i => labels[i] == 0)));
        }

        [Fact]
        public void Labels_AreTheClassesOfOneHotTargets()
        {
            Assert.Equal(new[] { 1, 0 }, DataSplit.Labels(new[] { new Quad[] { 0, 1 }, new Quad[] { 1, 0 } }));
        }

        [Fact]
        public void Csv_ParsesQuotedFieldsAndTypes()
        {
            const string text = "size,colour,label\r\n1.5,\"red, dark\",yes\n2,blue,no\n\n-3e1,\"say \"\"hi\"\"\",yes\n";
            CsvTable table = CsvTable.Parse(text);

            Assert.Equal(new[] { "size", "colour", "label" }, table.Header);
            Assert.Equal(3, table.Rows.Count);
            Assert.Equal("red, dark", table.Rows[0][1]);
            Assert.Equal("say \"hi\"", table.Rows[2][1]);
            Assert.True(table.IsNumeric("size"));
            Assert.False(table.IsNumeric("label"));
            Assert.Equal(new[] { 1.5f, 2f, -30f }, table.Numbers("size").Select(x => (float)x[0]));

            var (vectors, encoder) = table.OneHot("label");
            Assert.Equal(new[] { "no", "yes" }, encoder.Categories);
            Assert.Equal(new[] { 1, 0, 1 }, vectors.Select(OneHot.Decode));

            Quad[][] features = table.Features("label");
            Assert.Equal(4, features[0].Length);
            Assert.Equal(new[] { 2f, 1f, 0f, 0f }, features[1].Select(x => (float)x));
        }

        [Fact]
        public void Csv_WithoutHeaderAndWithOtherDelimiterAndCulture()
        {
            CsvTable table = CsvTable.Parse("1,5;2\n3;4,25", new CsvOptions { HasHeader = false, Delimiter = ';', Culture = CultureInfo.GetCultureInfo("de-DE") });

            Assert.Equal(new[] { "0", "1" }, table.Header);
            Assert.Equal(new[] { 1.5f, 2f }, table.Numbers()[0].Select(x => (float)x));
            Assert.Equal(new[] { 3f, 4.25f }, table.Numbers()[1].Select(x => (float)x));
        }

        [Fact]
        public void Csv_RejectsRaggedRowsAndMissingColumns()
        {
            Assert.Throws<InvalidDataException>(() => CsvTable.Parse("a,b\n1,2,3\n"));
            Assert.Throws<InvalidDataException>(() => CsvTable.Parse("a,a\n1,2\n"));
            Assert.Throws<ArgumentException>(() => CsvTable.Parse("a,b\n1,2\n").Column("c"));
            Assert.Throws<FormatException>(() => CsvTable.Parse("a\nx\n").Numbers("a"));
        }

        [Fact]
        public void Csv_LoadsAFile()
        {
            string path = Path.Combine(Path.GetTempPath(), $"ann-net-{Guid.NewGuid():N}.csv");
            try
            {
                File.WriteAllText(path, "﻿x,y\n1,2\n");
                CsvTable table = CsvTable.Load(path);
                Assert.Equal(new[] { "x", "y" }, table.Header);
                Assert.Equal(new[] { 1f, 2f }, table.Numbers()[0].Select(x => (float)x));
            }
            finally
            {
                File.Delete(path);
            }
        }
    }
}
