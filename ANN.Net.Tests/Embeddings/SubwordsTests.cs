using System;
using System.Collections.Generic;
using ANN.Net.Embeddings;
using Xunit;

namespace ANN.Net.Tests.Embeddings
{
    public class SubwordsTests
    {
        [Fact]
        public void Extract_ReturnsNgramsOfTheMarkedWord_ShortestFirstAtEveryPosition()
        {
            List<string> ngrams = Subwords.Extract("where", 3, 4);

            Assert.Equal(new[] { "<wh", "<whe", "whe", "wher", "her", "here", "ere", "ere>", "re>" }, ngrams);
        }

        [Fact]
        public void Extract_WithLongNgrams_IncludesTheWholeMarkedWord()
        {
            List<string> ngrams = Subwords.Extract("cat", 3, 6);

            Assert.Equal(new[] { "<ca", "<cat", "<cat>", "cat", "cat>", "at>" }, ngrams);
        }

        [Fact]
        public void Extract_WithLengthOne_LeavesOutTheMarkers()
        {
            List<string> ngrams = Subwords.Extract("ab", 1, 1);

            Assert.Equal(new[] { "a", "b" }, ngrams);
        }

        [Fact]
        public void Extract_KeepsSurrogatePairsTogether()
        {
            // the emoji is one character made of two UTF-16 code units
            List<string> ngrams = Subwords.Extract("a\U0001F600", 3, 3);

            Assert.Equal(new[] { "<a\U0001F600", "a\U0001F600>" }, ngrams);
        }

        [Fact]
        public void Extract_WithMaxNZero_IsEmpty()
        {
            Assert.Empty(Subwords.Extract("where", 3, 0));
        }

        [Fact]
        public void Extract_ShortWord_HasOnlyTheNgramsThatFit()
        {
            Assert.Empty(Subwords.Extract(string.Empty, 3, 6));
            Assert.Equal(new[] { "<a>" }, Subwords.Extract("a", 3, 6));
        }

        [Fact]
        public void Hash_IsFnv1a()
        {
            Assert.Equal(2166136261u, Subwords.Hash(string.Empty));
            Assert.Equal(0xE40C292Cu, Subwords.Hash("a"));
            Assert.Equal(0xBF9CF968u, Subwords.Hash("foobar"));
        }

        [Fact]
        public void NullWord_Throws()
        {
            Assert.Throws<ArgumentNullException>(() => Subwords.Extract(null, 3, 6));
            Assert.Throws<ArgumentNullException>(() => Subwords.Hash(null));
        }
    }
}
