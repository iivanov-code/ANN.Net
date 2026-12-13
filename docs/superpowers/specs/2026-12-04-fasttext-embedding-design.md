# fastText embedding network design

Date: 2026-12-04

## Goal

Add a fastText network next to word2vec: word embeddings trained with negative
sampling where a word is represented by its own vector together with the
vectors of its character n-grams. Words outside the vocabulary, misspellings
and other forms of known words then still get a meaningful vector.

## Decisions

- **Same training as word2vec.** Skip-gram and continuous bag of words with
  negative sampling, subsampling and (dynamic) context windows. The shared
  pieces moved from `Word2VecNetwork` into the internal `NegativeSampling`
  helper, which both networks use; word2vec behaves exactly as before.
- **Subwords as in the reference implementation.** The word is wrapped in `<`
  and `>`; its n-grams of `MinN` to `MaxN` characters (a surrogate pair is one
  character, a lone `<` or `>` is never an n-gram) are hashed with 32 bit
  FNV-1a over UTF-8 into `BucketCount` rows. `MaxN = 0` or `BucketCount = 0`
  turns subwords off.
- **Matrices.** The input matrix holds one row per word followed by one row
  per bucket, uniform in `[-1 / dimension, 1 / dimension]`; the output matrix
  holds one row per word, starting at zero. Every row has one `ArrayOptimizer`
  registered in `Optimizers`, as in word2vec.
- **Word vector.** A word of the vocabulary is the mean of its own row and its
  n-gram rows; any other word is the mean of its n-gram rows, or zero without
  n-grams. `Propagate` averages the rows of all input words together, so CBOW
  averages every row of every context word.
- **Gradient.** As in the reference implementation (outside its supervised
  mode) every input row takes the whole gradient of the hidden vector, not
  `1 / rows` of it; with a dozen or more rows per word the divided gradient
  would train the n-grams that much slower. A row that occurs several times in
  one sample takes one step with the gradient times its occurrences.
- **Defaults of the reference implementation** (`NoiseDistributionPower` 0.5,
  `SubsamplingThreshold` 1e-4, n from 3 to 6), except `BucketCount`: 200,000
  instead of 2,000,000, because every row and its optimizer are allocated when
  the network is built.
- **Vocabulary of words.** The network needs the spelling of its words, so it
  is built from the list of words (the position is the token id) rather than
  a vocabulary size. `BuildWordVocabulary` collects the words of a corpus seen
  at least `minCount` times (5 as in fastText), most frequent first and ties in
  ordinal order. Training on sentences of words leaves out unknown words.
- **Same interface for token ids.** `IFastTextNetwork` extends
  `IEmbeddingNetwork`, so the network works wherever word2vec does.
  `GetEmbedding`, `Embed` and `Embeddings` return the computed word vectors;
  `Embeddings` is therefore a copy, not the live matrix.

## Public surface

```csharp
public class FastTextSettings
{
    public ushort EmbeddingDimension { get; set; } = 100;
    public Word2VecArchitecture Architecture { get; set; }   // SkipGram
    public ushort WindowSize { get; set; } = 5;
    public bool UseDynamicWindow { get; set; } = true;
    public ushort NegativeSamplesCount { get; set; } = 5;
    public float NoiseDistributionPower { get; set; } = 0.5f;
    public float SubsamplingThreshold { get; set; } = 1e-4f; // 0 disables
    public ushort MinN { get; set; } = 3;
    public ushort MaxN { get; set; } = 6;                    // 0 turns subwords off
    public int BucketCount { get; set; } = 200_000;          // 0 turns subwords off
    public int? Seed { get; set; }
    public OptimizerTypes OptimizerType { get; set; }
}

public interface IFastTextNetwork : IEmbeddingNetwork
{
    IReadOnlyList<string> Words { get; }
    int BucketCount { get; }
    int GetToken(string word);                               // -1 when unknown
    int[] Encode(IEnumerable<string> words);                 // unknown words left out
    IReadOnlyList<string> GetSubwords(string word);
    Quad[] GetWordVector(string word);                       // any word
    Quad CosineSimilarity(string first, string second);
    IReadOnlyList<(string Word, Quad Similarity)> MostSimilar(string word, int count);
    Quad Train(IEnumerable<string[]> sentences);             // one epoch
}

IFastTextNetwork NetworkFactory.BuildFastText(FastTextSettings settings, IEnumerable<string> vocabulary)
IReadOnlyList<string> NetworkFactory.BuildWordVocabulary(IEnumerable<string[]> sentences, int minCount = 5)
```

## Error handling

Settings are validated as for word2vec, plus `BucketCount >= 0` and
`1 <= MinN <= MaxN` when `MaxN > 0`. The vocabulary needs at least 2 distinct,
non-empty words. Null words throw; token ids outside the vocabulary,
`Backpropagate` before `Propagate` and a wrong targets count throw as in
word2vec.

## Testing

xunit tests in `ANN.Net.Tests/Embeddings`:

- n-gram extraction (order, markers, whole word, surrogate pairs, short words)
  and FNV-1a test vectors,
- fresh scores of one half, one optimizer per row, loss decreasing on a
  repeated sample, no change with a zero learning rate, n-gram rows of the
  input word (and only those) trained,
- both architectures on a two-cluster corpus put words of a cluster closer,
  and an unknown word that shares n-grams with half of a cluster is closest to
  the whole cluster, including words it shares no n-gram with,
- training on sentences equals training on their token ids, seeds reproduce,
  unknown-only and empty corpora return 0,
- subwords off, vocabulary building, invalid settings and vocabularies.

## Out of scope

Loading or saving `.bin` / `.vec` files of the reference implementation (its
hash sign-extends bytes above 127 and this one does not, so the rows of
non-ASCII n-grams would not line up anyway),
the supervised text classifier, word n-grams, product quantization, learning
rate decay and multithreading.
