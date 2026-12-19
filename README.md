## License

Copyright (C) 2021-2026 Ivelin Kirilov Ivanov

ANN.Net is licensed under the [GNU General Public License v3.0](LICENSE).
You may use, modify and redistribute it, provided that any distributed
modifications or derivative works are also released under GPLv3 with
source code made available.

 # ANN.Net Artificial Neural Network
C# implementation of standart deep neural network, with different types of neuro activation functions.


<p align = "center">
   <img src = "https://img.shields.io/github/languages/count/xtremista89/ANN.Net?style=for-the-badge">
   <img src = "https://img.shields.io/github/license/xtremista89/ANN.Net?style=for-the-badge">
   <img src = "https://img.shields.io/github/repo-size/xtremista89/ANN.Net?style=for-the-badge">
   <img src = "https://img.shields.io/github/languages/top/xtremista89/ANN.Net?style=for-the-badge">
   <img src = "https://img.shields.io/github/last-commit/xtremista89/ANN.Net?style=for-the-badge">
  </p>
<br>

## Compact networks for inference

A trained network keeps an object for every neuron, synapse, layer and optimizer. `NetworkCompactor.Compact`
copies it into flat weight arrays for inference:

```csharp
ICompactNetwork compact = NetworkCompactor.Compact(network);   // layered, graph or convolutional
Quad[] outputs = compact.Propagate(inputs);                    // the same values as network.Propagate
network = null;                                                // the original can now be freed
```

| Network | Memory | One propagation |
|---|---|---|
| Layered 784-256-256-10 | 80.3 MB → 1.1 MB | 60.7 ms → 0.036 ms |
| ResNet-18, 224 × 224 | 555 MB → 46.7 MB | 7.9 s → 0.08 s |

### 16-bit and 8-bit weights

`CompactOptions.Precision` stores the weight matrices as 16-bit floats or as 8-bit integers with one scale per neuron
or filter (symmetric quantization, the largest weight maps to ±127). Biases, input normalization and batch
normalization stay 32-bit.

```csharp
ICompactNetwork small = NetworkCompactor.Compact(network, new CompactOptions { Precision = WeightPrecision.Int8 });
byte[] onnx = OnnxExporter.Export(network, new OnnxExportOptions { WeightPrecision = WeightPrecision.Int8 });
```

| | Single | Half | Int8 |
|---|---|---|---|
| ResNet-18 weights | 46.7 MB | 23.4 MB | 11.7 MB |
| ResNet-18, one image | 81 ms | 86 ms | 84 ms |
| 784-256-256-10, one propagation | 36 µs | 137 µs | 42 µs |
| Trained 10-48-48-4 classifier, test accuracy | 98.4 % | 98.4 % | 98.4 % |
| Largest output change of that classifier | — | 0.001 | 0.014 |

16-bit weights cost conversion time when every weight is used once per propagation, as in dense layers; batches
(below) and convolutions convert every weight row once for many inputs. `OnnxExportOptions.WeightPrecision` writes the same
weights to ONNX (float16 initializers cast to float, int8 initializers with `DequantizeLinear`), so the exported
graph computes what the compact network of that precision computes. ONNX Runtime may then also quantize the inputs
of the matrix products it fuses with `DequantizeLinear`, which changes the outputs by a little more rounding.

### Training with 16-bit and 8-bit weights

Quantization-aware training lets the network learn weights that keep working after rounding. While it is on,
the network computes with its weight matrices and filters rounded to 16-bit floats, bfloat16 or 8-bit integers,
and the optimizers keep 32-bit master copies. The gradient at the rounded weights is applied to the master copy
unchanged (the straight-through estimator), so steps smaller than the rounding still add up, and the weights are
rounded again after every step. Biases and normalization parameters stay 32-bit.

```csharp
QuantizationAwareTraining.Enable(network.Optimizers, QuantizationFormat.Int8);   // Half, BFloat16 or Int8
network.TrainBatch(inputs, targets);                                             // or any other training
QuantizationAwareTraining.Disable(network.Optimizers);                           // keeps the rounded weights

ICompactNetwork small = NetworkCompactor.Compact(network, new CompactOptions { Precision = WeightPrecision.Int8 });
```

Int8 uses the compact networks' scheme, one scale per neuron or filter, so the compact network of that precision
computes what the trained network computes. `Disable(optimizers, keepQuantized: false)` returns to the 32-bit
master copies instead, and calling `Enable` with another format rounds the same master copies again. It works
for matrix, convolutional, transformer, encoder-decoder, recurrent and graph neural networks and Word2Vec;
neuron-graph networks can be converted with `NetworkFactory.ToMatrix` first. Batch training is unchanged and
still gives the same result on any number of threads. A saved network holds the rounded weights it computes with.
Saved with `new SaveOptions { OptimizerState = true }`, the file also holds the format and the 32-bit master copies,
so the loaded network is still in quantization-aware training and goes on exactly as if it had not stopped; saved
without, training continues from the rounded weights after `Enable` again.

### Speed

```csharp
var outputs = new float[compact.OutputCount];
compact.Propagate(inputs, outputs);                  // spans: no allocation in graph and layered networks
float[][] results = compact.PropagateBatch(samples); // many samples on all processors
```

`PropagateBatch` gives exactly the outputs of one sample at a time. Graph and layered networks compute blocks of 32
samples together, converting every 16-bit and 8-bit weight row once per block, and spread the blocks over the
processors; convolutional networks spread the samples. A single convolution large enough spreads its output rows
over the processors. Matrix products use SIMD and four weight rows per pass, and rows whose input is 0 (after ReLU,
or the padding of a convolution) are skipped. On 4 cores:

| | One sample | Batch, per sample |
|---|---|---|
| 784-256-256-10, single / half / int8 | 36 / 137 / 42 µs | 12 / 15 / 14 µs |
| ResNet-18, single / half / int8 | 81 / 86 / 84 ms | 50 / 66 / 58 ms |

### Pruning

`CompactOptions.PruneThreshold` removes the weights below a magnitude, `PruneFraction` the given share of the
smallest weights across the whole network. In neuron graphs a neuron left without inputs computes a constant that is
added to the biases of the neurons it feeds, and neurons that feed nothing any more are removed, so whole branches
disappear. Matrices that end up mostly zero are stored as their non-zero weights with column indexes (6 bytes per
float weight, 3 per int8 weight), which pays off once less than about a third (int8: a sixth) of them remain.
Biases are never pruned.

```csharp
var options = new CompactOptions { PruneFraction = 0.8, Precision = WeightPrecision.Int8 };
ICompactNetwork pruned = NetworkCompactor.Compact(network, options);
```

| Trained 10-48-48-4 classifier | Accuracy | Size |
|---|---|---|
| Not pruned | 98.4 % | 12,744 bytes |
| 70 % of the weights pruned | 98.8 % | 8,212 bytes (int8: 2,863) |
| 80 % pruned | 97.9 % | 6,552 bytes (int8: 2,358) |
| 90 % pruned | 26.8 % | 2,378 bytes |

Pruning does not retrain the network, so how much it tolerates depends on the network; check the accuracy.

### Saving compact networks

```csharp
CompactNetworkSerializer.Save(compact, "model.annc");
ICompactNetwork loaded = CompactNetworkSerializer.Load("model.annc");
```

The binary file holds the weights as they are stored (32-bit, 16-bit or 8-bit, dense or sparse), so it is about
`SizeInBytes` long — 11.7 MB for an int8 ResNet-18 — and the loaded network computes bit for bit what the saved one
computes. Loading checks that every operation fits the one before it and throws `InvalidDataException` for a damaged
file. A compact network cannot be trained; save the network itself with `NetworkSerializer` (or `ModelSerializer` for
transformers, recurrent networks and language models) for that, or export it
to ONNX for other tools.

Neuron graphs become a few weight matrices evaluated level by level (the same plan the ONNX export uses), and
batch normalizations that follow a convolution are folded into it. Convolutions run as one matrix product per
output position over all filters, with SIMD. Convolutional networks compute as with
`Training = false`. A compact network is a snapshot: training the original later does not change it. It keeps no
state between calls, so one copy can serve several threads at once. `NetworkCompactor.CompactGraph(settings)`
compiles `GraphNetworkSettings` straight into a compact network without building the graph network first, which is
how NEAT evaluates its genomes.

### Transformers

`NetworkCompactor.CompactSequence(transformer, options)` copies a transformer into one weight matrix per projection,
applied to all tokens of a sequence at once. With 32-bit weights it computes bit for bit what the transformer
computes; precision, pruning, `PropagateBatch` and `CompactNetworkSerializer.Save`/`LoadSequence` work as for other
compact networks.

| d = 256, 8 heads, 6 layers, 4.8 M parameters, 64 tokens | Memory | One sequence | Batch of 8, per sequence |
|---|---|---|---|
| Transformer, trained with Adam | 57.4 MB | 570 ms | — |
| Compact, single | 19.3 MB | 40 ms | 15 ms |
| Compact, half | 9.7 MB | 41 ms | 13 ms |
| Compact, int8 | 5.0 MB | 39 ms | 15 ms |

Recurrent networks cannot be compacted yet: [LSTM and GRU networks](#recurrent-networks-lstm-and-gru) keep their
weights in arrays already, but the compactor does not take them; `BuildRNN` and `BuildCellRNN` return null, and
layers with `NeuronType.RNN` in `BuildFFN` connect the neurons of a layer to each other within one propagation instead
of to the previous time step, so they keep no state between inputs.

## Training in batches on all processors

Matrix, convolutional and transformer networks train mini-batches on all processors with `TrainBatch`:

```csharp
Quad loss = network.TrainBatch(inputs, targets);                                    // mean loss of the batch
loss = network.TrainBatch(inputs, targets, new BatchOptions { ChunkSize = 4, MaxDegreeOfParallelism = 2 });
```

The batch is split into chunks of `ChunkSize` samples (8 by default). Every chunk runs on one thread on a replica of
the network that shares its weights but keeps its own per-sample state, and whose optimizers only add up gradients.
The weights do not change during the batch; afterwards every weight is updated once with the mean gradient, the
chunks added in a fixed order. The result therefore depends on the chunk size but not on the number of processors:
the same training gives the same network on every machine. A batch of one sample trains exactly like `Propagate`
and `Backpropagate`. Batch normalization normalizes every image by its own statistics, as when training image by
image, and its running averages advance image by image in batch order. Every chunk keeps a copy of the gradients, so a
batch needs about (batch size / chunk size) x 4 bytes per parameter more memory; the replicas are kept for the next
batch. Transformers with neuron feed-forward networks cannot train in batches.

| 4 cores, Adam | One sample at a time | `TrainBatch` | |
|---|---|---|---|
| Matrix 784-256-256-10, batch 64 | 2,485 µs per sample | 720 µs | 3.5× |
| Small ResNet, 3 × 32 × 32, batch 32 | 119 ms per image | 34 ms | 3.5× |
| Transformer d = 64, 32 tokens, batch 32 | 15.6 ms per sequence | 4.2 ms | 3.7× |

### Gradient accumulation

A batch larger than memory allows can be trained in pieces: `BatchOptions.AccumulateGradients` adds the gradients of a
`TrainBatch` to those collected since the last update and leaves the weights unchanged; the next `TrainBatch` without
it updates every weight once with the mean gradient of all those samples, as one batch of all of them would (up to the
order in which float gradients are added). Clipping (`MaxGradientNorm`) applies once, to the accumulated mean. The
training loop does this with `TrainingOptions.GradientAccumulationSteps`:

```csharp
NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
{
    BatchSize = 16,
    GradientAccumulationSteps = 4,      // one update per 4 batches of 16: an effective batch of 64
    Schedule = LearningRateSchedule.Cosine(totalSteps: epochs * updatesPerEpoch),
    BatchOptions = new BatchOptions { MaxGradientNorm = 1 }
});

// or by hand
network.TrainBatch(firstHalf, firstTargets, new BatchOptions { AccumulateGradients = true });
network.TrainBatch(secondHalf, secondTargets);       // one update with the mean of both halves
```

It works for every network with `TrainBatch` (matrix, convolutional, transformer, recurrent, encoder-decoder and graph
neural networks) and in `Fit`, `FitSequences`, `FitEncoderDecoder`, `FitGraphs` and distillation; a value above 1 makes
`Fit` train through `TrainBatch` also with a batch size of 1, so neuron networks, which train sample by sample, refuse
it. The learning rate schedule advances once per update, not per batch. The last group of an epoch may hold fewer
batches: it is applied at the end of the epoch with the mean of the samples it has, as a smaller last batch would be,
so no gradient carries over into the next epoch. Batch normalization and dropout advance batch by batch as before. The
accumulated gradients live only in the training replicas: a network saved between the batches of a group (the training
loop never does) holds the weights of the last update, and the gradients collected since are not in the file. The tests
check that micro-batches of uneven sizes give the weights of one large batch for every kind of network, also through
the training loop with a schedule and clipping.

## Training loop: validation, early stopping and the best network

`NetworkTrainer.Fit` trains any network that learns from targets for a number of epochs, visiting the samples in a new
random order every epoch, and measures validation data after every epoch:

```csharp
TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
{
    Epochs = 200,
    BatchSize = 32,                // TrainBatch on all processors; 1 (the default) trains sample by sample
    ValidationSplit = 0.2f,        // or ValidationInputs / ValidationTargets
    Patience = 10,                 // stop after 10 epochs without a lower validation loss
    Seed = 1,                      // the same shuffling every run
    Accuracy = true
});

IMatrixNetwork best = result.BestNetwork;                    // a copy after the epoch with the lowest validation loss
foreach (EpochResult epoch in result.History) Console.WriteLine($"{epoch.Epoch}: {(float)epoch.TrainingLoss} {(float?)epoch.ValidationLoss}");
```

- **Validation** runs outside training mode: dropout passes every value and batch normalization uses its running
  averages. The network's `Training` is as before afterwards. A `ValidationSplit` keeps the last samples apart, before
  any shuffling. `NetworkTrainer.Evaluate(network, inputs, targets)` measures any data the same way.
- **Early stopping** watches the validation loss, or the training loss without validation data. An epoch improves when
  its loss is lower than the best so far by more than `MinDelta`. Training stops after `Patience` epochs without an
  improvement (null, the default, never stops early).
- **The best network** is saved with `NetworkSerializer` whenever the loss improves and loaded once at the end. Its
  optimizers start afresh, as after loading any saved network. The trained network itself stays as the last epoch left
  it. Set `KeepBestNetwork = false` to skip the copies.
- **Batches** of more than one sample use `TrainBatch` and need a matrix or convolutional network; other networks train
  sample by sample. `GradientAccumulationSteps` updates once per that many batches (see
  [Gradient accumulation](#gradient-accumulation)).
- **Learning rate schedules**: `Schedule` sets every optimizer's learning rate before each update (not each accumulated
  batch) to its starting rate times the schedule's factor, and puts the starting rates back at the end. `EpochResult.LearningRateFactor` records
  the factor after every epoch.
- **Gradient clipping**: `BatchOptions = new BatchOptions { MaxGradientNorm = 1 }` scales the mean gradient of every
  batch down to at most that global L2 norm (all tensors together). It applies to every `TrainBatch`, so with
  clipping even a batch size of 1 trains through `TrainBatch`.
- **Stopping** also happens when the training loss is not a finite number (`Diverged`) or when the `EpochCompleted`
  callback returns false (`Cancelled`).

`INetwork.Loss(targets)` gives the loss of the last propagation, as `Backpropagate` would return it, without
training. It is implemented by the neuron, graph, KAN, matrix, convolutional, nested and mixture-of-experts networks.

### Learning rate schedules

| `LearningRateSchedule` | Factor at update t |
|---|---|
| `Constant()` | 1 |
| `StepDecay(stepSize, gamma)` | gamma^⌊t / stepSize⌋ |
| `Exponential(gamma)` | gamma^t |
| `Linear(totalSteps, endFactor)` | from 1 to endFactor over totalSteps, then endFactor |
| `Cosine(totalSteps, minimumFactor)` | cosine annealing from 1 to minimumFactor, then minimumFactor |
| `CosineWithRestarts(cycleSteps, minimumFactor, cycleMultiplier)` | cosine annealing that restarts (SGDR), each cycle cycleMultiplier times longer |
| `Triangular(halfCycle, minimumFactor)` | cyclical: from minimumFactor up to 1 and back every 2 halfCycle updates |
| `InverseSquareRoot(warmupSteps)` | min((t + 1) / warmupSteps, sqrt(warmupSteps / (t + 1))), as in "Attention Is All You Need" |
| `schedule.WithWarmup(warmupSteps, startFactor)` | linear warmup from startFactor, then the schedule from its first update |

```csharp
var options = new TrainingOptions
{
    Epochs = 30, BatchSize = 16,
    Schedule = LearningRateSchedule.Cosine(totalSteps: 30 * batchesPerEpoch, minimumFactor: 0.05f).WithWarmup(100),
    BatchOptions = new BatchOptions { MaxGradientNorm = 1 }
};
```

`LearningRateScheduler` applies a schedule by hand: `new LearningRateScheduler(network.Optimizers, schedule)`, then
`Advance()` after every update and `Restore()` at the end.

### Sequence, encoder-decoder and graph networks

The same loop trains the other kinds of networks, with the same options, validation, early stopping, schedules and
clipping. The best network is a copy saved with `ModelSerializer`.

```csharp
NetworkTrainer.FitSequences(transformerOrRecurrent, sequences, targets, options, validationSequences, validationTargets);
NetworkTrainer.FitEncoderDecoder(encoderDecoder, sources, decoderInputs, targets, options, (validSources, validInputs, validTargets));
NetworkTrainer.FitGraphs(graphNetwork, graphs, targets, options, validationGraphs, validationTargets);
```

Targets have one vector per position (or node; null where there is none), and `Accuracy` counts the positions whose
largest output is the target's. Without validation data, `ValidationSplit` keeps the last samples apart.

### Checkpoints on disk and resuming

`Checkpoints` writes the training to disk as it goes, and `ResumeFrom` continues a training that was interrupted (a
crash, a reboot, a preempted machine) from its latest checkpoint:

```csharp
var options = new TrainingOptions
{
    Epochs = 100, BatchSize = 32, ValidationSplit = 0.2f, Patience = 10, Seed = 1,
    Checkpoints = new CheckpointOptions
    {
        Directory = "checkpoints",   // created when missing
        Every = 5,                   // after every 5th epoch and after the last one (default 1)
        KeepLast = 3,                // older checkpoints are deleted (default 3; 0 keeps all)
        SaveBest = true,             // best.ann / best.annm whenever the monitored value improves (default)
        OptimizerState = true        // Adam moments, step counts, Lookahead slow weights (default)
    },
    ResumeFrom = "checkpoints"       // its latest checkpoint; a directory without checkpoints starts afresh
};

IMatrixNetwork network = BuildNetwork();   // built like the one that was trained
TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, options);
string latest = NetworkTrainer.FindLatestCheckpoint("checkpoints");   // its .json file, or null
```

With the same options and data, a training that is interrupted and resumed ends exactly as one that was not: the same
weights bit for bit and the same `TrainingResult` (every `EpochResult` with its validation metrics, `BestEpoch`,
`BestLoss`, `BestMetric`, `BestNetwork`, `StoppedEarly`). Resuming restores into the network passed to training its
weights, optimizer state (also Lookahead's slow weights), frozen tensors, the running averages of batch normalization and the positions of every dropout mask, also those of the
replicas that `TrainBatch` trains on; and into the loop the epoch, the history, early stopping (best value, its epoch,
the epochs since), the position of the learning rate schedule, the random numbers and sample order of the
shuffling, and the random numbers of the data augmentation (`Augmentation`). Gradient accumulation needs nothing: the training loop applies the last accumulated group at the end of every
epoch, and checkpoints are only written between epochs. The tests interrupt and resume matrix, convolutional,
transformer, recurrent, encoder-decoder and graph neural networks (with dropout, batch normalization, gradient
accumulation, schedules, Lookahead and data augmentation), sample by sample and in batches, and `NetworkTrainer.Distill`.
Resuming with or without augmentation where the checkpoint was made the other way throws `InvalidDataException`.

A checkpoint after epoch 12 is two files: `checkpoint-000012.ann` (or `.annm`), the network saved with
`NetworkSerializer` (matrix and convolutional networks) or `ModelSerializer` (transformers, encoder-decoder, recurrent
and graph neural networks) with its optimizer state, which also loads on its own; and `checkpoint-000012.json`, the
state of the loop. Every file goes to a temporary file in the same directory first and is then renamed over the old
one, so a crash never leaves a half-written checkpoint; the JSON file is written last and marks the checkpoint as
complete. `ResumeFrom` also takes either file of a checkpoint; resuming from an earlier checkpoint than the latest
replaces the later ones as training goes on. Notes:

- The network passed in must have the same architecture (the same tensors, LoRA adapters and optimizer types), and the
  training samples must be the same ones; otherwise resuming throws `InvalidDataException`. The learning rates, weight
  decay and Lookahead settings come from the checkpoint.
- `TrainingResult.BestNetwork` of a resumed training comes from `best.ann`, so keep `SaveBest` on. If that file holds a
  later best network than the checkpoint (the training went on after it), the resumed training finds it again when it
  reaches that epoch.
- Without `OptimizerState` the optimizers start afresh after resuming, so the result differs.
- Checkpoints support the networks above; other networks (neuron, graph, nested ones) throw `NotSupportedException`.
  Save those with `NetworkSerializer` from the `EpochCompleted` callback instead.

## Metrics

`Metrics` (namespace `ANN.Net.Evaluation`) measures predictions beyond loss and accuracy. Classification takes rows of
class scores (soft-max probabilities or other scores; one score per row is the probability of class 1 of a binary
problem) with integer labels or one-hot target rows; regression takes prediction and target rows.

```csharp
ClassificationReport report = Metrics.Classification(scores, labels);          // or (scores, oneHotTargets)
int[][] confusion = report.ConfusionMatrix.ToArray();                          // rows: target class, columns: predicted
Console.WriteLine($"{(float)report.MacroF1} {(float)report.WeightedF1} {(float)report.RocAuc} {(float)report.LogLoss}");
Quad top5 = report.TopKAccuracy(5);
IReadOnlyList<Quad> f1PerClass = report.F1;

// binary networks with one sigmoid output: a score of at least the threshold predicts class 1
ClassificationReport binary = Metrics.Classification(probabilities, labels, threshold: 0.3f);
Quad precision = binary.Precision[1], auc = binary.RocAuc, ap = binary.AveragePrecision;

RegressionReport regression = Metrics.Regression(predictions, targets);
Console.WriteLine($"{(float)regression.MeanAbsoluteError} {(float)regression.RootMeanSquaredError} {(float)regression.R2}");
IReadOnlyList<Quad> r2PerOutput = regression.R2PerOutput;
```

The helpers propagate a network over a data set outside training mode (no dropout, the running averages of batch
normalization) and report on its outputs. Sequence, encoder-decoder and graph networks count every position or node
that has a target (null targets are skipped):

```csharp
ClassificationReport dense = Metrics.Classify(matrixOrConvolutionalNetwork, inputs, targets);
RegressionReport fitted = Metrics.Regress(network, inputs, targets);
Metrics.ClassifySequences(transformerOrRecurrent, sequences, targets);
Metrics.ClassifyEncoderDecoder(encoderDecoder, sources, decoderInputs, targets);
Metrics.ClassifyGraphs(graphNetwork, graphs, targets);
// and RegressSequences, RegressEncoderDecoder, RegressGraphs
```

| Metric | Definition |
|---|---|
| `Accuracy`, `TopKAccuracy` | fraction of samples whose class is the predicted one, or among the k highest scores (ties: the lower class first) |
| `Precision`, `Recall`, `F1` (per class) | TP / (TP + FP), TP / (TP + FN), 2 TP / (2 TP + FP + FN) |
| `Macro…` / `Micro…` / `Weighted…` | unweighted mean over the classes that occur in targets or predictions / pooled counts (equal to the accuracy) / mean weighted by support |
| `RocAuc` | area under the ROC curve, ties counting half; class 1 for two classes, else the macro average one-vs-rest |
| `AveragePrecision` | Σ (Rₙ − Rₙ₋₁) Pₙ over the distinct thresholds (scikit-learn's definition); class 1, or the macro average |
| `LogLoss` | mean −ln p(target class), p clipped to [1e-7, 1 − 1e-7] |
| `MeanAbsoluteError`, `MeanSquaredError`, `RootMeanSquaredError`, `R2` | per output, then the unweighted mean over the outputs (RMSE is the mean of the outputs' RMSEs) |
| `MeanAbsolutePercentageError` | mean of \|error\| / \|target\| as a fraction, skipping zero targets |

Degenerate cases are deterministic: a precision, recall or F1 with a zero denominator is 0; the ROC-AUC of a class
without positives or negatives and the average precision of a class without positives are NaN, and the macro averages
skip them (NaN when nothing is left); the R² of constant targets is 1 when they are predicted exactly and 0 otherwise;
the MAPE of an output with only zero targets is NaN and is left out of the mean.

### Metrics in the training loop

`TrainingOptions.Metrics` names metrics to measure on the validation data after every epoch; they are recorded in
`EpochResult.ValidationMetrics`. `MonitorMetric` makes early stopping and the best network watch a metric instead of the
loss, in its own direction (higher is better except for the log loss and the errors, see `Metrics.HigherIsBetter`).
`MinDelta` and `Patience` apply to it as to the loss, an epoch whose value is NaN does not improve, and it needs
validation data. `TrainingResult.BestMetric` is the best value and `BestLoss` the validation loss of that epoch. Without
these options the loop behaves exactly as before.

```csharp
TrainingResult<IMatrixNetwork> result = NetworkTrainer.Fit(network, inputs, targets, new TrainingOptions
{
    Epochs = 100, BatchSize = 16, ValidationSplit = 0.2f, Patience = 10,
    Metrics = new[] { Metric.MacroF1, Metric.RocAuc, Metric.LogLoss },
    MonitorMetric = Metric.RocAuc,   // keep the network with the highest validation ROC-AUC
    MetricThreshold = 0.5f,          // class 1 from this score, for a single output
    TopK = 5                         // the k of Metric.TopKAccuracy
});

foreach (EpochResult epoch in result.History) Console.WriteLine($"{epoch.Epoch}: AUC {(float)epoch.ValidationMetrics[Metric.RocAuc]}");
Console.WriteLine($"best epoch {result.BestEpoch}: AUC {(float)result.BestMetric}");
```

The same options work with `FitSequences`, `FitEncoderDecoder`, `FitGraphs` and distillation.

## Fine-tuning: freezing layers, LoRA and adapters

### Freezing layers

Every network whose weights are whole tensors lists them in `Tensors` (`IFreezableNetwork`): matrix, convolutional
(including batch normalization, residual blocks, 1-D and 3-D layers), transformer, encoder-decoder, recurrent and
graph neural networks, and mixtures of experts and networks of networks, which list the tensors of their parts. Every
tensor has a name, a length, the layer or block it belongs to and a `Trainable` flag. A frozen tensor keeps its values:
it takes no step, its optimizer state does not change and weight decay leaves it alone. Gradients still pass through it
to the trainable tensors before it, and frozen dense and projection matrices skip computing their own gradients. Gradient clipping
(`BatchOptions.MaxGradientNorm`, `GradientClipping` of recurrent networks) measures only the trainable gradients.

```csharp
using ANN.Net.Abstractions.Interfaces;     // the freezing extension methods

var network = (IMaskedSequenceNetwork)NetworkFactory.BuildTransformer(settings);
foreach (INetworkTensor tensor in network.Tensors)
    Console.WriteLine($"{tensor.Name} {tensor.Length} layer {tensor.Layer} trainable {tensor.Trainable}");

network.FreezeFirst(4);                          // the embedding and blocks 0-3
network.FreezeAllExceptLast(2);                  // only the last two blocks, the final normalization and the head train
network.FreezeAllExcept("head");                 // only the head trains
network.Freeze("blocks.*.attention");            // every attention sub-layer; "*" matches one name segment
network.Unfreeze("blocks.5.feedForward");        // a name selects the tensors it is a prefix of, segment by segment
network.Freeze(0);                               // the tensors of one layer or block
network.UnfreezeAll();
network.Tensors.Single(x => x.Name == "head.biases").Trainable = false;

long trainable = network.TrainableParameterCount();
IReadOnlyList<string> frozen = network.FrozenTensorNames();
```

Names are joined by dots: a transformer has `embedding`, `blocks.i.attentionNorm`,
`blocks.i.attention.(query|key|value|latent|output|rotaryQuery|rotaryKey|positionBias)`, `blocks.i.feedForwardNorm`,
`blocks.i.feedForward.(expansion|contraction|gate|up|down|router|experts.e.…)`, `finalNorm` and `head`, each with
`.weights` and `.biases` or `.gains` and `.offsets`; an encoder-decoder puts `encoder.` and `decoder.` before its parts
and its decoder blocks have `selfAttention`, `crossAttention` and their norms. Matrix, convolutional, recurrent and
graph neural networks number their layers `layers.i` (`layers.i.kernels`, `layers.i.gamma`, `layers.i.main.j…` in
residual blocks, `layers.i.forward.weights` in bidirectional networks), followed by `head` where the head is separate.
Mixtures of experts have `gate.…` and `experts.i.…`, networks of networks `nodes.id.…`. Naming a tensor that does not
exist throws, so a typo does not silently freeze nothing.

A frozen batch normalization layer (both its gamma and beta frozen) computes with its running statistics, as in
evaluation, and stops updating them: fine-tuning on a small data set does not disturb what it learnt. Frozen flags are
saved by `NetworkSerializer` and `ModelSerializer` and come back on loading; with `SaveOptions.OptimizerState` a loaded
network trains on exactly like the original. Freezing works with batch training on several threads (also after the
replicas exist), quantization-aware training (frozen tensors keep their rounded values) and the training loop. The
neuron networks (`Network`, and transformers with `FeedForwardType.NeuronGraph`, whose `Tensors` throws) have no
tensors to freeze; the connections of a free-form graph can be kept fixed one by one with `GraphConnection.Trainable`.

A typical transfer-learning run on an imported model:

```csharp
IConvolutionalNetwork network = OnnxImporter.ToConvolutionalNetwork(OnnxImporter.Load("resnet.onnx"), OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy);
foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.001f;
network.FreezeAllExceptLast(1);                  // only the classifier learns the new classes
network.Training = true;
for (int epoch = 0; epoch < 20; epoch++) network.TrainBatch(images, labels);
```

### LoRA

Low-rank adaptation adds a trainable update to chosen weight matrices: y = W x + (α / r) B A x, with A (inputs x rank)
drawn at random, Kaiming-uniform or Gaussian, and B (rank x outputs) zero, so the adapted network starts out computing
exactly what the base network did. Applying LoRA freezes the whole base network; only A and B train, with the
optimizer type and weight decay of the matrix they adapt and `LearningRate` or the matrix's learning rate. `Dropout`
drops inputs of the adapters only while training.

```csharp
var network = (IMaskedSequenceNetwork)NetworkFactory.BuildTransformer(settings);   // or loaded pre-trained weights
network.ApplyLora(new LoraSettings
{
    Rank = 8, Alpha = 16,                                          // scale α / r
    Targets = LoraTargets.Query | LoraTargets.Value | LoraTargets.FeedForward,
    Dropout = 0.05f, Initialization = LoraInitialization.Kaiming, Seed = 1, LearningRate = 1e-3f
});
network.TrainBatch(sequences, targets);                           // trains A and B only

AdapterSerializer.Save(network, "task.annadapter");               // the adapters alone: a few kilobytes
ModelSerializer.Save(network, "fine-tuned.ann");                  // or the whole network with its adapters

var other = (IMaskedSequenceNetwork)ModelSerializer.LoadSequence("base.ann");
AdapterSerializer.Load(other, "task.annadapter");                 // applies LoRA and fills it in

network.MergeLora();                                              // W += (α / r) B A; then compact or export as usual
ICompactSequenceNetwork compact = NetworkCompactor.CompactSequence(network);
OnnxExporter.Export(network, "fine-tuned.onnx");
```

| Target | Matrices |
|---|---|
| `Query`, `Key`, `Value`, `AttentionOutput` (`Attention` for all four) | the projections of self- and cross-attention. Grouped and multi-query attention adapt their smaller key and value projections; latent attention (MLA) adapts the query projection and the key and value up-projections from the latent, not the down-projection into the latent or the rotary projections |
| `FeedForward` | expansion and contraction, the gate, up and down projections of gated (SwiGLU) networks, and those of every expert of a mixture (not the router). Neuron-graph feed-forward networks are refused |
| `Embedding`, `Head` | the input projection(s) and the output projection |
| `Dense` | the hidden layers of matrix networks and the hidden dense layers of convolutional networks (their last layer is the `Head`) |

Encoder-decoder networks adapt the same parts of the encoder and the decoder. Convolution kernels are not adapted:
freeze the convolutions and train or adapt the dense layers instead. The key-value cache of `BeginDecoding` holds the
adapted keys and values, so decoding with LoRA gives what propagating the whole sequence gives. `RemoveLora()` drops
the adapters without merging. `NetworkCompactor`, `OnnxExporter` and `CompactTransformer` refuse a network with
unmerged adapters, and LoRA cannot be added during quantization-aware training.

### Bottleneck adapters

Houlsby adapters add a small residual network after the attention and/or the feed-forward sub-layer of every
transformer and encoder-decoder block: x + up(f(down(x))), with the up-projection zero, so again the network starts
unchanged. Adding them freezes the rest of the network (but not LoRA adapters, which can be combined with them).

```csharp
network.AddAdapters(new AdapterSettings
{
    BottleneckDimension = 16, ActivationType = ActivationTypes.RELU, AfterAttention = true, AfterFeedForward = true, Seed = 2
});
network.TrainBatch(sequences, targets);
AdapterSerializer.Save(network, "task.annadapter");
network.RemoveAdapters();
```

Bottleneck adapters are named `blocks.i.attentionAdapter.(down|up)…` and `blocks.i.feedForwardAdapter.…`
(`crossAttentionAdapter` in decoder blocks). They are saved with the network or alone like LoRA adapters; compacting and
ONNX export do not support them and throw `NotSupportedException`.

## Knowledge distillation

Knowledge distillation (Hinton et al. 2015) trains a small **student** network to imitate a larger **teacher**. The
teacher's soft outputs say not only which class is right but how alike the others are, so the student learns more from
them than from hard labels, and it can learn from unlabelled data the teacher has labelled.

For a student with an exponential soft-max, with temperature T ≥ 1 and weight α ∈ [0, 1], the loss of a sample is

```
loss = α · T² · KL(softmax(z_t / T) ‖ softmax(z_s / T)) + (1 − α) · CE(y, softmax(z_s))
∂loss/∂z_s = α · T · (softmax(z_s / T) − softmax(z_t / T)) + (1 − α) · (softmax(z_s) − y)
```

where z_t and z_s are the logits of teacher and student and y the label. A sample without a label is distilled with
α = 1. The gradient is put at the student's logits through the network's own backward pass, where its own loss would
put (output − target), so α = 0 trains as `Fit` with the cross entropy: bit for bit for convolutional, transformer and
recurrent networks, up to rounding for neuron and matrix networks (whose own cross entropy goes through the derivative
with respect to the probabilities).

```csharp
// a large teacher, trained on the labelled data
IMatrixNetwork teacher = NetworkFactory.BuildMatrixFFN(teacherSettings, new RecurrentLayerSettings { NeuronsCount = 128, /* ... */ });
NetworkTrainer.Fit(teacher, inputs, labels, new TrainingOptions { Epochs = 50 });

// a small student with the exponential soft-max
studentSettings.OutputApplySoftMax = true;
studentSettings.SoftMaxType = SoftMaxType.Exponential;
IMatrixNetwork student = NetworkFactory.BuildMatrixFFN(studentSettings, new RecurrentLayerSettings { NeuronsCount = 16, /* ... */ });

// the labelled inputs plus unlabelled transfer inputs (null labels)
TrainingResult<IMatrixNetwork> result = NetworkTrainer.Distill(student, teacher, inputs.Concat(transfer).ToList(),
                                                               labels.Concat(new Quad[transfer.Count][]).ToList(), new DistillationOptions
{
    Temperature = 4,               // T, at least 1 (the default 4)
    Alpha = 0.9f,                  // weight of the teacher (the default 0.9); 1 − α is that of the labels
    Training = new TrainingOptions { Epochs = 30, BatchSize = 32, ValidationInputs = validInputs, ValidationTargets = validLabels }
});

// any teacher: an ONNX model, a compact network or a function of the inputs
OnnxModel onnxTeacher = OnnxImporter.Load("teacher.onnx");
NetworkTrainer.Distill(student, onnxTeacher, transfer, null, new DistillationOptions { Alpha = 1 });
NetworkTrainer.Distill(student, x => MyTeacherLogits(x), transfer, null, new DistillationOptions { TeacherOutputs = TeacherOutputType.Logits });

// sequence networks: one distribution per position
NetworkTrainer.DistillSequences(smallTransformer, largeTransformer, sequences, null, options, validationSequences, validationTargets);
```

- **Teachers** are any function of the inputs (`Func<Quad[], Quad[]>`, `Func<Quad[][], Quad[][]>` for sequences),
  an `INetwork` or `ISequenceNetwork` (propagated outside training mode, one input after the other), or an
  `ICompactNetwork` / `ICompactSequenceNetwork` (an `OnnxModel` is one; propagated on several threads). The teacher is
  asked once per training input, before the first epoch, and its outputs are kept for every epoch.
- **Teacher outputs** are probabilities by default (`TeacherOutputs = TeacherOutputType.Probabilities`); their logits are
  taken as ln p, clamped at p = 1e-12, which gives the same tempered distribution p^(1/T) / Σ p^(1/T). Probabilities must
  be non-negative and add up to 1; `TeacherOutputType.Logits` takes logits.
- **Students**: `Distill` takes neuron, matrix and convolutional networks, and graph and KAN networks (which have no
  exponential soft-max, so only without one); `DistillSequences` takes transformers and recurrent networks. A neuron or
  matrix student with a soft-max must use `SoftMaxType.Exponential`; the division by the sum is refused.
- **Without a soft-max** the student is distilled by regression: α · ½‖o_s − o_t‖² + (1 − α) · ½‖o_s − y‖² of the outputs
  (the temperature is not used). A student that normalizes its outputs with `ShouldNormalize` is refused.
- **Training** is that of `Fit` and `FitSequences`: epochs, shuffling, batches on several threads (matrix,
  convolutional, transformer and recurrent students), gradient clipping, schedules, early stopping and the best network.
  The training loss is the mean distillation loss; the training accuracy that of the labelled samples (null without
  any). Validation needs labels and measures the hard loss outside training mode: the cross entropy of the student's
  distribution (half the squared error without a soft-max), with the accuracy.
- **Refused**: a temperature below 1, α outside [0, 1], teacher outputs of another size than the student's (or another
  number of positions than the sequence), non-finite teacher outputs, a teacher that is the student, labels of another
  size, a validation split without labels, and batches for neuron, graph and KAN students. Distilling hidden layers
  (hints) and encoder-decoder or graph neural network students are not supported.

## Data preparation

The `ANN.Net.Data` namespace prepares tabular data:

```csharp
CsvTable table = CsvTable.Load("iris.csv");                     // RFC 4180 quoting; CsvOptions for ';', no header, culture
Quad[][] features = table.Features("species");                  // numeric columns as they are, others one-hot
var (targets, classes) = table.OneHot("species");               // one-hot targets and the encoder to decode them

var scaler = new Standardizer();                                // or new MinMaxScaler(-1, 1)
Quad[][] scaled = scaler.FitTransform(features);                // fit on the training data only in real use

Fold split = DataSplit.TrainTest(scaled.Length, 0.2f, seed: 1, labels: DataSplit.Labels(targets));   // stratified
IReadOnlyList<Quad[]> trainInputs = split.TrainingOf(scaled), testInputs = split.TestOf(scaled);

foreach (Fold fold in DataSplit.KFold(scaled.Length, 5, seed: 1))   // cross-validation
{
    NetworkTrainer.Fit(Build(), fold.TrainingOf(scaled), fold.TrainingOf(targets));
}

string predicted = classes.Decode(network.Propagate(scaler.Transform(sample)));
```

- `Standardizer` maps every column to mean 0 and standard deviation 1 (population deviation; constant columns are
  only centred). `MinMaxScaler` maps every column's training range to [low, high]. Both invert with
  `InverseTransform`, for example to turn predicted values back into the original units.
- `OneHot.Encode`/`Decode` and `CategoryEncoder<T>` (categories in sorted order) encode labels.
- `DataSplit.TrainTest` and `DataSplit.KFold` give index folds; with `labels`, every class is split on its own so the
  parts keep the class shares. The generic `TrainTest(inputs, targets, ...)` splits both lists together.

## Data augmentation

The `ANN.Net.Data.Augmentation` namespace makes new versions of the training samples every epoch. An
`AugmentationPipeline` applies its steps in order, each with its probability, from seeded random numbers. Images,
volumes and signals are flat arrays in the convolutional network's layout (channels × depth × height × width, NCDHW),
described by a `SampleShape`:

```csharp
var augmentation = new AugmentationPipeline(new SampleShape(3, 32, 32))   // channels, height, width
{
    new HorizontalFlip(),                          // probability 0.5
    new RandomCrop(padding: 4, PaddingMode.Reflect),
    new ColorJitter(brightness: 0.2f, contrast: 0.2f, saturation: 0.2f),
    new Cutout(size: 8),
    new Mixup(alpha: 0.2f, probability: 0.5f)      // mixes samples of the batch and their targets
};
augmentation.Seed = 1;

TrainingResult<IConvolutionalNetwork> result = NetworkTrainer.Fit(cnn, images, oneHotTargets, new TrainingOptions
{
    Epochs = 50, BatchSize = 64, Seed = 1, ValidationSplit = 0.1f,
    Augmentation = augmentation                    // every training batch, never the validation data
});

Quad[] augmented = augmentation.Apply(image);      // one sample by hand, from the pipeline's own seeded numbers
```

| Step | What it does | Defaults |
| --- | --- | --- |
| `HorizontalFlip`, `VerticalFlip`, `DepthFlip` | mirror columns (the time axis of a signal), rows, or frames | p = 0.5 |
| `RandomCrop(padding, mode, fill)` | pad height and width, crop the original size at a random place | constant 0, p = 1 |
| `RandomTranslation(maxFraction, mode, fill)` | move by whole pixels, up to the fraction of each side | constant 0, p = 1 |
| `RandomResizedCrop(minScale, maxScale, minRatio, maxRatio)` | crop 8–100 % of the area at ratio 3/4–4/3, resize back bilinearly | p = 1 |
| `RandomRotation90()` | 1–3 quarter turns (half turns for frames that are not square) | p = 0.5 |
| `RandomRotation(maxDegrees, fill)` | rotate about the centre, bilinear sampling | p = 1 |
| `GaussianNoise(standardDeviation)` | add normal noise to every value (also of sequences) | p = 1 |
| `ColorJitter(brightness, contrast, saturation, perChannel)` | scale by factors in [1 − a, 1 + a] | p = 1 |
| `Cutout(size, holes, fill)` | blank boxes of `size` on every axis, cut off at the border | 1 hole of 0, p = 1 |
| `RandomErasing(minScale, maxScale, minRatio, maxRatio, fill)` | blank a box of 2–33 % of the area inside the frame; `fill: null` draws normal values | p = 0.5 |
| `Mixup(alpha)` | blend every sample and its target with a partner, λ ~ Beta(α, α) | α = 0.2, p = 1 |
| `CutMix(alpha)` | paste a partner's box of about 1 − λ of the positions; targets blended by the share kept | α = 1, p = 1 |

`PaddingMode` is `Constant`, `Reflect`, `Replicate` or `Wrap`. A pipeline without a shape treats every sample as a
1-D signal of one channel, so noise, flips along the vector and mixup work on plain feature vectors too.

- **Colour on other data**: brightness multiplies, contrast scales about the mean of all values, and saturation scales
  every channel about the grey value of its position: the luminance 0.299 R + 0.587 G + 0.114 B for three channels,
  the mean of the channels otherwise, and nothing for one channel. `perChannel: true` draws brightness and contrast for
  every channel on its own, about its own mean, which suits spectral bands and sensor channels. No values are clamped.
- **Masks move with images**: with `TargetShape` set (say `new SampleShape(classes, 32, 32)` for segmentation), the
  geometric steps move the targets the same way and cutmix pastes the partner's mask box. Other targets stay in place;
  mixup and cutmix blend them into soft labels, which the soft-max cross entropy takes as they are.
- **Batch steps** (`IBatchAugmentation`) run at their place in the order with one draw per batch; sample steps
  (`ISampleAugmentation`) draw their probability for every sample. With a batch size of 1, mixup and cutmix have no
  partner and leave the sample as it is.
- **Random numbers**: the training loop augments from a generator of its own, seeded by the pipeline's `Seed`, else by
  `TrainingOptions.Seed`, so the shuffling is the same with and without augmentation, and the same seeds give the same
  history. Each epoch draws new versions. Augmentation works with `TrainBatch` on several threads, gradient
  accumulation, schedules and early stopping. Distillation, `FitEncoderDecoder` and `FitGraphs` refuse it rather than
  ignore it.

### Sequences and tokens

`FitSequences` takes sequence steps, which see every training sequence with its targets:

```csharp
var augmentation = new AugmentationPipeline
{
    new GaussianNoise(0.05f),
    new TimeMasking(maxWidth: 5, count: 2),       // SpecAugment: stretches of positions set to 0
    new FeatureMasking(maxWidth: 3),              // the same features set to 0 at every position
    new RandomTimeShift(maxShift: 2),             // rolls the sequence and per-position targets together
    new RandomTimeCrop(length: 32)                // a window of 32 positions, with its targets
};
NetworkTrainer.FitSequences(transformer, sequences, targets, new TrainingOptions { Epochs = 20, BatchSize = 8, Augmentation = augmentation });
```

Noise and masking change the inputs only: the targets stay, which suits denoising and robustness but means a sequence
labeller must still label the masked positions. Shift and crop move targets of one vector per position with their
positions (a target for the whole sequence is kept), so sequence labelling stays aligned. `RandomTimeShift(wrap:
false)` pads with zero vectors whose targets are null, which only recurrent networks accept.

Token ids are augmented before they become vectors, with a `TokenAugmentationPipeline`. A `TokenSequence` carries
per-token labels that move with their tokens, the original position of every token (`Sources`, -1 for inserted ones)
and the tokens chosen by masking:

```csharp
var tokens = new TokenAugmentationPipeline
{
    new TokenMasking(maskToken: maskId, vocabularySize: 30000) { ProtectedTokens = new[] { clsId, sepId } }   // BERT 80/10/10
};
tokens.Seed = 1;

TokenSequence masked = tokens.Apply(ids);
int[] inputs = masked.Tokens.ToArray();
int[] mlmTargets = masked.MaskedTargets(ignore: -1);    // the original token where masked, -1 elsewhere

var eda = new TokenAugmentationPipeline { new TokenDeletion(0.1f), new TokenSwap(1), new TokenInsertion(1, probability: 0.3f) };
TokenSequence noisy = eda.Apply(ids, labels);           // noisy.Labels stay beside their tokens
```

- `TokenMasking(maskToken, vocabularySize, rate = 0.15, maskShare = 0.8, randomShare = 0.1)`: chosen tokens become
  the mask token, a random token, or stay. `SpanMasking(maskToken, rate = 0.15, meanSpanLength = 3, maxSpanLength =
  10)` masks spans of geometric length in place. Both are for masked language models and denoising: train on the
  masked tokens with `MaskedTargets` as targets.
- `TokenDeletion(rate = 0.1)`, `TokenSwap(count = 1)` and `TokenInsertion(count = 1, vocabularySize = null,
  insertedLabel = -1)` (a random vocabulary token, or a copy of one of the sequence's own) change the text itself.
  Labels go with their tokens, so they suit sequence-level targets and labelling; for next-token training augment the
  whole text before cutting windows, so the targets are those of the augmented text.
- `ProtectedTokens` are never masked, deleted or swapped.

## Dropout

Inverted dropout: while a network trains, every value is set to 0 with the dropout rate and the others are scaled by
1 / (1 - rate). Outside training the values pass unchanged, so inference, compact networks and ONNX exports need no
scaling. Networks with dropout implement `ITrainingMode`; set `Training = false` for inference.

```csharp
// convolutional: a layer anywhere, after convolutions or between dense layers
settings.Layers.Add(new DropoutLayerSettings(0.5f));

// matrix network: the values of every hidden layer of these settings (neuron networks reject dropout)
var hidden = new RecurrentLayerSettings { NeuronsCount = 256, LayersCount = 2, Dropout = 0.3f, /* ... */ };
IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(settings, hidden);

// transformer: the attention and feed-forward outputs of every block, before they join the residual stream
ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings { Dropout = 0.1f, /* ... */ });

network.Training = false;                                  // inference
((ITrainingMode)transformer).Training = false;
```

The masks do not come from a shared random generator. Each is computed from the layer's seed, the batch replica, the
number of earlier training propagations and the position of the value. Batches therefore give the same network on any
number of threads. `TrainOutputs` propagates every sample twice; the second pass drops the same values as the first,
so the gradients belong to the outputs the loss saw. The seeds are drawn from the network's `Seed` and saved with the
network. A rate of 0 draws nothing, so networks without dropout keep their weights. Language models evaluate and
generate with dropout off.

## How many parameters fit in memory

Measured bytes per weight (for a 256 M parameter matrix network the measurement matches to two decimals) and what
that means for 32 GB (32 GiB, before the room the operating system and runtime need):

| Network | Bytes per parameter | Parameters in 32 GB |
|---|---|---|
| Neuron network (`BuildFFN`), plain gradient descent | 70 | 0.49 billion |
| Neuron network, Adam | ≈ 133 | 0.26 billion |
| Graph network (`BuildGraph`, NEAT), per connection | ≈ 200 | 0.17 billion |
| Matrix, convolutional or transformer network, plain gradient descent | 4 | 8.6 billion |
| … Momentum, Nesterov or RMSprop (one state value per weight) | 8 | 4.3 billion |
| … Adam, AdaMax or Nadam (two) | 12 | 2.9 billion |
| … AmsGrad (three) | 16 | 2.1 billion |
| Compact, 32-bit | 4 | 8.6 billion |
| Compact, 16-bit | 2 | 17 billion |
| Compact, 8-bit | 1 | 34 billion |
| Compact, 8-bit, 80 % pruned (3 bytes per kept weight) | 0.6 per original weight | 11 billion kept, of a 57 billion network |

One weight matrix (a layer, a convolution, a projection) holds at most about 2.1 billion weights, the length limit
of a .NET array. Training also keeps the activations of the last propagation (small for layered networks, tens of
MB per image for ResNet-18), compacting needs the original and the copy at once, and the JSON files of
`NetworkSerializer` hold an object per weight, so they do not suit networks of billions of weights; compact networks
save in their own binary format.

## Optimizers

Every trainable value is updated by an optimizer of the network's `OptimizerType`: convolutional networks,
transformers and embeddings keep one optimizer per weight array with its state in arrays (4 bytes per value for
`Normal`, 12 for Adam), layered and graph networks one per synapse, shared by a layer for `Normal`. Learning rates start at 0, so set them
before training (`network.Optimizers`):

| `OptimizerTypes` | Update | Typical learning rate |
|---|---|---|
| `Normal` | plain gradient descent | 0.01 – 0.1 |
| `Momentum` | classical momentum (β = 0.9) | 0.01 |
| `Nesterov` | Nesterov momentum, PyTorch form (β = 0.9) | 0.01 |
| `Adam` | Adam (β1 = 0.9, β2 = 0.999, ε = 1e-8) | 0.001 – 0.01 |
| `AdaMax` | Adam with the infinity norm | about twice the Adam rate |
| `Nadam` | Adam with Nesterov momentum (Dozat; constant momentum, without the momentum schedule PyTorch and Keras add by default) | 0.001 – 0.01 |
| `AmsGrad` | Adam with the largest squared average so far, bias-corrected as in PyTorch | 0.001 – 0.01 |
| `RMSprop` | moving average of squared gradients (ρ = 0.9) | 0.001 – 0.005 |
| `AdamW` | Adam with decoupled weight decay 0.01 (Loshchilov and Hutter), as `torch.optim.AdamW` | 0.001 – 0.01 |
| `Adagrad` | divides by the root of the sum of all squared gradients, as `torch.optim.Adagrad` (ε = 1e-10, no rate decay) | 0.01 – 0.1 |
| `Adadelta` | ratio of the root mean squares of the steps and of the gradients, as `torch.optim.Adadelta` (ρ = 0.9, ε = 1e-6) | 1 (as in the paper) |
| `Lion` | sign of an interpolation of momentum and gradient (Chen et al.; β1 = 0.9, β2 = 0.99), every step the size of the rate | 3 – 10 × smaller than AdamW |
| `Lamb` | Adam step (ε = 1e-6) plus weight decay × value, scaled per tensor by the trust ratio ‖values‖ / ‖step‖ (You et al.) | 0.001 – 0.01 |

Every optimizer has a `WeightDecay` (0 by default; 0.01 for AdamW). Each step first shrinks the values by learning
rate × weight decay of themselves, then applies the update, so the decay does not pass through the moving averages of
Adam-like optimizers (for Lion this is the decay of its paper). It applies to every value the optimizer updates, biases
included. It is saved with the network, and matrix networks train bit-identically to neuron networks with it. LAMB is
the exception: as in its paper the decay is added to the Adam step and goes through the trust ratio with it.

```csharp
foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.WeightDecay = 1e-4f;
```

LAMB's trust ratio is that of every weight array of matrix, convolutional, recurrent, graph neural and transformer
networks (a weight matrix, a bias vector, a normalization gain, an embedding row); a step given in pieces, as matrix
layers give it row by row, is applied once the whole array is known. An array of one value, and the optimizers of one
synapse each of layered and graph networks, take the trust ratio 1, since the ratio of a single value would only let it
shrink or grow and never change its sign: there LAMB is Adam with the weight decay added to the step. Convert a layered
network with `NetworkFactory.ToMatrix` to train it with layer-wise LAMB. Because LAMB moves every array by about the
learning rate times its norm, it usually takes a smaller rate than Adam on small networks, and some weight decay.

The tests compare every optimizer, and the array optimizers, with the weights PyTorch's own optimizers produce, and train a layered network, a graph network, a
1-D convolutional layered network, a convolutional network and a transformer with each of them. AdamW is checked
against the published rule of `torch.optim.AdamW` (the decay, then Adam) but not yet against weights from PyTorch
itself; so are Adagrad and Adadelta against the published rules of `torch.optim.Adagrad` and `torch.optim.Adadelta`,
and Lion and LAMB, which PyTorch does not ship, against their papers, each also against steps computed by hand.
Every optimizer resumes bit for bit from a checkpoint of neuron, matrix and convolutional networks; the four new ones
and Lookahead also of transformers, recurrent networks and word2vec.

### Lookahead

Lookahead (Zhang, Lucas, Hinton and Ba) works on top of every optimizer type. The optimizer moves the weights as usual
("fast" weights); Lookahead also keeps "slow" weights, and after every `LookaheadSteps` steps the slow weights move
`LookaheadAlpha` of the way to the fast ones, and the fast weights start again from there:

```csharp
foreach (LearningRateOptimizer optimizer in network.Optimizers)
{
    optimizer.LookaheadSteps = 5;      // k: 0 (the default) turns it off; 5 to 10 in the paper
    optimizer.LookaheadAlpha = 0.5f;   // α in (0, 1], 0.5 by default
}
```

The base optimizer keeps its own state (moving averages, step counts) across the synchronizations, as in the paper.
The slow weights are the weights at the start of every cycle, so Lookahead needs no initialization and can be turned
on during training. While it is on, array optimizers keep four more bytes per weight, and the optimizer of a single
synapse a small object. The settings are saved by `NetworkSerializer` and `ModelSerializer`, and a checkpoint saved in
the middle of a cycle (`SaveOptions.OptimizerState`) holds the slow weights and the position in the cycle, so training
resumes bit for bit. Layered and graph networks with plain gradient descent share
one `Normal` optimizer per layer, which has no room for a slow weight per synapse and refuses Lookahead
(`NotSupportedException`); every other optimizer type, and plain gradient descent in matrix, convolutional, transformer,
recurrent and graph neural networks, take it.

### Weight initialization

`InitializationType` of the layer settings (`WeightInitType`):

| `WeightInitType` | Initial weights | For |
|---|---|---|
| `Xavier` (default) | Glorot uniform, U(±√(6 / (fan-in + fan-out))) | sigmoid, tanh |
| `He` | Kaiming uniform, U(±√(6 / fan-in)), variance 2 / fan-in | ReLU and its variants |
| `Random` | uniform in [-1, 1] | |

He initialization works in layered, matrix, convolutional, recurrent and transformer networks; matrix networks draw the same
He weights as the neuron network of the same seed.

## Loss functions

Neuron, matrix, graph and nested networks train on the loss of their `LossType`: `Backpropagate` sends the
gradient of that loss back through the network and returns the loss. `Errors` holds that gradient, which is
predicted - target for `Squared`. With `OutputApplySoftMax` the gradient goes through the soft-max: the division of
the outputs by their sum, or the exponential soft-max (see below). Convolutional, transformer, recurrent, Word2Vec and
fastText networks have their own losses: cross entropy for
soft-max outputs, otherwise half the squared error.

With e = predicted - target for each of the n outputs:

| `LossFunctionTypes` | Loss of one sample | For |
|---|---|---|
| `Squared` (default) | Σ e² / 2 | regression; its gradient is e |
| `MeanSquared` | mean of e² | regression |
| `Absolute` | mean of \|e\| | regression that ignores outliers (learns the median) |
| `Huber` | mean of e² / 2 for \|e\| ≤ δ, δ(\|e\| - δ/2) beyond | regression with outliers |
| `SmoothL1` | `Huber` / β (β = `Delta`) | the same, as in object detection |
| `PseudoHuber` | mean of δ²(√(1 + (e/δ)²) - 1) | a smooth `Huber` |
| `LogCosh` | mean of ln cosh e | a smooth `Huber` with δ = 1 |
| `MeanSquaredLogarithmic` | mean of (ln(1 + p) - ln(1 + t))² | positive targets of very different sizes |
| `MeanAbsolutePercentage` | 100 · mean of \|e\| / \|t\| | errors relative to the target |
| `Poisson` | mean of p - t ln p | counts and rates |
| `CrossEntropy` | Σ -t ln p | probability outputs (soft-max), one-hot targets |
| `BinaryCrossEntropy` | mean of -(t ln p + (1 - t) ln(1 - p)) | independent probabilities (sigmoid outputs) |
| `KullbackLeibler` | Σ t ln(t / p) | matching a target distribution |
| `Focal` | mean of -(α t (1 - p)^γ ln p + (1 - α)(1 - t) p^γ ln(1 - p)) | rare positives |
| `Hinge` | mean of max(0, 1 - t p) | targets -1 and 1 |
| `SquaredHinge` | mean of max(0, 1 - t p)² | targets -1 and 1 |
| `SoftMargin` | mean of ln(1 + exp(-t p)) | targets -1 and 1 |
| `CosineDistance` | 1 - cos(p, t) | only the direction of the output vector counts |
| `GaussianNegativeLogLikelihood` | mean of (ln v + (t - μ)² / v) / 2, v clamped to ≥ 1e-6 | predicting a mean μ and its variance v: the first half of the outputs are the means, the second half the variances (keep them positive, e.g. sigmoid outputs); the second half of the targets is ignored |
| `CategoricalFocal` | Σ -(1 - p)^γ t ln p | `CrossEntropy` in which well classified outputs count less (γ = `FocalGamma`) |
| `Difference` | Σ e, not a loss | shows whether the outputs are too high or too low; trains like `Squared` |

```csharp
var settings = new NetworkSettings
{
    LossType = LossFunctionTypes.Huber,
    LossOptions = new LossOptions { Delta = 0.5f },   // δ (β of SmoothL1); FocalGamma = 2 and FocalAlpha = 0.25 for the focal losses
    ...
};

ILossFunction mae = NetworkFactory.BuildLossFunction(LossFunctionTypes.Absolute);   // to measure without training
```

The loss options are saved with the network. Logarithms and divisions are clamped, so predictions of exactly 0 or 1
give finite losses and gradients. The tests compare every loss with its formula, every gradient with finite
differences, and the weight gradients of whole networks, with and without the soft-max. They also check that the
loss decides what is learned: on the targets 0, 0 and 9, a network trained with `Squared` settles at their mean 3 and
one trained with `Absolute` at their median 0.

### Losses of whole batches: ranking, embeddings and reinforcement learning

Some losses compare the outputs of several samples, so they cannot be computed one sample at a time. They train any
vector network (matrix, neuron, graph, convolutional or nested) through `IVectorNetwork.TrainOutputs`, which
propagates every input, asks the loss for the gradient with respect to every output, and moves the weights by the
gradient of the whole loss. Matrix and convolutional networks compute every sample with the weights before the step,
on all processors, and update every weight once; the result does not depend on the number of threads, as with
`TrainBatch`. The other networks apply the samples one after the other. Every `Train` returns the loss before the
step, and every loss also has `CalculateLoss` and `CalculateGradient` to measure without training.

| Class | Loss of a batch of N | For |
|---|---|---|
| `PairwiseRankingLoss(RankingLossTypes.MarginRanking, δ)` | Σᵢⱼ max(0, s(ŷᵢ - ŷⱼ) + δ) / N² | ordering samples by relevance: a network with one output, the score |
| `PairwiseRankingLoss(RankingLossTypes.SoftPairwiseHinge, δ)` | Σᵢⱼ ln(1 + exp(s(ŷᵢ - ŷⱼ) + δ)) / N² | the same, smooth |
| `PairwiseRankingLoss(RankingLossTypes.PairwiseLogistic)` | Σᵢⱼ ln(1 + exp(s(ŷᵢ - ŷⱼ))) / N² | the same, without a margin |
| `EmbeddingPairLoss(EmbeddingLossTypes.CosineEmbedding, α)` | mean of 1 - cos(x₁, x₂) for y = 1, max(0, cos(x₁, x₂) - α) for y = -1 | siamese networks: pairs that should point alike or not |
| `EmbeddingPairLoss(EmbeddingLossTypes.HingeEmbedding, δ)` | mean of d for y = 1, max(0, δ - d) for y = -1, d = Σ(x₁ - x₂)² | siamese networks: pairs that should be close or apart |
| `TripletMarginLoss(δ)` | mean of max(d(a, p) - d(a, n) + δ, 0), d squared distance | an anchor closer to a positive than to a negative example |
| `QValueLoss(γ)` | mean of (Q(s, a) - (r + γ max Q(s', a')))² | Q-learning: one output per action |
| `PolicyGradientLoss()` | -mean of Q · ln π(a \| s) | policy gradients (REINFORCE): soft-max outputs, one per action |

For the ranking losses s = 1 - 2·[yᵢ > yⱼ] is -1 when sample i is more relevant than sample j. As in the formula, all N²
ordered pairs count, including a sample with itself and pairs of equal relevance: they add a constant and keep equal
relevances within the margin of each other, so the smallest loss is not 0.

```csharp
IMatrixNetwork scorer = NetworkFactory.BuildMatrixFFN(settings);          // one output: the score
var ranking = new PairwiseRankingLoss(RankingLossTypes.PairwiseLogistic);
Quad loss = ranking.Train(scorer, inputs, relevances);

var siamese = new TripletMarginLoss(margin: 1);
siamese.Train(embedder, anchors, positives, negatives);

var q = new QValueLoss(discount: 0.9f);                                   // targets from a target network, or from the network itself
q.Train(qNetwork, transitions, targetNetwork);                            // Transition: State, Action, Reward, NextState (null at the end)

new PolicyGradientLoss().Train(policy, states, actions, advantages);

// any other loss of a whole batch: write the gradient of every sample's outputs and return the loss
network.TrainOutputs(inputs, (outputs, gradients) => { ...; return loss; });
```

The tests check every formula and gradient against finite differences, that `TrainOutputs` moves every weight by the
gradient of the batch loss, that it trains a convolutional network exactly like `TrainBatch` (batch normalization
included) and does not depend on the number of threads. They also check that every loss teaches what it should:
the ranking losses order 95% of pairs right, the triplet and pair losses separate three clusters, Q-learning finds the
values γ^(3 - s) of a corridor, a policy picks the paying action of each situation with probability above 0.9, and
the Gaussian negative log likelihood learns both the mean and the variance of noisy targets.

Replay buffers, deep Q-learning, actor-critic, PPO, GRPO and GSPO are described under
[Reinforcement learning](#reinforcement-learning).

## Reinforcement learning

`ANN.Net.Reinforcement` trains agents with value-based and policy-gradient methods on top of the vector networks and
language models of the library: environments and rollouts, replay buffers and deep Q-learning, actor-critic, PPO, and
GRPO and GSPO for language models. Everything takes a seed, so the same run gives the same agent.

### Environments and rollouts

An environment is `IEnvironment<TAction>`: `Reset()` returns the first observation and `Step(action)` an
`EnvironmentStep` with the next observation, the reward and two flags. `Terminated` means the episode reached an end
state, worth nothing afterwards; `Truncated` means it was cut off (for example by `TimeLimit<TAction>`) and could have
gone on, so returns and advantages bootstrap with the value of the last observation. Actions are `int` for a choice
among a fixed set and `Quad[]` for continuous actions.

```csharp
sealed class Corridor : IEnvironment<int>
{
    int cell;
    public Quad[] Reset() { cell = 0; return OneHot(cell); }
    public EnvironmentStep Step(int action)
    {
        cell = action == 1 ? cell + 1 : Math.Max(0, cell - 1);
        return new EnvironmentStep(OneHot(cell), cell == 4 ? 1 : 0, terminated: cell == 4);
    }
}

var environment = new TimeLimit<int>(new Corridor(), maxSteps: 20);           // truncates long episodes
var policy = new CategoricalPolicy(actorNetwork, PolicyOutputs.Logits);       // or a soft-max network: PolicyOutputs.Probabilities
var collector = new RolloutCollector<int>(environment, policy, critic, seed: 1);
Rollout<int> rollout = collector.Collect(256);                                 // continues the episode across calls
AdvantageEstimate gae = rollout.Advantages(critic, discount: 0.99f, lambda: 0.95f);
```

`Returns.Discounted` and `Returns.GeneralizedAdvantages` compute discounted returns and GAE(λ) over steps of several
episodes from rewards, values, next values and the two flags: a terminated step counts nothing after it, a truncated
step and the last step of the rollout bootstrap with V(s'). The policies are `VectorPolicy<TAction>`s:
`CategoricalPolicy` (one output per action, probabilities or logits) and `GaussianPolicy` (the outputs are the means
of a normal distribution per action dimension, with a learned log standard deviation that does not depend on the
state). They give log-probabilities, entropies and their gradients with respect to the network outputs.

### Replay buffers and deep Q-learning

`ReplayBuffer<T>` is a ring buffer of a fixed capacity with seeded uniform sampling. `PrioritizedReplayBuffer<T>`
draws item i with probability p_i^α / Σ p^α from a sum tree (`SumTree`), with p = |δ| + ε from the last TD error and
the largest priority so far for new items; it returns importance-sampling weights (N P(i))^-β, divided by the largest
of the batch, with β growing linearly to 1 over `betaSteps` batches. `NStepTransitions` turns steps into n-step
`Transition`s (reward r_t + γ r_t+1 + … + γ^(n-1) r_t+n-1, `Steps` = n, the state n steps later), flushing the waiting
steps at the end of an episode; `QValueLoss` and `DeepQLearning` discount their targets by γ^n.

`DeepQLearning` trains a Q-network on transitions with an optional target network that follows it by hard copies
every `TargetUpdateInterval` steps or by Polyak averaging with `TargetUpdateRate` τ (`NetworkParameters.Copy` and
`Blend` do this for matrix, convolutional, transformer, recurrent and graph neural networks). Options: Double DQN, the
Huber loss (`HuberDelta`, 0 for the squared error), importance weights, and `BatchOptions` for threads and gradient
clipping. Every step returns the loss and the TD errors, which `Train(buffer, batchSize)` writes back as priorities.

```csharp
var dqn = new DeepQLearning(qNetwork, targetNetwork, new DeepQLearningOptions
{
    Discount = 0.9f, DoubleQ = true, HuberDelta = 1, TargetUpdateRate = 0.05f
});
var buffer = new PrioritizedReplayBuffer<Transition>(capacity: 10_000, alpha: 0.6f, beta: 0.4f, betaSteps: 10_000, seed: 1);
var nStep = new NStepTransitions(steps: 3, discount: 0.9f);
var epsilon = new ExplorationSchedule(start: 1, end: 0.05f, decay: 5_000);    // or DecayType.Exponential with a rate per step
var random = new Random(1);

Quad[] state = environment.Reset();
for (long step = 0; step < 20_000; step++)
{
    int action = dqn.Act(state, epsilon.Epsilon(step), random);                 // ε-greedy
    EnvironmentStep result = environment.Step(action);
    foreach (Transition t in nStep.Add(state, action, result.Reward, result.Observation, result.Terminated, result.Truncated))
        buffer.Add(t);
    state = result.Done ? environment.Reset() : result.Observation;
    if (buffer.Count >= 64) dqn.Train(buffer, batchSize: 64);                  // samples, trains with the weights, updates priorities
}
```

With a uniform `ReplayBuffer<Transition>`, call `dqn.Train(buffer.Sample(64))`; `QLearningStep.Errors` holds the TD
errors either way.

### Actor-critic and PPO

Both keep the actor (a `VectorPolicy<TAction>`) and the critic (a vector network with one output) as separate
networks: the vector networks have one output vector and one backward pass, so a shared trunk with two heads is not
supported. Advantages are GAE(λ); `BatchOptions.MaxGradientNorm` clips the gradients of both networks.

`ActorCritic<TAction>` (A2C) takes one step of each network per rollout: the actor on -mean(A ln π) - c_H mean(H),
the critic on c_V mean((V - R)²). `ProximalPolicyOptimization<TAction>` reuses the rollout for `Epochs` passes over
shuffled minibatches on the clipped surrogate -min(r A, clip(r, 1 - ε, 1 + ε) A), r = π_θ/π_old, with optional value
clipping (`ValueClipRange`) and early stopping when the approximate KL(π_old ‖ π_θ) of a minibatch, measured before
its step, exceeds `TargetKullbackLeibler`. Both return `PolicyUpdateStatistics`: policy loss, value loss, entropy,
approximate KL, clip fraction, epochs and minibatches.

| Option | A2C | PPO |
|---|---|---|
| `Discount` γ, `Lambda` λ | 0.99, 0.95 | 0.99, 0.95 |
| `ValueCoefficient` c_V, `EntropyCoefficient` c_H | 0.5, 0 | 0.5, 0 |
| `NormalizeAdvantages` (over the rollout) | false | true |
| `ClipRange` ε, `Epochs`, `MinibatchSize` | — | 0.2, 4, 64 |
| `ValueClipRange`, `TargetKullbackLeibler` | — | 0 (off), 0 (off) |

```csharp
var actor = new GaussianPolicy(meanNetwork, initialLogStandardDeviation: 0, logStandardDeviationLearningRate: 0.01f);
var ppo = new ProximalPolicyOptimization<Quad[]>(actor, critic, new ProximalPolicyOptions { MinibatchSize = 32, Seed = 3 });
var collector = new RolloutCollector<Quad[]>(environment, actor, critic, seed: 4);
for (int update = 0; update < 100; update++)
{
    PolicyUpdateStatistics statistics = ppo.Update(collector.Collect(2048));
}
Quad[] action = actor.Greedy(state);                                           // the mean, once trained
```

`PolicyObjectives` has the per-sample terms with their derivatives (clipped surrogate, k3 KL estimate, clipped value
loss), and `PolicyLoss`/`ValueLoss` of the trainers give the batch losses with their gradients.

### GRPO and GSPO for language models

Group relative policy optimization (GRPO, DeepSeekMath 2024) trains a sequence policy without a critic: for every
prompt the current policy π_old draws a group of G completions, a reward function scores them, and every completion
gets the advantage A_i = (r_i - mean(r)) / (std(r) + ε) of its group, shared by all its tokens. Every token has the
loss -min(r A_i, clip(r, 1 - ε, 1 + ε_high) A_i) + β D, with r = π_θ/π_old of the token and
D = π_ref/π_θ - ln(π_ref/π_θ) - 1 the k3 estimate of the KL divergence from a frozen reference policy (β = 0 needs
no reference). `GroupLossNormalization.SequenceMean` averages the token losses per completion and then over the
completions, as in the paper; `TokenMean` averages over all tokens of the minibatch, as in DAPO, so long completions
weigh more. Group sequence policy optimization (GSPO, 2025) uses one ratio per completion,
s_i = (π_θ(y_i | x) / π_old(y_i | x))^(1/|y_i|) = exp(mean of the token log-ratios), clipped at the sequence level;
its gradient is s_i A_i (1/|y_i|) Σ_t ∇ ln π_θ(y_i,t) where not clipped. The sequence ratio stays close to 1, so its
clip range is far smaller than PPO's. GSPO-token has the same value and gradient while all tokens of a completion share
the advantage, so it is not a separate option.

Every step samples the groups, then runs `Iterations` passes over them, one step per minibatch of `MinibatchSize`
completions (0: the whole batch); the first step starts at π_θ = π_old, where nothing is clipped and both methods take
the advantage-weighted policy gradient. Transformers and recurrent networks compute the gradients of all completions of
a minibatch with the weights before the step and update once.

| Option | GRPO | GSPO |
|---|---|---|
| `GroupSize` G, `MaxCompletionLength` | 8, 16 | 8, 16 |
| `Iterations` μ, `MinibatchSize` | 1, 0 (whole batch) | 1, 0 |
| clip range | `ClipRange` 0.2 (`ClipRangeHigh` = ε unless set) | `ClipRangeLow` 3e-4, `ClipRangeHigh` 4e-4 |
| `KullbackLeiblerCoefficient` β | 0.04 | 0 |
| `AdvantageEpsilon`, `ScaleAdvantages` (false: r - mean, as Dr. GRPO) | 1e-4, true | 1e-4, true |

```csharp
ILanguageModel model = NetworkFactory.BuildLanguageModel(settings, tokenizer, transformer);
var policy = new LanguageModelPolicy(model);                     // begin token, prompt, completion; stops at the end token
var reference = new LanguageModelPolicy(frozenCopy);             // e.g. loaded from a saved copy of the model
Quad Reward(int[] prompt, int[] completion) => (Quad)(completion.Count(t => t == target) / 16.0);

var grpo = new GroupRelativePolicyOptimization(policy, Reward,
    new GroupRelativePolicyOptions { GroupSize = 8, MaxCompletionLength = 16, Iterations = 2, MinibatchSize = 16, Seed = 1 }, reference);
GroupStepStatistics statistics = grpo.Step(prompts);             // mean reward, loss, clip fraction, KL, completion length

var gspo = new GroupSequencePolicyOptimization(policy, Reward, new GroupSequencePolicyOptions { Seed = 1 });
gspo.Step(prompts);
```

`LanguageModelPolicy` samples at temperature 1 without top-k or top-p, so the recorded log-probabilities are those of
the policy; the begin token, the prompt and the completion must fit into the context. The completion passed to the
reward ends with the stop token when one was drawn. Like `ILanguageModel.Train`, only the sequence network learns, not
the token embeddings. Any other policy implements `ISequencePolicy` (sample, log-probabilities, train on a loss of
them); `VectorSequencePolicy` builds one from a `CategoricalPolicy` and an encoder of the tokens so far.

The tests check the replay buffers (wrap-around, seeded sampling, sum-tree prefix sums, sampling in proportion to the
priorities, importance weights, β annealing), n-step transitions, returns and GAE with truncation by hand, the
gradients of every loss against finite differences (also in the clipped regions, where they vanish, and through a
small network to its inputs), the group advantages, the k3 estimate, and that GRPO and GSPO take the advantage-weighted
policy gradient at π_θ = π_old. They also learn: DQN with prioritized n-step replay and Double DQN, and with uniform
replay and hard target updates, solves a corridor; A2C and PPO find the paying action of every situation of a bandit;
PPO walks a corridor with truncated episodes and learns a continuous action; GRPO and GSPO raise the share of a target
token in the completions of a small transformer language model from 4% to over 90% within 25 steps.

## Activation functions

Every neuron, matrix layer, graph node, convolution and feed-forward block applies the activation of its
`ActivationTypes` to its weighted sum. All of them can be saved, compacted and exported to ONNX:

| `ActivationTypes` | f(x) |
|---|---|
| `Identity` | x |
| `Sigmoid`, `SoftStep` | 1 / (1 + e^-x) (two names of the same function) |
| `SoftPlus` | ln(1 + e^x) |
| `HardSigmoid` | max(0, min(1, x / 6 + 1/2)) |
| `HyperbolicTangens` | tanh x |
| `ArcusTangens` | atan x |
| `RELU` | max(0, x) |
| `LeakyRELU` | x, 0.01 x below 0 |
| `ParametricRELU` | x, 0.25 x below 0; the slope is fixed, not learned |
| `BinaryStep`, `BinaryRELU` | 0 below 0, 1 from 0 on; the derivative is taken as 0 everywhere |
| `Gaussian` | e^(-x²) |
| `Sinusoid` | sin x |
| `SoftSign` | x / (1 + \|x\|) |
| `SQNL` | square nonlinearity, -1 to 1 |
| `ISRU` | x / √(1 + x²) |
| `GELU` | tanh approximation of x Φ(x) |
| `SWISH` | x · sigmoid(x) |
| `TanHShrink` | x - tanh x |
| `SoftShrink` | x - 0.5 above 0.5, x + 0.5 below -0.5, 0 between |
| `HardShrink` | x outside [-0.5, 0.5], 0 inside |
| `CubicBSpline` | cubic B-spline bump: (4 - 6x² + 3\|x\|³) / 6 below 1, (2 - \|x\|)³ / 6 from 1 to 2, 0 beyond; the basis of Kolmogorov-Arnold networks |

Two values are not functions of one neuron's sum and are rejected with a `NotSupportedException` when a network is
built: `SoftMax` depends on every output of the layer, so set `OutputApplySoftMax = true` instead, and `BReLU` flips every second neuron of a layer, so it depends on the neuron's position. The
tests check that every value is either built or rejected, compare every derivative with finite differences, and run
each activation through a matrix network, its saved copy, its compact form and its ONNX export.

### Soft-max outputs

`OutputApplySoftMax = true` turns the output layer's weighted sums z into a distribution in one of two ways, chosen
with `SoftMaxType` on `NetworkSettings`:

- `SoftMaxType.DivideBySum` (default, as before): zᵢ / Σ zⱼ. The outputs are not activated, so they form a
  distribution only while every sum is positive.
- `SoftMaxType.Exponential`: exp(zᵢ) / Σ exp(zⱼ), as other libraries compute it. With `LossFunctionTypes.CrossEntropy`
  the gradient of the weighted sums is the output minus the target.

```csharp
settings.OutputApplySoftMax = true;
settings.SoftMaxType = SoftMaxType.Exponential;
settings.LossType = LossFunctionTypes.CrossEntropy;
IMatrixNetwork classifier = NetworkFactory.BuildMatrixFFN(settings, hidden);
```

Neuron and matrix networks compute it the same way. It is saved, compacted and exported to ONNX as `Softmax`, and
ONNX classifiers that end in `Softmax` import as trainable matrix networks. Spiking conversion supports only the
division by the sum.

## Convolutional networks

`NetworkFactory.BuildConvolutional` builds a convolutional network from convolution, pooling, transposed convolution
and dense layers, followed by a dense output layer (or none, see the decoders below). An image goes in as a flat array of channels × height × width values in channel,
row, column order (as in NCHW).

```csharp
IConvolutionalNetwork cnn = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 1,
    InputHeight = 28,
    InputWidth = 28,
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 8, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.RELU },
        new PoolingLayerSettings { Type = PoolingType.Max, Size = 2 },
        new ConvolutionLayerSettings { Filters = 16, KernelSize = 3, Stride = 1 },
        new PoolingLayerSettings { Size = 2 },
        new DenseLayerSettings { NeuronsCount = 32, ActivationType = ActivationTypes.RELU }
    },
    OutputDimension = 10,
    OutputApplySoftMax = true,           // trained with cross entropy; otherwise the squared error is used
    OptimizerType = OptimizerTypes.Adam
});

foreach (LearningRateOptimizer optimizer in cnn.Optimizers)
{
    optimizer.LearningRate = 0.001f;
}

Quad[] probabilities = cnn.Propagate(image);       // 784 values
Quad loss = cnn.Backpropagate(oneHotTarget);       // trains on that image
```

- **Convolution layers** take a number of filters, a kernel size (`KernelSize`, or `KernelHeight` and `KernelWidth`),
  a stride, zero padding (smaller than the kernel) and an activation. `Dilation` spreads the kernel (dilated or
  atrous convolution: a 3 × 3 kernel with dilation 2 covers 5 × 5 values), and `Groups` splits the channels and
  filters into groups that only see each other (grouped convolution; as many groups as input channels make a depthwise
  convolution, which with a 1 × 1 convolution after it is MobileNet's depthwise separable convolution).
- **Pooling layers** take the max or the average over `Size` × `Size` windows, with a stride that defaults to `Size`.
- **Upsampling layers** (`UpsamplingLayerSettings`) enlarge every channel by whole factors per axis, by repeating
  values (`Nearest`) or by bilinear interpolation (`Bilinear`, as PyTorch with `align_corners=False`). They have no
  weights; with a convolution after them they enlarge images in U-Nets and decoders without the checkerboard
  patterns of transposed convolutions.
- **1-D layers** (`Convolution1DLayerSettings`, `Pooling1DLayerSettings`) work on inputs one row high, for time series
  and token sequences: the features are the channels and the steps the columns (`InputHeight = 1`). They take the
  same options along the steps, dilation and groups included, and `GlobalAveragePoolingLayerSettings` averages over all
  steps.
- **Dense layers** flatten their input and may only be followed by other dense layers, unless a **reshape layer**
  (`ReshapeLayerSettings(channels, height, width)`) turns their values into an image again.
- **Transposed convolution layers** enlarge an image (see below).
- **Batch normalization layers** normalize every channel and apply an activation. While `cnn.Training` is true
  (the default) they use the statistics of the current image and update running averages; set it to false for
  inference, which then uses the running averages, as an ONNX export does.
- **Residual blocks** are the basic blocks of ResNet-18/34: two 3×3 convolutions with batch normalization, added to
  the input (through a 1×1 convolution when the stride or the channels change). `SqueezeExcitationReduction` adds a
  squeeze-and-excitation layer before the sum (SE-ResNet); `ResidualBlock3DSettings` is the same block on volumes.
- **Group, instance and layer normalization**, **squeeze-and-excitation**, **self-attention** and **CBAM** layers
  are described [below](#normalization-squeeze-and-excitation-and-attention).
- **Global average pooling** averages every channel; convolutions can be built without bias (`UseBias = false`)
  and pooling can be padded (`Padding`).

ResNet-18, as in torchvision, with exactly its 11,689,512 parameters:

```csharp
var resNet18 = new ConvolutionalNetworkSettings
{
    InputChannels = 3, InputHeight = 224, InputWidth = 224, OutputDimension = 1000, OutputApplySoftMax = true,
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 7, Stride = 2, Padding = 3, UseBias = false, ActivationType = ActivationTypes.Identity },
        new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
        new PoolingLayerSettings { Type = PoolingType.Max, Size = 3, Stride = 2, Padding = 1 },
        new ResidualBlockSettings { Filters = 64 },  new ResidualBlockSettings { Filters = 64 },
        new ResidualBlockSettings { Filters = 128, Stride = 2 }, new ResidualBlockSettings { Filters = 128 },
        new ResidualBlockSettings { Filters = 256, Stride = 2 }, new ResidualBlockSettings { Filters = 256 },
        new ResidualBlockSettings { Filters = 512, Stride = 2 }, new ResidualBlockSettings { Filters = 512 },
        new GlobalAveragePoolingLayerSettings()
    }
};
```

Networks are trained one image at a time, so batch normalization sees a batch of one: it normalizes over the
positions of each channel. A full-size ResNet-18 forward pass takes several seconds on a CPU; the implementation
favours clarity over speed.

`Seed` (on `ConvolutionalNetworkSettings`, `TransformerSettings` and `NetworkSettings`) makes the initial weights
reproducible.

Every weight and bias array has an optimizer of `OptimizerType`, as in the transformer. Convolutional networks can be
saved and loaded like the other networks (`Save`, `ANNetwork.Load`, `NetworkSerializer`) and exported to ONNX
(`OnnxExporter`), where they become `Conv`, `ConvTranspose`, `MaxPool` / `AveragePool`, `Reshape`, `Flatten`,
`MatMul` and `Softmax` operators. Volumes, for video and 3-D scans, are covered in
[3-D convolutions](#3-d-convolutions-video-and-volumes).

### Normalization, squeeze-and-excitation and attention

These layers keep the shape of their input and work on 1-D, 2-D and 3-D feature maps alike. None of them uses
statistics of other samples, so they compute the same while training and in inference, and with a batch of one.

```csharp
IConvolutionalNetwork net = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 3, InputHeight = 32, InputWidth = 32, OutputDimension = 10, OutputApplySoftMax = true,
    OptimizerType = OptimizerTypes.Adam,
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity },
        new GroupNormalizationLayerSettings { Groups = 32, ActivationType = ActivationTypes.SWISH },
        new ResidualBlockSettings { Filters = 64, SqueezeExcitationReduction = 16 },      // SE-ResNet block
        new SqueezeExcitationLayerSettings { Reduction = 16 },
        new SelfAttentionLayerSettings { Heads = 4, NormalizationGroups = 32 },          // diffusion U-Net attention block
        new ConvolutionLayerSettings { Filters = 128, KernelSize = 3, Stride = 2, Padding = 1, ActivationType = ActivationTypes.Identity },
        new LayerNormalizationLayerSettings { Epsilon = 1e-6f },                         // ConvNeXt: over the channels
        new InstanceNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
        new ConvolutionalBlockAttentionLayerSettings { Reduction = 16, KernelSize = 7 }, // CBAM
        new GlobalAveragePoolingLayerSettings()
    }
});
```

- **`GroupNormalizationLayerSettings`** (`Groups`, `Epsilon`, `ActivationType`): the channels are split into
  `Groups` groups of neighbouring channels; every group of a sample is normalized over its channels and all their
  positions, then every channel is scaled by a learned γ and shifted by a learned β (one each per channel), and the
  activation follows. `Groups` must divide the channels. One group normalizes a sample over channels × positions
  (PyTorch's `GroupNorm(1, C)`); as many groups as channels is instance normalization.
- **`InstanceNormalizationLayerSettings`** (`Epsilon`, `ActivationType`): every channel of a sample normalized over
  its positions, as `InstanceNorm2d(affine=True)` and ONNX's `InstanceNormalization`. It builds a group normalization
  with one group per channel and saves as one.
- **`LayerNormalizationLayerSettings`** (`Mode`, `Epsilon`, `ActivationType`) has two modes.
  `LayerNormalizationMode.Channels`, the default, normalizes every position over its channels with γ and β per
  channel: the layer norm of ConvNeXt and of channels-last transformers on images, which does not depend on the image
  size. `LayerNormalizationMode.AllFeatures` normalizes every sample over all its values with γ and β per value, as
  `nn.LayerNorm([C, H, W])`, which ties the layer to one input size.
- **`SqueezeExcitationLayerSettings`** (`Reduction`, `HiddenChannels`, `ActivationType`): every channel is averaged,
  a fully connected layer of channels / `Reduction` neurons (or `HiddenChannels`) with `ActivationType` (ReLU, or SiLU
  as in EfficientNet) and a second one with a sigmoid give one scale per channel, which multiplies the channel.
  `ResidualBlockSettings.SqueezeExcitationReduction` (and `ResidualBlock3DSettings`'s) puts one with ReLU at the end of
  the block's main branch, before the input is added, as SE-ResNet does.
- **`SelfAttentionLayerSettings`** (`Heads`, `KeyChannels`, `NormalizationGroups`, `Residual`): self-attention over
  all positions, as the non-local block, SAGAN and the attention blocks of diffusion U-Nets. 1×1 convolutions give
  every position a query and a key of `KeyChannels` values (as many as channels by default; SAGAN uses channels / 8)
  and a value; every position takes the soft-max over all positions of its scaled dot products with their keys, the
  mixed values go through an output 1×1 convolution, and the input is added (unless `Residual = false`). Several heads
  split the queries, keys and values; `NormalizationGroups` group-normalizes the input before the projections. The
  cost grows with the square of the positions, so it belongs on small feature maps.
- **`ConvolutionalBlockAttentionLayerSettings`** (`Reduction`, `HiddenChannels`, `KernelSize`): CBAM's channel
  attention (a shared two-layer perceptron on the average and on the maximum of every channel, summed, through a
  sigmoid) followed by its spatial attention (a `KernelSize` convolution of the average and the maximum over the
  channels, through a sigmoid, that scales every position). The kernel is 1 along axes one value long.

All of them train in batches on all processors, save and load (checkpoints included), compact with 32, 16 and 8-bit
weights and export to ONNX at opset 13: group and layer normalization as `InstanceNormalization` (with `Reshape` and
`Transpose` around it where the groups or the channels-last order need it) followed by `Mul` and `Add`,
squeeze-and-excitation and CBAM as global pools, 1×1 convolutions, `Sigmoid` and `Mul`, self-attention as `MatMul`,
`Softmax` and `Transpose`. Group, instance and layer normalization, squeeze-and-excitation and residual blocks with
squeeze-and-excitation also [convert back](#training-an-imported-network) from ONNX, as PyTorch writes them or as the
exporter does; self-attention and CBAM export but do not convert back. The tests compare every gradient with finite
differences, the normalizations with their definitions, and networks before and after saving, compacting and running
in ONNX Runtime, and check that a small network with attention and normalization learns where a bright spot is.

### Transposed convolutions and image decoders

A transposed convolution (`TransposedConvolutionLayerSettings`, PyTorch's `ConvTranspose2d`) enlarges an image:
every input value adds its kernel, scaled by the value, to the output, at positions `Stride` apart. The output is
(input − 1) · stride − 2 · padding + kernel + output padding high and wide, so kernel 4, stride 2 and padding 1 double
the size, and `OutputPadding` (smaller than the stride) reaches the sizes a stride skips. Its weights are in input
channel, filter, kernel row, kernel column order, as in ONNX, so it is exactly the transpose of a convolution with
the same weights, which the tests check.

With `OutputDimension = 0` the network has no dense output layer and the values of its last layer are the outputs,
so a decoder ends with an image. A decoder from 16 latent values to a 28 × 28 image:

```csharp
IConvolutionalNetwork decoder = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 16, InputHeight = 1, InputWidth = 1,       // the latent vector
    Layers =
    {
        new DenseLayerSettings { NeuronsCount = 32 * 7 * 7, ActivationType = ActivationTypes.RELU },
        new ReshapeLayerSettings(32, 7, 7),
        new TransposedConvolutionLayerSettings { Filters = 16, KernelSize = 4, Stride = 2, Padding = 1 },   // 14 × 14
        new TransposedConvolutionLayerSettings { Filters = 1, KernelSize = 4, Stride = 2, Padding = 1,
                                                 ActivationType = ActivationTypes.Sigmoid },                // 28 × 28
    },
    OutputDimension = 0,                                       // the 784 values of the last layer
    OptimizerType = OptimizerTypes.Adam,
});
```

Such a decoder (or a convolutional encoder with a dense output layer of 2 · d values) can be the decoder of a
variational autoencoder. Transposed convolutions train in batches on all processors, save and load, compact (with
16-bit and 8-bit weights) and export to ONNX like the other layers. The tests check the known results, the output
sizes, the adjoint of a convolution, the gradients against finite differences, that a decoder learns four 8 × 8
images from latent codes, that batch training does not depend on the number of threads, that saved, compacted and
exported decoders compute the same values, and that a VAE with a convolutional encoder and decoder learns 14 images
of bars (mean squared reconstruction error below 0.005, from 0.25).

Dilated, grouped, depthwise and 1-D convolutions, 1-D pooling and upsampling also train in batches, save and load,
compact and export to ONNX (`Conv` with `dilations` and `group`, `Resize`). The tests compare every gradient with
finite differences, a dilated kernel with the larger kernel that has zeros between its values, a grouped convolution
with separate convolutions of its groups, 1-D layers with sums written out, upsampling with PyTorch's values, and the
outputs of networks that use all of them before and after saving, compacting (32, 16 and 8 bits) and running the ONNX
export in ONNX Runtime.

### 3-D convolutions: video and volumes

With `InputDepth` above 1 the input is a volume: channels × depth × height × width values in channel, frame, row,
column order (NCDHW, as PyTorch's `Conv3d` takes them). The depth is the frames of a clip or the slices of a scan.
3-D layers slide along all three axes and take every option per axis (`KernelDepth`, `StrideHeight`,
`PaddingWidth`, ... or one value for all three, as `KernelSize = 3` sets):

```csharp
IConvolutionalNetwork video = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 3, InputDepth = 8, InputHeight = 32, InputWidth = 32,      // 8 frames of 32 × 32 RGB
    Layers =
    {
        new Convolution3DLayerSettings { Filters = 16, KernelSize = 3, Padding = 1 },                        // 16 × 8 × 32 × 32
        new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
        new Pooling3DLayerSettings { Type = PoolingType.Max, SizeDepth = 1, SizeHeight = 2, SizeWidth = 2 }, // 16 × 8 × 16 × 16
        new Convolution3DLayerSettings { Filters = 32, KernelSize = 3, Padding = 1, StrideDepth = 2 },       // 32 × 4 × 16 × 16
        new Pooling3DLayerSettings { Size = 2 },                                                             // 32 × 2 × 8 × 8
        new GlobalAveragePoolingLayerSettings(),
    },
    OutputDimension = 5,
    OutputApplySoftMax = true,
    OptimizerType = OptimizerTypes.Adam,
});
```

- **`Convolution3DLayerSettings`**: kernel, stride, padding and dilation per axis, groups (depthwise included) and
  `UseBias`. Its weights are in filter, channel, kernel frame, row, column order, as in ONNX.
- **`Pooling3DLayerSettings`**: max or average over windows of frames × rows × columns, with a stride that defaults
  to the window and padding (the average counts only positions inside the input).
- **`TransposedConvolution3DLayerSettings`**: `ConvTranspose3d`, with kernel, stride, padding and output padding per
  axis.
- **`Upsampling3DLayerSettings`**: whole factors per axis, `Nearest` or `Trilinear` (PyTorch's `trilinear` with
  `align_corners=False`).
- Batch normalization, dropout, global average pooling, dense layers and reshape layers work on volumes as on images:
  batch normalization and global average pooling reduce over all frames, rows and columns of a channel, and
  `new ReshapeLayerSettings(channels, depth, height, width)` turns dense values into a volume.
- A 3-D layer on an input one frame deep is the 2-D layer: a kernel one frame deep computes exactly what
  `ConvolutionLayerSettings` computes, so 3-D and 2-D networks share one implementation.
- **`ResidualBlock3DSettings`** is the basic residual block on volumes, as in the 3-D ResNets for video (R3D-18) and
  medical scans: 3×3×3 convolution with the strides, batch normalization and activation, 3×3×3 convolution and
  batch normalization, added to the input and activated. When a stride or the channels change, the input goes through
  a 1×1×1 convolution with the strides and batch normalization (the projection shortcut). `StrideDepth`,
  `StrideHeight` and `StrideWidth` are separate (`Stride` sets all three), so a block can halve the rows and columns
  and keep the frames; `SqueezeExcitationReduction` adds squeeze-and-excitation as in 2-D.
- Group, instance and layer normalization, squeeze-and-excitation, self-attention and CBAM work on volumes too (see
  [above](#normalization-squeeze-and-excitation-and-attention)): their positions are frames × rows × columns.

```csharp
new ResidualBlock3DSettings { Filters = 64 },
new ResidualBlock3DSettings { Filters = 128, StrideDepth = 1, StrideHeight = 2, StrideWidth = 2 },   // halves rows and columns
new ResidualBlock3DSettings { Filters = 256, Stride = 2, SqueezeExcitationReduction = 16 },
```

Refused, with an `ArgumentException` when the network is built: 2-D layers (convolution, pooling, transposed
convolution, upsampling, 1-D layers) on an input more than one frame deep, `ResidualBlockSettings` on volumes (use
`ResidualBlock3DSettings`), `Trilinear` on a 2-D upsampling layer and `Bilinear` on a 3-D one, and 3-D layers after a
dense layer without a reshape layer between them. As in 2-D, transposed convolutions are neither grouped nor
dilated.

3-D networks support everything 2-D networks do: batch training on all processors (`TrainBatch`, `NetworkTrainer.Fit`),
saving, loading and checkpoints, training with 16-bit and 8-bit weights, compaction (32, 16 and 8 bits, with batch
normalization folded into the convolutions), ONNX export (`Conv`, `ConvTranspose`, `MaxPool` / `AveragePool` and
`Resize` on [batch, channels, depth, height, width] tensors) and conversion back from ONNX, 3-D residual blocks
included. Networks of images save
exactly as before. The tests compare every gradient with finite differences, the layers with values worked out by
hand, the transposed convolution with the adjoint of the convolution, kernels one frame deep with the 2-D layers,
networks before and after saving, compacting and running in ONNX Runtime, and check that a network learns the
direction of a moving bar, which a kernel one frame deep cannot see.

### Skip connections and U-Net

Any layer can keep its output under a name (`SaveAs`, or `SaveInputAs` of the network for the input), and a later
`ConcatenateSkipSettings` or `AddSkipSettings` merges it into the values of the layer before it: by concatenating the
channels (U-Net) or adding them (LinkNet, feature pyramids, residual connections over any layers). The saved values
must have the depth, height and width of the current ones; `Alignment = SkipAlignment.CenterCrop` takes their middle
instead (the original U-Net crops the features of its unpadded convolutions this way) and `AveragePool` averages
blocks of them when their sizes are whole multiples. `FirstChannel` and `Channels` merge only some of their channels,
`SkipFirst` puts them before the current ones (`torch.cat([skip, x], 1)`) and `ActivationType` activates the result.
A merge that does not fit (other sizes, an add of different channels, a name no layer before saves, a name saved
twice) is refused with an `ArgumentException` that says why when the network is built.

```csharp
IConvolutionalNetwork segmenter = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 1, InputHeight = 64, InputWidth = 64,
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 16, KernelSize = 3, Padding = 1, SaveAs = "down0" },     // 16 × 64 × 64
        new PoolingLayerSettings { Size = 2 },
        new ConvolutionLayerSettings { Filters = 32, KernelSize = 3, Padding = 1, SaveAs = "down1" },     // 32 × 32 × 32
        new PoolingLayerSettings { Size = 2 },
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 3, Padding = 1 },                       // 64 × 16 × 16
        new TransposedConvolutionLayerSettings { Filters = 32, KernelSize = 2, Stride = 2, ActivationType = ActivationTypes.Identity },
        new ConcatenateSkipSettings { From = "down1", SkipFirst = true },                                 // 64 × 32 × 32
        new ConvolutionLayerSettings { Filters = 32, KernelSize = 3, Padding = 1 },
        new TransposedConvolutionLayerSettings { Filters = 16, KernelSize = 2, Stride = 2, ActivationType = ActivationTypes.Identity },
        new AddSkipSettings { From = "down0", ActivationType = ActivationTypes.RELU },                    // 16 × 64 × 64
        new ConvolutionLayerSettings { Filters = 1, KernelSize = 1, ActivationType = ActivationTypes.Sigmoid },
    },
    OutputDimension = 0,                                       // a mask value for every pixel
    OptimizerType = OptimizerTypes.Adam,
});
```

Backpropagation sends the gradient of a merge both back through the layers before it and to the layer that saved the
values, adding up the gradients of every merge that reads them, so one saved value can feed any number of merges. The
merges have no weights and keep layer numbers, so tensor names for [freezing](#freezing-layers) stay "layers.i.k" of
the same layers. Merges work on 1-D, 2-D and 3-D values, train in batches on all processors, save and load (with the
optimizer state of checkpoints), compact (the compact network keeps the saved values of every propagation apart, and a
convolution whose output is saved is not folded with the batch normalization after it) and export to ONNX as `Concat`
or `Add` of the saved tensor, after a `Slice` for channels and crops and an `AveragePool` for pooled alignment.
`OnnxImporter.ToConvolutionalNetwork` converts `Concat` of channels and `Add` (that is no residual block) of a value
and one computed before it on the same path, as PyTorch exports U-Nets; crops, channel slices and pooling of the
saved value do not convert back.

`NetworkFactory.BuildUNet` builds a U-Net (Ronneberger et al. 2015) as such a network: levels of
`ConvolutionsPerLevel` convolutions, each with its normalization and activation, that halve the resolution and
multiply the filters by `FilterMultiplier` on the way down, and on the way up double the resolution and merge the
level of the same resolution, ending with a 1 × 1 convolution to `OutputChannels`:

```csharp
var unetSettings = new UNetSettings
{
    InputChannels = 3, InputHeight = 128, InputWidth = 128,    // every size a multiple of 2^Depth
    OutputChannels = 2,                                        // e.g. two classes per pixel (logits)
    BaseFilters = 32,                                          // 32, 64, 128, 256 filters
    Depth = 3,                                                 // three halvings, four levels
    FilterMultiplier = 2,
    ConvolutionsPerLevel = 2,
    KernelSize = 3,
    Normalization = UNetNormalization.Batch,                   // or Group (NormalizationGroups), or None
    ActivationType = ActivationTypes.RELU,
    Downsampling = UNetDownsampling.MaxPooling,                // or StridedConvolution
    Upsampling = UNetUpsampling.TransposedConvolution,         // or UpsampleConvolution (UpsamplingMode)
    SkipMerge = UNetSkipMerge.Concatenate,                     // or Add
    AttentionLevels = 1,                                       // self-attention at the bottleneck (2: also the level above)
    AttentionHeads = 4,
    DropoutRate = 0.1f,                                        // dropout after the bottleneck
    Seed = 1,
};
IConvolutionalNetwork unet = NetworkFactory.BuildUNet(unetSettings);
ConvolutionalNetworkSettings layers = NetworkFactory.UNetLayout(unetSettings);   // the same layers, to change before building
```

The defaults are those above without attention and dropout, `OutputChannels = 1`, Adam and He initialization. The
convolutions are padded, so the output has the positions of the input, and an input one row high builds a 1-D U-Net
over sequences, one more than one frame deep a 3-D U-Net over volumes. The encoder levels save their outputs as
"down0", "down1", ...; `ConditioningChannels` names the last input channels as conditioning values constant over the
positions (the step and label embeddings of a [diffusion denoiser](#diffusion-models)): the input is saved as "input"
and every deeper level and every decoder level concatenates their averages over its blocks of positions, which are the
same values, so the conditioning reaches every resolution. A built U-Net is an ordinary `IConvolutionalNetwork` in
every respect: it trains with `TrainBatch` and `NetworkTrainer`, saves, freezes (`FreezeFirst` with the index of the
first decoder layer freezes the encoder), compacts and exports to ONNX.

The tests compare the gradients through concatenations, additions, crops, pooled and partial channels and values read
by several merges with finite differences on 1-D, 2-D and 3-D networks and on a U-Net with every option, check the
merged values, the shapes and the error messages, that batch training does not depend on the number of threads,
checkpoints, compaction and ONNX Runtime against the network, the conversion of exported networks and of U-Nets in
PyTorch's form (1-D, 2-D, 3-D) back to networks, that a small U-Net learns the mask of the bright pixels of noisy
images (more than 98 % of the pixels right), that a frozen encoder keeps its weights while the decoder
learns, and that a diffusion model with a U-Net denoiser learns two 8 × 8 images.

### 1-D convolution in layered networks

Hidden layers of `NetworkFactory.BuildFFN` can also be convolutional or deconvolutional (transposed convolution).
They treat the neurons of the previous layer, without its bias neuron, as a 1-D signal, and every filter shares its
kernel weights across all positions:

```csharp
var hidden = new RecurrentLayerSettings
{
    LayersCount = 1,
    CellType = NeuronType.Normal,
    PrevLayerConnectionType = LayerConnectionType.Convolutional,   // or Deconvolutional
    KernelSize = 3,
    Stride = 1,
    Padding = 1,               // smaller than the kernel
    FiltersCount = 4,          // the neurons count follows from these settings
    ActivationType = ActivationTypes.RELU
};
```

A bias neuron in the previous layer feeds every filter through one shared bias weight. Shared weights add up the
gradients of all their positions, so they usually need a smaller learning rate than plain weights.

## Free-form graphs (NEAT)

`NetworkFactory.BuildGraph` builds a feed-forward network with any acyclic topology, such as the
phenotype of a NEAT genome. Node ids become neuron ids, connection ids let you read the weights back after
training. Disabled connections and neurons that are not on a path from an input to an output are left out.

```csharp
IGraphNetwork network = NetworkFactory.BuildGraph(new GraphNetworkSettings
{
    Nodes = { new GraphNode(0, NodeType.INPUT), new GraphNode(1, NodeType.BIAS),
              new GraphNode(2, NodeType.HIDDEN), new GraphNode(3, NodeType.OUTPUT) },
    Connections = { new GraphConnection(0, 0, 2, 1.5f), new GraphConnection(1, 2, 3, -2f),
                    new GraphConnection(2, 0, 3, 0.5f), new GraphConnection(3, 1, 3, 0.1f) },
    HiddenActivationType = ActivationTypes.Sigmoid,
    OutputActivationType = ActivationTypes.Sigmoid
});

Quad[] output = network.Propagate(0.7f);
IReadOnlyDictionary<uint, Quad> weights = network.ConnectionWeights;
```

A connection built with `trainable: false` keeps its weight while the network learns and is not counted in
`ParameterCount`, but still passes the gradient on to the connections before it. The flag is saved with the network.

### Kolmogorov-Arnold networks (KAN)

In a Kolmogorov-Arnold network (Liu et al. 2024) the edges learn the functions and the nodes only add up. Every edge
from node i of one layer to node j of the next learns a function of one variable,
φᵢⱼ(x) = w · SiLU(x) + Σₖ cₖ Bₖ(x), where the Bₖ are fixed bumps on a grid and w and cₖ are learned, and every node
is the sum of its incoming edges.

Such a layer is a graph network: every input of a layer feeds one hidden node per bump, whose fixed incoming connection
(weight 1/h) and fixed bias connection (−centre/h) move the input to the bump's place on the grid, and one hidden node
for the base function; the connections from these nodes to the next layer are w and the cₖ. With the uniform grid
every cubic B-spline is the same `CubicBSpline` bump shifted, so the graph computes exactly the KAN of the paper.
`NetworkFactory.BuildKan` builds that graph:

```csharp
IKanNetwork kan = NetworkFactory.BuildKan(new KanSettings
{
    LayerSizes = new[] { 2, 5, 1 },          // inputs, hidden nodes, outputs
    GridSize = 5,                            // intervals between GridMinimum and GridMaximum (-1 and 1)
    Basis = KanBasisTypes.BSpline,           // or Gaussian (FastKAN)
    BaseActivation = ActivationTypes.SWISH,  // SiLU; null for splines alone
    OptimizerType = OptimizerTypes.Adam,
});

kan.Propagate(x, y);
kan.Backpropagate(target);

// the learned function of the edge from input 0 to hidden node 3, e.g. to plot it or fit a formula to it
Quad value = kan.EvaluateEdge(layer: 0, from: 0, to: 3, x: 0.25f);
```

| Setting | Default | Effect |
|---|---|---|
| `LayerSizes` | | nodes of every layer, inputs first, outputs last |
| `GridSize` (G) | 5 | G + 3 cubic B-splines, or G + 1 Gaussians, per edge |
| `GridMinimum`, `GridMaximum` | -1, 1 | where the bumps lie; inputs of a layer should mostly fall inside |
| `Basis` | `BSpline` | `BSpline` as in KAN, `Gaussian` as in FastKAN (e^(-((x - c) / h)²)) |
| `BaseActivation` | `SWISH` | function added to every edge with its own weight; null for none |
| `TrainableGrid` | false | also train the place and width of every bump, so the grid follows the values |
| `SplineInitScale` | 0.1 | standard deviation of the starting coefficients |
| `OutputActivationType`, `OutputApplySoftMax`, `OptimizerType`, `LossType`, `Seed` | | as for other networks |

A layer from n to m nodes has n · m · (G + 4) coefficients with B-splines and the base function, and n · (G + 4)
hidden nodes. A KAN is an `IGraphNetwork` and an `IVectorNetwork`: it trains through `Backpropagate`, `TrainOutputs`
and the batch losses, sits inside nested networks, saves and loads as a KAN again (with its grid still fixed), compacts
with `NetworkCompactor.Compact` and exports to ONNX. `NetworkFactory.KanGraph` returns the `GraphNetworkSettings`
instead, to change the graph before building it or to evaluate it with `NetworkCompactor.CompactGraph`.

The graph network computes neuron by neuron, so a KAN is meant for the small networks KANs are used for, such as
fitting formulas to data. The grid does not move or refine itself as in the paper (grid updates and extension), and
pruning and symbolic fitting are left to the caller; `TrainableGrid` and `EvaluateEdge` are the means for both.
The tests check that the bumps add up to 1 on the grid, that the outputs are the sums of `EvaluateEdge` layer by
layer, that the gradients match finite differences, that only the coefficients train, and that a one-layer KAN learns
sin(πx) + y² (mean squared error below 0.001, with the edges learning sin(πx) and y²) and a two-layer KAN x · y.

## Saving and loading

Networks from `NetworkFactory.BuildFFN` and `NetworkFactory.BuildGraph` are saved as JSON (`.ann` files)
and loaded back with the same topology, weights, activations, optimizer types, learning rates, loss,
normalization and soft-max settings.

```csharp
network.Save(@"C:\models", "my-network");                    // writes C:\models\my-network.ann
INetwork loaded = ANNetwork.Load(@"C:\models\my-network.ann");

// or with streams / a known network type
NetworkSerializer.Save(network, stream);
IGraphNetwork graph = NetworkSerializer.Load<IGraphNetwork>(stream);
```

### Checkpoints

By default the optimizers of a loaded network start afresh: Adam and the other adaptive optimizers forget their moving
averages and step counts, so the first steps after loading differ from those the network would have taken. Save with
`SaveOptions.OptimizerState` to make the file a checkpoint, after which training continues bit for bit as if it had
never stopped:

```csharp
NetworkSerializer.Save(network, "checkpoint.ann", new SaveOptions { OptimizerState = true });
INetwork resumed = NetworkSerializer.Load("checkpoint.ann");   // trains on exactly like network
```

This covers neuron, graph, matrix and convolutional networks, also inside networks of networks; the dropout of matrix
and convolutional networks continues with the masks it would have drawn, in `TrainBatch` too. To checkpoint a whole
training run, with its epochs, history and shuffling, see
[Checkpoints on disk and resuming](#checkpoints-on-disk-and-resuming). Each weight's
optimizer adds its state: two values and the step count for Adam, AdamW, AdaMax, Nadam and LAMB, three for AMSGrad,
two for Adadelta, one for RMSprop, Momentum, Nesterov, Adagrad and Lion, and nothing for plain gradient descent; with
Lookahead in the middle of a cycle also the slow weight and the position in the cycle. The tests train every optimizer, save, load and
check that the loaded network and the original stay identical through further training, while a copy saved without
the state drifts apart.

### Transformers, recurrent networks, embeddings and language models

`ModelSerializer` saves the networks that work on sequences so that they load ready to train on, where a compact copy
only computes outputs: transformers (also mixture-of-experts and encoder-decoder transformers), recurrent networks,
word2vec and fastText embeddings, tokenizers, and language models with their tokenizer, network and embeddings in one file:

```csharp
ModelSerializer.Save(languageModel, "model.annm", new SaveOptions { OptimizerState = true });
ILanguageModel model = ModelSerializer.LoadLanguageModel("model.annm");

ModelSerializer.Save(transformer, stream);               // LoadSequence: transformers and recurrent networks
ModelSerializer.Save(encoderDecoder, stream);            // LoadEncoderDecoder
ModelSerializer.Save(word2Vec, stream);                  // LoadEmbeddings
ModelSerializer.Save(fastText, stream);                  // LoadFastText (or LoadEmbeddings): vocabulary, n-gram buckets
ModelSerializer.SaveWordVectors(fastText, "words.vec");  // LoadWordVectors: the .vec text format of fastText
ModelSerializer.Save(tokenizer, stream);                 // LoadTokenizer
ModelSerializer.Save(gan, stream);                       // LoadGan: both networks (see "Generative models")
ModelSerializer.Save(diffusionModel, stream);            // LoadDiffusion: the denoiser and its schedule
```

A file is a short JSON header with the settings, followed by every weight array in binary form with its learning rate
and weight decay, so it is about four bytes per parameter (twelve with the state of Adam). The header also records how
far the dropout masks and the random numbers of word2vec, fastText and the language model (shuffling and sampling) have got,
so with `OptimizerState` a loaded model trains on bit for bit as the saved one would have, including the windows,
negative samples and dropped values it draws, also those of the copies `TrainBatch` trains on; the tests check this
for every kind of model. The expert usage counts of a mixture-of-experts transformer start afresh. Transformers with
`FeedForwardType.NeuronGraph` cannot be saved this way, and a language model needs one of the tokenizers of the library
(BPE, or a subword tokenizer: trained or loaded from a pretrained file).

The JSON is read and written by code generated at compile time (System.Text.Json source generation), without
reflection, so saving and loading also work in trimmed and native ahead-of-time compiled applications
(`PublishAot`). Training, quantization-aware training, compact networks (`CompactNetworkSerializer`, a binary
format), ONNX export and ONNX import work there too. A native test application that trains, saves, loads, compacts and exports every kind of network publishes
without trimming or AOT warnings.

## ONNX export

`OnnxExporter` writes networks from `BuildFFN` and `BuildGraph` (without recurrent connections) as
ONNX models (opset 13) that compute the same values as `Propagate`, including input normalization and
the output soft-max. Run them with ONNX Runtime or any other ONNX tool, from any language. ONNX keeps
only the inference graph; use `NetworkSerializer` to save a network you want to keep training.

```csharp
OnnxExporter.Export(network, @"C:\models\my-network.onnx");    // input "input" [batch, inputs], output "output" [batch, outputs]
OnnxExporter.Export(network, path, new OnnxExportOptions { InputName = "features", OutputName = "scores" });
```

```python
import onnxruntime as ort, numpy as np
session = ort.InferenceSession("my-network.onnx")
outputs = session.run(None, {"input": np.array([[0.5, -1.0]], dtype=np.float32)})[0]
```

Transformers and encoder-decoder transformers export as well (opset 17), with every attention setting:
grouped-query and multi-query heads, sinusoidal, rotary, ALiBi and T5 positions, causal masks, sliding windows,
BigBird sparse blocks, latent attention, and the standard, memory-efficient and linear (Performer) algorithms.
Sequences are `[batch, sequence, features]` with an open batch size and length up to the maximum; tables that depend
on positions are written for the longest sequence and cut to the length at run time.

```csharp
OnnxExporter.Export(transformer, "lm.onnx");      // "input" [batch, sequence, inputs] -> "output" [batch, sequence, outputs]
OnnxExporter.Export(transformer, "prefix-lm.onnx", new OnnxSequenceExportOptions { AttentionMaskName = "attention_mask" });
OnnxExporter.Export(encoderDecoder, "translate.onnx");   // "source" and "decoder_input" -> "output"
```

Convolutional networks export as `[batch, channels, (depth,) height, width]` graphs of `Conv`, `ConvTranspose`, pooling,
`Resize` and normalization operators; their [skip connections](#skip-connections-and-u-net) keep the saved tensor and
merge it with `Concat` (axis 1) or `Add`, after a `Slice` for a channel range or a center crop and an `AveragePool`
for pooled alignment, so a U-Net from `BuildUNet` is one ONNX graph.

Nested networks and mixtures of experts export the same way: the networks of their nodes, gate and experts are
inlined in one graph (a variational autoencoder's sampler gives its mean, as `Reconstruct` does; top-k routing is
an exact rank construction with the lower index winning a tie). Recurrent and graph neural networks have their own
entry points:

```csharp
OnnxExporter.ExportRecurrent(recurrent, path);      // input [batch, sequence, inputs], output [batch, sequence, outputs]
OnnxExporter.ExportGraphNeural(gnn, path);          // inputs "input" [nodes, features] and "adjacency" [nodes, nodes]
OnnxTensor adjacency = OnnxExporter.GraphAdjacency(graph);   // 1 at [from, to] (both ways unless directed), as the network sees the edges
```

LSTM (with peepholes), GRU and RNN levels become the ONNX `LSTM`, `GRU` and `RNN` operators (forward, reverse or
bidirectional; a GRU with `GruResetAfter` gets `linear_before_reset = 1`); recurrent attention, graph layers and
readouts become primitive operators. The output of a graph neural network is [nodes, outputs], or [1, outputs] for a
pooling readout.

## ONNX import

`OnnxImporter` loads ONNX models, such as those exported from PyTorch, Keras/TensorFlow or
scikit-learn, or written by `OnnxExporter`, and runs them as an `OnnxModel`. It needs no ONNX Runtime and
no native library: it is a small interpreter in plain C#, so it runs the same on every machine.

```csharp
OnnxModel model = OnnxImporter.Load(@"C:\models\classifier.onnx");   // also a Stream or byte[]

// named inputs and outputs, numpy broadcasting rules
IReadOnlyDictionary<string, OnnxTensor> outputs = model.Run(new Dictionary<string, OnnxTensor>
{
    ["input"] = new OnnxTensor(new float[] { 0.5f, -1f, 2f }, 1, 3)    // data, then the shape
});

// a model with one float input [batch, ...] and one output is an ICompactNetwork
ICompactNetwork network = model;
Quad[] scores = network.Propagate(0.5f, -1f, 2f);
float[][] batch = network.PropagateBatch(samples);
```

`model.Inputs`, `model.Outputs`, `model.Operators` and `model.OpsetVersion` describe the graph. The
model folds constants when it loads, drops intermediate values after their last use, and keeps no state
between runs, so one model can serve several threads at once.

It reads every opset of the default ONNX domain, float, float16, bfloat16 and integer tensors, and these
121 operators (`OnnxImporter.SupportedOperators`), with the attribute and input forms of each opset:

Abs, Acos, Acosh, Add, And, ArgMax, ArgMin, Asin, Asinh, Atan, Atanh, AveragePool, BatchNormalization,
Cast, CastLike, Ceil, Celu, Clip, Concat, Constant, ConstantOfShape, Conv, ConvTranspose, Cos, Cosh, CumSum,
DequantizeLinear, Div, Dropout, Elu, Equal, Erf, Exp, Expand, Flatten, Floor, Gather, GatherElements, Gelu, Gemm,
GlobalAveragePool, GlobalMaxPool, Greater, GreaterOrEqual, GroupNormalization, GRU, HardSigmoid, HardSwish, Identity, If,
InstanceNormalization, IsInf, IsNaN, LayerNormalization, LeakyRelu, Less, LessOrEqual, Log, LogSoftmax, Loop, LSTM,
MatMul, Max, MaxPool, Mean, Min, Mish, Mod, Mul, Neg, Not, Or, Pad, Pow, PRelu, QuantizeLinear, Range,
Reciprocal, ReduceL1, ReduceL2, ReduceLogSumExp, ReduceMax, ReduceMean, ReduceMin, ReduceProd, ReduceSum,
ReduceSumSquare, Relu, Reshape, Resize, RNN, Round, Scan, ScatterElements, Selu, Shape, Shrink, Sigmoid, Sign,
Sin, Sinh, Size, Slice, Softmax, Softplus, Softsign, Split, Sqrt, Squeeze, Sub, Sum, Tan, Tanh, ThresholdedRelu,
Tile, TopK, Transpose, Unsqueeze, Upsample, Where, Xor.

- Convolutions and pools have any number of spatial axes (1-D, 2-D, 3-D and more), with strides, dilations,
  paddings, `auto_pad`, groups (depthwise included) and `ceil_mode`. `Resize` covers the nearest and linear modes.
- `LSTM`, `GRU` and `RNN` follow the specification: forward, reverse and bidirectional, `layout` 0 and 1, `clip`,
  every activation with its alpha and beta, GRU's `linear_before_reset` 0 and 1, LSTM peepholes and
  `input_forget`, and the optional `sequence_lens`, initial states and outputs.
- `If`, `Loop` and `Scan` run their subgraphs, which see the values of the graphs around them (`Scan` of operator
  sets before 9 is not supported).
- `TopK` keeps the lower index first among equal values; `ScatterElements` takes every reduction.

Large models keep their weights in separate files (external data). `Load(path)` finds them next to the model;
`Load(bytes, directory)` and `Load(stream, directory)` name the directory. A location must be a relative path inside
that directory: absolute paths, `..`, links that lead outside it and offsets or lengths outside the file are refused.

A model with any other operator fails to load with a `NotSupportedException` that names what is missing. Every
operator is tested against ONNX Runtime, and every model the exporter writes is imported again and compared.

### Training an imported network

Three converters turn an imported model into a network that keeps training with ANN.Net, saves and loads. Each takes
the optimizer and, optionally, the loss (by default the one that fits the output); what a network cannot compute is
refused with a `NotSupportedException` that names the node.

```csharp
IMatrixNetwork mlp = OnnxImporter.ToMatrixNetwork(model, OptimizerTypes.Adam, LossFunctionTypes.CrossEntropy);
IConvolutionalNetwork cnn = OnnxImporter.ToConvolutionalNetwork(model);
IRecurrentNetwork rnn = OnnxImporter.ToRecurrentNetwork(model);
mlp.TrainBatch(inputs, targets);
```

- **`ToMatrixNetwork`** (see [Matrix networks](#matrix-networks)): chains of `Gemm`, or `MatMul` with a bias `Add`,
  each followed by an optional activation, with `Flatten`, `Reshape` or `Squeeze` to [batch, features], `Identity`
  and `Dropout` anywhere, which is what PyTorch writes for `nn.Sequential` of `nn.Linear` layers.
  `BatchNormalization` after a layer is folded into its weights. Activations are single nodes (`Relu`, `Sigmoid`,
  `Tanh`, `Softplus`, `Softsign`, `Atan`, `Sin`, `LeakyRelu`, `HardSigmoid`, `Gelu` with tanh, `PRelu` with one
  slope, `Shrink`) or small graphs that compute one, such as SiLU (`x * Sigmoid(x)`), x − tanh(x) and the tanh form
  of GELU. A final `Softmax` becomes the exponential soft-max.
- **`ToConvolutionalNetwork`** (see [Convolutional networks](#convolutional-networks)): NCHW images, NCDHW volumes
  (see [3-D convolutions](#3-d-convolutions-video-and-volumes)), 1-D signals or a flat input reshaped to an image or
  a volume; `Conv` (grouped, depthwise, dilated), `ConvTranspose`, `BatchNormalization`, max and average pools,
  global pools, `Resize`/`Upsample` by whole factors (linear on a volume becomes trilinear), the flattening of
  PyTorch and of Keras (channels-last, whose next dense layer is reordered), dense layers and the residual blocks
  that `ResidualBlockLayer` builds, on images and on volumes, with or without squeeze-and-excitation before the sum.
  In 2-D models strides and paddings must be the same along rows and columns; 3-D nodes take their own value per axis.
  Normalizations convert as PyTorch writes them: `InstanceNormalization` (instance normalization; after a `Reshape`
  to [batch, groups, -1] and back, PyTorch's `GroupNorm` before opset 18; on channels-last values, layer
  normalization of the channels), `GroupNormalization` (opsets 18 and 21), and `LayerNormalization` over the channels
  of channels-last values (ConvNeXt's permute, `LayerNorm`, permute back) or over all values after the batch
  (`nn.LayerNorm([C, H, W])`). A `Mul` and an `Add` of constants right after a normalization become its γ and β.
  `x * Sigmoid(...)` of global average pooling through two 1×1 convolutions or two linear layers (torchvision's
  `SqueezeExcitation`) becomes a squeeze-and-excitation layer. A `Concat` of channels, or an `Add` that is no residual
  block, of a value and one computed before it on the same path (or the input) becomes a skip merge of the saved value
  (see [Skip connections and U-Net](#skip-connections-and-u-net)): U-Nets as PyTorch exports them, with
  `torch.cat([skip, x], 1)` or `torch.cat([x, skip], 1)` after a `ConvTranspose`, convert. The saved value must have
  the positions of the current one: crops, channel slices and pooling of it do not convert.
- **`ToRecurrentNetwork`** (see [Recurrent networks](#recurrent-networks-lstm-and-gru)): stacked ONNX `LSTM` (with
  peepholes), `GRU` and `RNN` (tanh) layers of one cell, direction and hidden size, forward, reverse or
  bidirectional, with the reshapes and transposes PyTorch writes around them, zero initial states, and a dense
  output layer at every step with an optional `Softmax`. GRUs convert with either `linear_before_reset`: the
  value 1, which PyTorch and Keras write, becomes `GruResetAfter`. A model must output every step; models that keep
  only the last state are refused.

Networks written by `OnnxExporter` convert back too.

## Transformer

`NetworkFactory.BuildTransformer` builds an encoder-only transformer that maps a
sequence of vectors to a sequence of vectors of the same length. It follows the
same conventions as the other networks: every weight array has an optimizer
from `OptimizerTypes`, and `Backpropagate` updates the weights immediately.

```csharp
ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings
{
    InputDimension = 4,          // size of every input vector
    ModelDimension = 8,          // d_model, must be divisible by HeadsCount
    HeadsCount = 2,
    FeedForwardDimension = 16,
    LayersCount = 2,
    OutputDimension = 4,
    MaxSequenceLength = 16,
    UseCausalMask = true,        // every position sees only itself and earlier positions
    OutputApplySoftMax = true,   // soft-max per output vector, trained with cross entropy
    OptimizerType = OptimizerTypes.Adam
});

foreach (LearningRateOptimizer optimizer in transformer.Optimizers)
{
    optimizer.LearningRate = 0.01f;
}

Quad[][] outputs = transformer.Propagate(sequence);   // one Quad[] per input vector
Quad totalError = transformer.Backpropagate(targets); // same shape as outputs
```

The feed forward sub-layer of every block comes in three interchangeable
implementations, chosen with `FeedForwardType`:

- `FeedForwardType.Matrix` (default): two dense projections over weight
  matrices, updated once per sequence.
- `FeedForwardType.NeuronGraph`: the same expand, activate, contract network
  built from neuron objects connected by synapses with `NetworkBuilder`, the
  way `NetworkFactory.BuildFFN` builds a classic network. It is applied to
  one position at a time, so its weights update after every position, and it
  is much slower than the matrix version; use it to study or debug the
  neuron graph, not for speed.

```csharp
settings.FeedForwardType = FeedForwardType.NeuronGraph;
```

- `FeedForwardType.MixtureOfExperts`: a mixture of experts, as in Switch
  Transformer and Mixtral (see below).
- `FeedForwardType.Gated`: a gated feed-forward, act(x W_gate) ⊙ (x W_up) W_down, as
  in LLaMA. With `ActivationTypes.SWISH` (SiLU) it is SwiGLU, with `GELU` GeGLU.

`Normalization = NormalizationType.RMSNorm` replaces layer normalization with RMS
normalization (no centring, no offset). `LabelSmoothing = 0.1f` trains soft-max
outputs against targets mixed with the uniform distribution.

### Attention variants

`TransformerSettings.Attention` (and `EncoderDecoderSettings.Attention`) chooses how
attention works. The defaults give the original transformer, computed exactly as
before.

```csharp
settings.Attention = new AttentionSettings
{
    KeyValueHeadsCount = 2,                          // grouped-query attention; 1 = multi-query, 0 = one per head
    PositionEncoding = PositionEncodingType.Rotary,  // Sinusoidal (default), Rotary, ALiBi, RelativeBias, None
    WindowSize = 64,                                 // sliding window: keys at most 63 positions away
    Dropout = 0.1f,                                  // dropout of the attention weights while training
    Algorithm = AttentionAlgorithm.MemoryEfficient   // Standard, MemoryEfficient or Linear
};
```

| Setting | What it does |
|---|---|
| `KeyValueHeadsCount` | grouped-query (GQA) and multi-query (MQA) attention: heads share key/value heads, so the cache shrinks |
| `PositionEncoding = Rotary` | rotary position embeddings (RoPE, base `RotaryBase`) on queries and keys instead of added encodings |
| `PositionEncoding = ALiBi` | linear biases by distance with a fixed slope per head |
| `PositionEncoding = RelativeBias` | T5 relative position biases: a learned bias per head and log-spaced distance bucket (`RelativeBuckets`, `RelativeMaxDistance`) |
| `WindowSize` | sliding-window (local) attention, causal or not |
| `SparseBlockSize` | BigBird-style block-sparse attention: `SparseWindowBlocks` neighbouring blocks, `SparseGlobalBlocks` global blocks, `SparseRandomBlocks` random blocks (fixed per layer) |
| `LatentDimension` | multi-head latent attention (MLA): keys and values come from a small shared latent vector, with a decoupled rotary part; decoding caches only the latents |
| `Dropout` | dropout of the attention weights |
| `Algorithm = MemoryEfficient` | exact attention computed key by key with an online soft-max (FlashAttention-style): memory grows linearly with the length |
| `Algorithm = Linear` | Performer (FAVOR+) linear attention with `RandomFeatures` positive orthogonal random features: an approximation in linear time; decoding keeps a fixed-size state |

Masks beyond the causal one are given per sequence through `IMaskedSequenceNetwork`:

```csharp
var masked = (IMaskedSequenceNetwork)transformer;
masked.Propagate(sequence, AttentionMask.Prefix(prefixLength));    // prefix-LM: the prefix sees itself in full
masked.Propagate(sequence, AttentionMask.FromMatrix(allowed));     // any pattern, e.g. padding
masked.TrainBatch(sequences, targets, masks);
```

`AttentionMask` also has `Full`, `Causal`, `SlidingWindow`, `FromFunction` and `And`. All variants train, save
with `ModelSerializer`, decode with the key-value cache and combine with each other, except that linear attention
takes no masks beyond the causal one, no biases, windows, sparse patterns or attention dropout. Compact transformers
support memory-efficient attention and dropout settings only.

### Mixture-of-experts transformers

With `FeedForwardType.MixtureOfExperts` every block has `ExpertsCount` dense feed-forward networks (experts) of
`FeedForwardDimension` hidden values and a linear router. For every token the router's soft-max picks the
`ExpertsPerToken` most likely experts; the token's output is the sum of their outputs weighted by their gates. With
one expert per token the gate is the expert's probability (Switch Transformer), so the router also learns from the
task; with more, the chosen probabilities are scaled to add up to 1 (Mixtral). The tokens of a sequence are grouped by
expert, so each chosen expert runs once per sequence, and experts that no token chose neither run nor learn. A block
of E experts has E times the feed-forward weights of a dense block but, with k experts per token, only k times its
work per token.

```csharp
ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings
{
    InputDimension = 32, ModelDimension = 64, HeadsCount = 4, LayersCount = 4, OutputDimension = 32,
    MaxSequenceLength = 128, UseCausalMask = true, OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam,
    FeedForwardType = FeedForwardType.MixtureOfExperts,
    FeedForwardDimension = 128,      // hidden values of every expert
    ExpertsCount = 8,
    ExpertsPerToken = 2,             // top-k
    LoadBalancingWeight = 0.01f,     // α of the load balancing loss
});
```

The router learns from a load balancing loss as well, α · E · Σᵢ fᵢ Pᵢ over the tokens of a sequence, with fᵢ the share
of the routings that went to expert i and Pᵢ its mean probability (Switch Transformer). It is α when the experts are
used equally and grows when the router favours some; it adds to the gradients but not to the loss `Backpropagate`
returns. Expert transformers train in batches on all processors (`TrainBatch`, with exactly the result of training
one sequence at a time and independent of the number of threads), compact (`NetworkCompactor.CompactSequence`,
which also routes every token and runs only its experts) and serve language models.

The tests check the routing (top-k, ties, gates) and the gradients of the gates and of the balancing loss against finite
differences, the input gradients of an expert block, that unchosen experts do not change, that compact transformers
match the network, and that with the same work per token a mixture of 4 experts learns a task whose tokens follow
four different rules better than a dense network (cross entropy 0.50 against 0.62), and that an expert language model
learns the periodic language (perplexity 1.17).

### Encoder-decoder transformers

`NetworkFactory.BuildEncoderDecoder` builds a sequence-to-sequence transformer (translation, summarization, any task
whose output sequence is not aligned with its input). The encoder reads the whole source; every decoder block attends
to the earlier decoder positions (masked self-attention), then to the encoded source (cross-attention), then applies
its feed-forward network, each in the pre-normalization layout with dropout and a residual connection. Feed-forward
networks can be dense or mixtures of experts.

```csharp
IEncoderDecoderNetwork network = NetworkFactory.BuildEncoderDecoder(new EncoderDecoderSettings
{
    SourceDimension = 32, DecoderInputDimension = 33, OutputDimension = 32,   // 33: the targets plus a start symbol
    ModelDimension = 64, HeadsCount = 4, FeedForwardDimension = 128,
    EncoderLayersCount = 3, DecoderLayersCount = 3,
    MaxSourceLength = 64, MaxTargetLength = 64,
    OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Dropout = 0.1f
});

// teacher forcing: the decoder reads the targets shifted right by one, behind a start symbol
network.Propagate(source, decoderInputs);
network.Backpropagate(targets);
network.TrainBatch(sources, decoderInputsList, targetsList);           // on all processors, as for transformers

// generation: the source is encoded once, every step feeds the last output back
IDecodingSession session = network.BeginDecoding(source);
Quad[] output = session.Next(startSymbol);
```

The gradients reach the source through every cross-attention and add up in the encoder output. The tests check
cross-attention, the decoder block and the whole network against finite differences (gradients with respect to both
the source and the decoder inputs), that a decoder position does not see later decoder inputs but sees the whole
source, batch training, saving with `ModelSerializer`, and that a small network learns to reverse sequences it may
not have seen (greedy decoding, at least 90 % of the symbols right).

### Decoding with a key-value cache

A causal transformer, an encoder-decoder transformer and a forward recurrent network decode one position at a time
with `IDecodingSession`: a transformer keeps the keys and values every attention computed for the earlier positions,
so a new position projects only itself and attends to the cached rows, and a recurrent network keeps its state. The
outputs are those of `Propagate` over the sequence so far, without dropout.

```csharp
IDecodingSession session = ((IIncrementalDecoder)transformer).BeginDecoding();   // CanDecodeIncrementally: causal mask
foreach (Quad[] input in prompt) output = session.Next(input);
```

Generating 128 tokens with a transformer of d = 128 and 4 layers takes 30 ms with the cache against 1.2 s when every
token propagates the whole sequence again. Language models use it on their own (`GenerationSettings.UseCache`, on by
default) and generate the same tokens as without it; the tests check that for transformers, expert transformers and
recurrent networks, also past the context length, where the model propagates the last `ContextLength` tokens again
for every token because the window moves.

## Graph neural networks

`NetworkFactory.BuildGraphNeuralNetwork` builds a message-passing network for data that is a graph: molecules,
citation and social networks, meshes, road maps. Every layer gives each node new features from itself and its
neighbours, so after k layers a node knows about the nodes up to k edges away. (These are not the neuron graphs of
`BuildGraph`, whose topology is the network itself.)

- `GraphLayerType.Convolution`: graph convolution (Kipf and Welling), the node and its neighbours weighted by
  1 / sqrt(dᵢ dⱼ) with self-loops, then a linear layer.
- `GraphLayerType.Sage`: GraphSAGE, a linear layer over the node joined with the mean of its neighbours.
- `GraphLayerType.Attention`: graph attention (GAT) with `HeadsCount` heads that learn how much each neighbour counts.

Each layer is followed by the activation and dropout; a linear layer (with soft-max) then predicts every node, or with
a `Readout` of `Mean`, `Sum` or `Max` pools the nodes and predicts the whole graph.

```csharp
IGraphNeuralNetwork network = NetworkFactory.BuildGraphNeuralNetwork(new GraphNeuralNetworkSettings
{
    InputDimension = 16, HiddenDimension = 32, LayersCount = 2, OutputDimension = 7,
    LayerType = GraphLayerType.Attention, HeadsCount = 4,
    Readout = GraphReadout.Nodes,                // or Mean / Sum / Max for one output per graph
    OutputApplySoftMax = true, OptimizerType = OptimizerTypes.Adam, Dropout = 0.5f
});

var graph = new GraphData(nodeFeatures, edges);  // edges: (from, to) pairs, both ways unless directed: true
network.Propagate(graph);
network.Backpropagate(targets);                  // a target per node, null for nodes without a label
network.TrainBatch(graphs, graphTargets);        // many graphs on all processors, e.g. molecules
ModelSerializer.Save(network, "gnn.annm", new SaveOptions { OptimizerState = true });
OnnxExporter.ExportGraphNeural(network, "gnn.onnx");   // inputs: node features and an adjacency matrix
```

Repeated edges count once and edges from a node to itself are ignored. Nodes whose target is null add neither error nor
gradient, which is how node classification learns from a few labelled nodes of one large graph. The tests check every
layer and every readout against finite differences (also the attention vectors), the coefficients of the graph
convolution, that renumbering the nodes renumbers the outputs and leaves a graph's output unchanged, that a node sees
exactly the nodes up to `LayersCount` edges away, batch training and saving. In a graph of two communities whose
node features only hint at the community, each layer type labels at least 90 % of the unlabelled nodes right from one
labelled node in eight, more than the same network without the edges, and every layer type tells rings from stars.

## Recurrent networks (LSTM and GRU)

`NetworkFactory.BuildRecurrent` builds a stack of recurrent layers with a linear output, or a soft-max, at every
step. It is an `ISequenceNetwork` like the transformer, so it trains with `Propagate` and `Backpropagate` or
`TrainBatch` on all processors and uses every optimizer. The weights of a layer are one matrix with a row per value
of [x, h] and a column per gate unit, so a step is one pass over it.

| `CellType` | Step (z = [x(t), h(t-1)]) |
|---|---|
| `LSTM` | i, f, o = σ(W z + b), g = tanh(W_g z + b_g), c(t) = f ⊙ c(t-1) + i ⊙ g, h(t) = o ⊙ tanh(c(t)) |
| `LSTMPeepHole` | the same, and the gates also see the cell: p_i ⊙ c(t-1), p_f ⊙ c(t-1), p_o ⊙ c(t) (Gers and Schmidhuber) |
| `GRU` | r, u = σ(W z + b), n = tanh(W_n [x, r ⊙ h(t-1)] + b_n), h(t) = (1 - u) ⊙ n + u ⊙ h(t-1) (Cho et al.) |
| `GRU` with `GruResetAfter` | the same, but n = tanh(W_n x + b_in + r ⊙ (U_n h(t-1) + b_hn)), as PyTorch and Keras compute it |
| `RNN` | h(t) = tanh(W z + b) |

```csharp
IRecurrentNetwork lstm = NetworkFactory.BuildRecurrent(new RecurrentNetworkSettings
{
    InputDimension = 2,
    HiddenDimension = 8,         // size of h (and c) in every layer
    LayersCount = 1,             // every layer reads the hidden vectors of the one below
    OutputDimension = 2,
    CellType = NeuronType.LSTM,
    OutputApplySoftMax = true,   // cross entropy; otherwise linear outputs and the squared error
    ForgetGateBias = 3,          // forget gates (update gates of a GRU) start open; 1 by default
    GradientClipping = 1,        // largest L2 norm of the gradient of one sequence; 0 for none
    OptimizerType = OptimizerTypes.Adam,
    Seed = 1
});

foreach (LearningRateOptimizer optimizer in lstm.Optimizers) optimizer.LearningRate = 0.01f;

Quad[][] targets = new Quad[sequence.Length][];   // null: no target at that step
targets[^1] = label;                              // classify the whole sequence by its last output
lstm.Propagate(sequence);
lstm.Backpropagate(targets);                      // backpropagation through time
lstm.TrainBatch(sequences, targetsOfEach);        // or mini-batches on every processor

lstm.ResetState();                                // run inputs as they arrive, keeping the state
Quad[] output = lstm.Step(input);
```

`GruResetAfter = true` applies the reset gate of a GRU after the recurrent weights, with a bias b_hn of its own
inside it: the GRU of PyTorch (`nn.GRU`), of Keras (`reset_after`, its default) and ONNX `GRU` with
`linear_before_reset = 1`. Such models convert with `OnnxImporter.ToRecurrentNetwork` and train further; other cells
reject the setting.

Every `Propagate` starts from a zero state and trains through the whole sequence. Sequences can have any length.
The gradient of all weights is collected for the sequence, clipped if `GradientClipping` is set, and applied once.
`Step` gives exactly what `Propagate` gives at the same position.

### Attention over the hidden states

`Attention` adds Bahdanau or Luong attention on top of the last layer: at every step the hidden state h(t) attends
to the hidden states of the sequence (only up to t in forward networks, so `Step` still works), and the output
layer reads h̃(t) = tanh(W_c [context; h(t)] + b_c).

| `RecurrentAttentionType` | Score of h(s) for h(t) |
|---|---|
| `Additive` | vᵀ tanh(W_q h(t) + W_k h(s) + b), Bahdanau; `AttentionDimension` sets the size of v (default: the hidden size) |
| `Dot` | h(t) · h(s), Luong |
| `General` | h(t) · W h(s), Luong |

```csharp
settings.Attention = RecurrentAttentionType.Additive;
settings.AttentionDimension = 16;
```

### Bidirectional networks

`Direction = RecurrentDirection.Both` gives every level a forward and a backward layer with their own weights. The
backward layer reads the sequence from the last step to the first, and the level passes on both hidden vectors of
every step one after the other (2 · `HiddenDimension` values), so every output sees the whole sequence: the words
after a word as well as those before it, as tagging and classifying whole sequences need. `RecurrentDirection.Backward`
reads backwards only. Such networks train, train in batches and save like forward ones, but they need the whole
sequence, so `Step` throws. The tests check the gradient of every weight of bidirectional and backward networks of
every cell type against finite differences, that a backward network is the forward network with the same seed on
the reversed sequence, and that a bidirectional GRU learns to give the next input of unseen random sequences, which a
forward network cannot know.

The tests compare the gradient of every weight with finite differences, for every cell type, with two layers,
soft-max and linear outputs, and targets at every step or only the last one. They also train LSTM, peephole LSTM
and GRU networks to remember a bit across 40 noisy steps. In that task the bit comes at the first step on the same
input as noise that follows at every other step, a second input marks the step that counts, and the network gives
the bit after the last step. Measured with 8 hidden units, Adam at 0.01, clipping at 1, and up to 400 batches of 16
sequences. Each cell shows the seeds that reached 99 % (median batches):

| Cell | Gate bias | 30 steps | 60 steps | 100 steps |
|---|---|---|---|---|
| `RNN` | — | 4/5 (70) | 2/5 (100) | 2/5 (400) |
| `GRU` | 1 | 5/5 (100) | 0/5 | 0/5 |
| `GRU` | 3 | 5/5 (70) | 5/5 (70) | 5/5 (100) |
| `LSTM` | 1 | 5/5 (40) | 2/5 (160) | 0/5 |
| `LSTM` | 3 | 5/5 (40) | 5/5 (50) | 3/5 (50) |
| `LSTMPeepHole` | 3 | 5/5 (30) | 5/5 (40) | 5/5 (40) |

A gate bias of 1 is the usual default and lets the network forget quickly. For memories over more than about 30
steps, start the gates more open: at 3 the gated cells reach 100 steps, while the plain RNN stays unreliable.

On 4 cores, with 64 inputs, 128 hidden units, 10 soft-max outputs and sequences of 100 steps:

| Cell | Parameters | Forward | Forward and training | Batch of 32 (per sequence) |
|---|---|---|---|---|
| `RNN` | 25,994 | 0.57 ms | 1.27 ms | 23.3 ms (0.73 ms) |
| `GRU` | 75,402 | 1.22 ms | 3.12 ms | 49.5 ms (1.55 ms) |
| `LSTM` | 100,106 | 1.83 ms | 3.94 ms | 67.0 ms (2.09 ms) |

`LSTM`, `LSTMPeepHole` and `GRU` layers cannot be put into `BuildFFN`; it throws and points to `BuildRecurrent`.
Recurrent networks save and load with `ModelSerializer` (see [Saving and loading](#saving-and-loading)) and export
to ONNX with `OnnxExporter.ExportRecurrent` (see [ONNX export](#onnx-export)); they cannot be compacted or put into
nested networks yet, and a network must not be used by several threads at once (`TrainBatch` uses its own copies).

## Neuron network

`NetworkFactory.BuildFFN` builds a classic fully connected network out of
neuron objects connected by synapses. Inputs pass through the input layer's
activation (`ActivationTypes.Identity` leaves them unchanged), every hidden
and output neuron sums its weighted inputs and activates, bias neurons feed a
constant 1 into the next layer, and `Backpropagate(targets)` feeds
`value - target` back through the graph, updating every synapse with its own
optimizer. `InputGradients` exposes the gradient at the inputs afterwards, so a
network can sit inside a larger model.

```csharp
INetwork network = NetworkFactory.BuildFFN(new NetworkSettings
{
    IdentityGenerator = new IncrementalGenerator(),
    LossType = LossFunctionTypes.Squared,
    InputSettings = new InputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Identity, HasBiasNeuron = true },
    OutputSettings = new OutputLayerSettings { NeuronsCount = 1, ActivationType = ActivationTypes.Sigmoid }
}, new RecurrentLayerSettings
{
    NeuronsCount = 8,
    LayersCount = 1,
    CellType = NeuronType.Normal,
    PrevLayerConnectionType = LayerConnectionType.FullyConnected,
    ActivationType = ActivationTypes.Sigmoid,
    HasBiasNeuron = true
});

Quad[] output = network.Propagate(0, 1);
Quad loss = network.Backpropagate(1);
```

### Matrix networks

`NetworkFactory.BuildMatrixFFN` takes the same settings and builds the same network with one weight matrix per
layer instead of neuron and synapse objects. With the same `Seed` it starts from the same weights and trains
bit-identically, so it is a drop-in replacement whenever the hidden layers are fully connected layers of normal
neurons. `NetworkFactory.ToMatrix` converts an existing network, together with the state of optimizers such as Adam, so a
converted network trains on exactly as the original would have.
Matrix networks save, load, export to ONNX and compact like the neuron network.

```csharp
IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(settings, hiddenLayerSettings);
foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
```

| 784-256-256-10 | Neuron network | Matrix network |
|---|---|---|
| Memory, plain gradient descent | 18.8 MB (70 B per weight) | 1.1 MB (4 B per weight) |
| Memory, Adam | 33.7 MB (125 B per weight) | 3.2 MB (12 B per weight) |
| One training step, Adam | 57 ms | 3.9 ms |
| One propagation | 22 ms | 0.4 ms |

### Partial inputs

Feed-forward networks (`BuildFFN`), matrix networks and graph networks also propagate when only some inputs have a
value, through `PropagatePartial` (`IPartialInputNetwork`, also an extension method on `INetwork`). Give one value per
input with `null` for a missing one, or the values you have by input index:

```csharp
Quad[] output = network.PropagatePartial(new Quad?[] { 0.7f, null, -1.5f, null });
Quad[] same = network.PropagatePartial(new Dictionary<int, Quad> { [0] = 0.7f, [2] = -1.5f });

// or let missing inputs take a default, such as the mean of the training data
Quad[] filled = network.PropagatePartial(new Quad?[] { 0.7f, null, -1.5f, null }, defaults: means);

network.Backpropagate(targets);    // trains as usual
```

A missing input is silent: its neuron gives exactly 0, without normalization or activation, so its connections deliver
nothing and the network computes as if the input had no connections. That is not the same as passing 0, which a
sigmoid input or normalization turns into a signal. Every input neuron still fires, so neurons that wait for all their
inputs fire as usual and nothing is left half collected for the next propagation. After a partial propagation,
backpropagation trains as usual: the weights of a silent input get no gradient, and its input gradient is 0. With
`defaults`, a missing input takes its default value, which is normalized and activated like any value. The tests check
that a silent input is the same as removing its connections, that neuron and matrix networks agree, that partial and
full propagations do not disturb each other, and the gradients against finite differences.

Compact graph networks (from `NetworkCompactor.Compact` of these networks, and `NetworkCompactor.CompactGraph`, which
NEAT uses to evaluate genomes) support partial inputs too (`ICompactPartialInputNetwork`, also extension methods on
`ICompactNetwork`), with the same meaning and the same outputs as the network they were made from. Besides the
`Quad?[]` and dictionary forms they take a span of values with a span of flags, which allocates nothing, and batches:

```csharp
ICompactNetwork compact = NetworkCompactor.Compact(network);
Quad[] output = compact.PropagatePartial(new Quad?[] { 0.7f, null, -1.5f, null });

var fast = (ICompactPartialInputNetwork)compact;
fast.PropagatePartial(inputs, present, outputs);                 // the values of missing inputs are ignored
float[][] results = fast.PropagatePartialBatch(samples, flags);  // on several threads
```

A missing input's column is 0, so its weights add nothing, with 16-bit and 8-bit weights, after pruning and after
saving and loading. Compact convolutional networks and compact transformers need every input.

## Networks of networks

`NetworkFactory.BuildNested` builds a network whose nodes are whole networks: every node takes a vector, gives a
vector, and passes it to the nodes that read it. A node joins the vectors it receives one after the other
(`NodeCombination.Concatenate`) or adds them up (`NodeCombination.Sum`). Node 0 (`NestedNetworkSettings.InputNode`)
is the input of the whole network, and the output is the outputs of the listed nodes one after the other.

```csharp
IMatrixNetwork encoder = NetworkFactory.BuildMatrixFFN(encoderSettings, hidden);          // 16 -> 24
IVectorNetwork attention = NetworkFactory.AsVectorNetwork(transformer, sequenceLength: 4);  // 4 tokens of 6 -> 4 tokens of 6
INestedNetwork inner = NetworkFactory.BuildNested(innerSettings);                           // a network of networks itself

INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
{
    InputSize = 16,
    Nodes =
    {
        new NestedNode(1, encoder, NestedNetworkSettings.InputNode),
        new NestedNode(2, attention, 1),
        new NestedNode(3, inner, 2, NestedNetworkSettings.InputNode),                      // 24 + 16 values
    },
    Outputs = { 3 }
});

foreach (LearningRateOptimizer optimizer in network.Optimizers) optimizer.LearningRate = 0.01f;
network.Propagate(input);
network.Backpropagate(target);   // trains the networks of all nodes together
```

A node can hold any `IVectorNetwork`: matrix, neuron, graph, convolutional and nested networks are vector networks,
and `AsVectorNetwork` turns a transformer into one for sequences of a fixed length, so nested networks nest to any
depth. Backpropagation visits the nodes in reverse order, adds up the gradients from every node that reads a node,
and hands them to `BackpropagateGradient` of the network inside, which trains it and returns the gradient of its
inputs (through the normalization and soft-max of the inner network). Any class implementing `IVectorNetwork` can be
a node too. Rules: the nodes must not form a cycle, every node needs its own network, and nodes that feed no output
are left out. Nested networks save and load with `NetworkSerializer` when every node can be saved (transformers
cannot yet); they export to ONNX when every node can (transformer nodes cannot), and cannot be compacted yet.

### Variational autoencoders

A variational autoencoder (Kingma and Welling 2014) learns to describe every input with a few latent values that
follow N(0, 1), so new data can be generated by decoding random latent vectors. The encoder gives a mean μ and a
log-variance ln σ² for each latent value, the sampler passes z = μ + σ · ε on with fresh noise ε from N(0, 1) for
every sample (the reparameterization trick, which lets the gradient reach μ and σ), and the decoder turns z back
into the input. Training minimises the reconstruction loss plus β times the Kullback-Leibler divergence
KL = ½ Σ (μ² + σ² − ln σ² − 1), which pulls the latent values towards N(0, 1).

`NetworkFactory.BuildVariationalAutoencoder` builds it as a nested network of the encoder, a sampler and the decoder;
the encoder and the decoder are any vector networks:

```csharp
IVariationalAutoencoder vae = NetworkFactory.BuildVariationalAutoencoder(new VariationalAutoencoderSettings
{
    Encoder = encoder,                            // 784 inputs -> 2 · 16 outputs (identity activation): means, then log-variances
    Decoder = decoder,                            // 16 latent values -> 784 outputs (sigmoid activation)
    LossType = LossFunctionTypes.BinaryCrossEntropy,
    Beta = 1,
    Seed = 1,                                     // of the noise
});

foreach (Quad[] image in images) vae.Train(image);  // the input is its own target; returns the loss

(Quad[] mean, Quad[] logVariance) = vae.Encode(image);
Quad[] reconstruction = vae.Reconstruct(image);  // through the means, without noise
Quad[] newImage = vae.Generate();               // decoded from a random latent vector
Quad[] blend = vae.Decode(latent);              // from any latent vector, e.g. between two encoded images
```

β weighs the divergence: 1 for a plain VAE, more for a β-VAE whose latent values are more independent, less for
sharper reconstructions. The divergence is divided by the number of outputs n, as the loss functions marked "mean"
divide the reconstruction loss, so with those losses and β = 1 training minimises the negative evidence lower bound of
the paper divided by n; with a loss that adds up over the outputs (`Squared`, `CrossEntropy`) use β · n for the same
balance. A denoising VAE propagates the noisy input and backpropagates the clean one:
`vae.Propagate(noisy); vae.Backpropagate(clean);`. The VAE saves and loads as a VAE; the noise of a loaded one is new.

The sampler alone is `NetworkFactory.BuildLatentSampler(latentSize, kullbackLeiblerWeight)`, a node without weights
for nested networks of any shape, for example a VAE whose latent values also feed a classifier, trained on the image
and its label together:

```csharp
INestedNetwork network = NetworkFactory.BuildNested(new NestedNetworkSettings
{
    InputSize = 784,
    Nodes =
    {
        new NestedNode(1, encoder, NestedNetworkSettings.InputNode),
        new NestedNode(2, NetworkFactory.BuildLatentSampler(16, 1f / 794), 1),
        new NestedNode(3, decoder, 2),       // 16 -> 784, the image
        new NestedNode(4, classifier, 2),    // 16 -> 10, the label
    },
    Outputs = { 3, 4 },
    LossType = LossFunctionTypes.BinaryCrossEntropy,
});
network.Propagate(image);
network.Backpropagate(image.Concat(oneHotLabel).ToArray());
```

The nested network trains one sample at a time. Convolutional networks can be the encoder and, with transposed
convolutions and `OutputDimension = 0`, the decoder (see "Transposed convolutions and image decoders").

The tests check the sampler's distribution, its divergence and its gradients against finite differences, and that a VAE learns data on a curve: reconstructions within a mean
squared error of 0.003, latent means centred on 0, generated samples about 600 times closer to the curve than
random vectors (the test asks for 5), and a larger β giving a smaller divergence.

### Mixture of experts

`NetworkFactory.BuildMixtureOfExperts` combines a gate network with expert networks of any kind (matrix, graph, KAN,
convolutional, nested, even another mixture). For every input the gate's soft-max picks the `ExpertsPerInput` best
experts, which run on the input, and the output is the sum of their outputs weighted by their gates, with the same
top-k rules as the transformer's experts. Only the chosen experts propagate and learn: experts add parameters without
adding work per input.

```csharp
IMixtureOfExpertsNetwork moe = NetworkFactory.BuildMixtureOfExperts(new MixtureOfExpertsSettings
{
    Gate = NetworkFactory.BuildMatrixFFN(routerSettings),      // 16 inputs -> 4 scores, identity outputs, no hidden layer
    Experts = { expert0, expert1, expert2, expert3 },          // 16 inputs -> 3 outputs each
    ExpertsPerInput = 1,
    LoadBalancingWeight = 0.01f,
    LossType = LossFunctionTypes.MeanSquared,
});

moe.Propagate(input);
moe.Backpropagate(target);
IReadOnlyList<int> chosen = moe.LastExperts;                  // and LastGates, ExpertUsage, LastLoadBalancingLoss
```

The network trains one input at a time, so the shares fᵢ of its load balancing loss are running averages over about
the last 100 inputs. It is an `INetwork` and an `IVectorNetwork`: it saves and loads (also inside nested networks)
when the gate and the experts can, sits inside nested networks and exports to ONNX; it cannot be compacted yet.
The tests check the gradients against finite differences, that only the chosen experts learn, that the gate learns to
send two regions of the input with different rules to different experts (99% of the inputs go to an expert of their
own region), and that load balancing spreads the inputs again when the gate starts out sending all of them to one
expert (that expert's share falls from 100% to 39%).

## Generative models: GANs and diffusion

Besides variational autoencoders (see "Variational autoencoders" above), the library builds two families of
generative models from its matrix and convolutional networks: generative adversarial networks and denoising diffusion
models. Both draw their random numbers from a seed of their own, train on whole batches with the networks' optimizers
(on all processors for matrix and convolutional networks), and save and load with `ModelSerializer`.

### Generative adversarial networks

A GAN (Goodfellow et al. 2014) trains a generator, which turns random latent vectors into samples, against a
discriminator, which learns to tell generated samples from real ones. `NetworkFactory.BuildGan` takes both networks:
the generator reads `LatentSize` values (its input size) and gives a sample, the discriminator reads a sample and gives
one raw score, so its output layer has one neuron with the identity activation. A DCGAN for 28 × 28 images:

```csharp
IConvolutionalNetwork generator = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 64, InputHeight = 1, InputWidth = 1,                            // the latent vector
    Layers =
    {
        new DenseLayerSettings { NeuronsCount = 64 * 7 * 7, ActivationType = ActivationTypes.RELU },
        new ReshapeLayerSettings(64, 7, 7),
        new TransposedConvolutionLayerSettings { Filters = 32, KernelSize = 4, Stride = 2, Padding = 1 },          // 14 × 14
        new BatchNormalizationLayerSettings { ActivationType = ActivationTypes.RELU },
        new TransposedConvolutionLayerSettings { Filters = 1, KernelSize = 4, Stride = 2, Padding = 1,
                                                 ActivationType = ActivationTypes.HyperbolicTangens },          // 28 × 28 in [-1, 1]
    },
    OutputDimension = 0,
    OptimizerType = OptimizerTypes.Adam,
});
IConvolutionalNetwork discriminator = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 1, InputHeight = 28, InputWidth = 28,
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 32, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.LeakyRELU },
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 4, Stride = 2, Padding = 1, ActivationType = ActivationTypes.LeakyRELU },
    },
    OutputDimension = 1,                                                            // one score, identity activation
    OptimizerType = OptimizerTypes.Adam,
});

IGenerativeAdversarialNetwork gan = NetworkFactory.BuildGan(new GanSettings
{
    Generator = generator,
    Discriminator = discriminator,
    LossType = GanLossType.NonSaturating,          // the default
    LatentDistribution = LatentDistribution.Normal,
    GeneratorLearningRate = 0.0001f,               // two time-scale update rule: separate rates (and optimizers)
    DiscriminatorLearningRate = 0.0004f,
    DiscriminatorSteps = 1,                        // discriminator steps per generator step
    RealLabelSmoothing = 0.1f,                     // real samples are labelled 0.9
    Seed = 1,
});

IReadOnlyList<GanEpochResult> history = gan.Fit(images, new GanTrainingOptions
{
    Epochs = 20,
    BatchSize = 64,
    EpochCompleted = epoch =>
    {
        Console.WriteLine($"{epoch.Epoch}: D {epoch.DiscriminatorLoss}, G {epoch.GeneratorLoss}");
        return true;                               // false stops training
    },
});

Quad[][] fakes = gan.Generate(16);                 // from new latent vectors
Quad[] image = gan.Generate(gan.SampleLatent());   // or from a latent vector of your own
Quad score = gan.Discriminate(image);              // the raw output of the discriminator
```

`Fit` makes every batch a discriminator step and every `DiscriminatorSteps`-th one is followed by a generator step on as
many samples; `TrainDiscriminator(real)` and `TrainGenerator(count)` are the single steps for loops of your own, and
both return the loss before the step. A discriminator step trains on the real batch and as many generated samples
together, with the generator unchanged. A generator step passes every generated sample through a training replica of
the discriminator that shares its weights but only collects gradients, which are thrown away: the gradient of the
generator loss with respect to the sample reaches the generator, and the discriminator's weights, optimizer moments and
step counts and its batch normalization averages stay exactly as they were. That is why the discriminator must be a
matrix or convolutional network (or a nested network of those); the generator can be any vector network. Generating,
discriminating and sampling use the networks in their current training mode, so set `Training = false` on networks
with dropout or batch normalization before generating for inference.

The losses (d is the raw score of the discriminator):

| `GanLossType` | Discriminator | Generator |
| --- | --- | --- |
| `NonSaturating` (default) | softplus(−d_real) + softplus(d_fake), the binary cross entropy of logits | −ln σ(d_fake) |
| `Minimax` | as `NonSaturating` | ln(1 − σ(d_fake)), the original game, whose gradient vanishes early |
| `LeastSquares` | ½ (d_real − 1)² + ½ d_fake² | ½ (d_fake − 1)² |
| `Hinge` | max(0, 1 − d_real) + max(0, 1 + d_fake) | −d_fake |
| `Wasserstein` | d_fake − d_real, weights clipped to ±`WeightClip` after every step | −d_fake |

Each term is the mean over its samples. Label smoothing replaces the real label 1 by 1 − smoothing in the first three
losses. For the Wasserstein GAN use several critic steps per generator step (`DiscriminatorSteps = 5`) and RMSprop. The
gradient penalty of WGAN-GP is not available: it needs the gradient of the critic's input gradient with respect to its
weights (double backpropagation), which the networks do not compute.

A conditional GAN (Mirza and Osindero 2014) sets `Classes`: the generator then reads the latent vector followed by the
one-hot label (its input size is `LatentSize + Classes`), and the discriminator the sample followed by the label, every
one-hot value once for a vector, or as a whole extra channel of a convolutional discriminator whose input has `Classes`
more channels than the images:

```csharp
IGenerativeAdversarialNetwork conditional = NetworkFactory.BuildGan(new GanSettings
{
    Generator = generator,                          // InputChannels = 64 + 10
    Discriminator = discriminator,                  // InputChannels = 1 + 10, every label value fills a 28 × 28 channel
    Classes = 10,
});
conditional.Fit(images, new GanTrainingOptions { Epochs = 20 }, labels);   // labels: 0 to 9, one per image
Quad[][] sevens = conditional.Generate(8, label: 7);
```

```csharp
ModelSerializer.Save(gan, "gan.annm", new SaveOptions { OptimizerState = true });
IGenerativeAdversarialNetwork resumed = ModelSerializer.LoadGan("gan.annm");
```

The file holds both networks, the settings and the position of the random numbers, so with `OptimizerState` the loaded
GAN generates and trains on exactly like the saved one. The tests compare the generator and discriminator steps of
every loss (with label smoothing, and conditional) with finite differences through the discriminator, check that the
generator steps leave the discriminator's weights and optimizer state untouched and the discriminator steps the
generator's, that the gradient through a convolutional discriminator with batch normalization matches finite
differences, that a Wasserstein critic stays clipped, and that a GAN learns N(2, 0.5²) from a generator starting far
from it (mean within 0.2, deviation within 0.15, the discriminator loss near 2 ln 2 at the end), in about a second.

### Diffusion models

A denoising diffusion model (DDPM, Ho et al. 2020) adds Gaussian noise to the data over T steps,
x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε, and trains a denoiser to predict the noise ε from x_t and t; sampling starts from pure noise
and removes it step by step. `NetworkFactory.BuildDiffusion` wraps a denoiser that reads the noisy sample followed by
the sinusoidal embedding of the step (`TimeEmbeddingSize` values) and gives the prediction, as many values as the
sample:

```csharp
IMatrixNetwork denoiser = NetworkFactory.BuildMatrixFFN(new NetworkSettings
{
    InputSettings = new InputLayerSettings { NeuronsCount = 2 + 16, HasBiasNeuron = true, ActivationType = ActivationTypes.Identity },
    OutputSettings = new OutputLayerSettings { NeuronsCount = 2, ActivationType = ActivationTypes.Identity, OptimizerType = OptimizerTypes.Adam },
    LossType = LossFunctionTypes.MeanSquared,
},
new RecurrentLayerSettings { NeuronsCount = 64, LayersCount = 3, ActivationType = ActivationTypes.SWISH, HasBiasNeuron = true, OptimizerType = OptimizerTypes.Adam });

IDiffusionModel model = NetworkFactory.BuildDiffusion(new DiffusionSettings
{
    Denoiser = denoiser,                          // 2 values of the sample + 16 of the step -> 2
    Steps = 1000,
    Schedule = NoiseScheduleType.Linear,          // β from BetaStart 10⁻⁴ to BetaEnd 0.02; or Cosine (Nichol and Dhariwal)
    TimeEmbeddingSize = 16,
    Prediction = DiffusionPrediction.Noise,       // ε; or Velocity (v = √ᾱ ε − √(1 − ᾱ) x₀) or Sample (x₀)
    Seed = 1,
});
foreach (LearningRateOptimizer optimizer in denoiser.Optimizers) optimizer.LearningRate = 0.001f;

IReadOnlyList<DiffusionEpochResult> history = model.Fit(points, new DiffusionTrainingOptions { Epochs = 200, BatchSize = 128 });

Quad[][] samples = model.Sample(500);                       // DDPM: ancestral sampling over all 1000 steps
Quad[][] quick = model.SampleDdim(500, steps: 50, eta: 0);  // DDIM: 50 steps, deterministic for η = 0
```

Every training step (`TrainBatch`, which `Fit` calls once per batch) draws a step t uniformly and a noise ε for every
sample and minimises the mean squared error of the prediction. `model.Schedule` gives β, α, ᾱ and the posterior
variances β̃_t = β_t (1 − ᾱ_(t−1)) / (1 − ᾱ_t) of every step; `AddNoise` draws from q(x_t | x₀) and `PredictNoise`
returns the denoiser's ε for x_t (converted from v or x₀). DDPM samples x_(t−1) from the posterior mean of the
predicted x̂₀ with the variance β̃_t; DDIM (Song et al. 2021) visits `steps` evenly spaced steps ending at the last,
with η between 0 (deterministic) and 1 (as much noise as DDPM: η 1 over every step is DDPM exactly). `SampleClip`
clips x̂₀ while sampling, as for images scaled to [−1, 1]; set it with the cosine schedule, whose last β of 0.999 makes
the first sampling steps divide by small numbers. With a short schedule raise `BetaEnd` so that ᾱ_T is still near 0
(for example 0.2 for 50 steps). v-prediction gives DDIM with few steps a better estimate of x₀ at high noise.

For images, use a convolutional denoiser whose output is the image (`OutputDimension = 0`): every value of the step
embedding (and of the label) becomes a constant extra input channel, so its input has `TimeEmbeddingSize` (+ `Classes`)
more channels than the images and its convolutions see the step everywhere:

```csharp
IConvolutionalNetwork imageDenoiser = NetworkFactory.BuildConvolutional(new ConvolutionalNetworkSettings
{
    InputChannels = 1 + 16, InputHeight = 28, InputWidth = 28,       // the noisy image and 16 channels of the step
    Layers =
    {
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.SWISH },
        new ConvolutionLayerSettings { Filters = 64, KernelSize = 3, Padding = 2, Dilation = 2, ActivationType = ActivationTypes.SWISH },
        new ConvolutionLayerSettings { Filters = 1, KernelSize = 3, Padding = 1, ActivationType = ActivationTypes.Identity },
    },
    OutputDimension = 0,                                             // the 784 values of the predicted noise
    OptimizerType = OptimizerTypes.Adam,
});
```

A U-Net (see [Skip connections and U-Net](#skip-connections-and-u-net)) is the usual denoiser for images. With
`ConditioningChannels` set to the embedding channels, every level of the U-Net reads the step (and label) embedding
again at its own resolution, not only the first convolution:

```csharp
IConvolutionalNetwork unetDenoiser = NetworkFactory.BuildUNet(new UNetSettings
{
    InputChannels = 1 + 16, ConditioningChannels = 16,               // the noisy image and 16 channels of the step
    InputHeight = 32, InputWidth = 32,
    OutputChannels = 1,                                              // the predicted noise of the image
    BaseFilters = 32, Depth = 3,
    Normalization = UNetNormalization.Group, ActivationType = ActivationTypes.SWISH,
    AttentionLevels = 1,                                             // self-attention at the bottleneck
});
```

Denoisers that keep the resolution (with dilated convolutions to see further, or residual blocks) work as well. The
embedding enters as constant channels that the U-Net concatenates at every level, not as the learned projection
added inside every residual block of the U-Nets of Ho et al.; the convolution after each concatenation learns that
projection, per level.

A conditional model sets `Classes`; the denoiser then also reads the one-hot label. Training drops the label with the
probability `ConditionDropout` (0.1), so the same denoiser learns the unconditional prediction too, and sampling with a
label and a guidance scale w uses classifier-free guidance (Ho and Salimans 2022), ε = ε_uncond + w (ε_cond − ε_uncond):

```csharp
model.Fit(images, new DiffusionTrainingOptions { Epochs = 50 }, labels);
Quad[][] threes = model.SampleDdim(16, steps: 50, label: 3, guidanceScale: 3);
Quad[][] any = model.Sample(16);                             // no label: the unconditional prediction

ModelSerializer.Save(model, "diffusion.annm", new SaveOptions { OptimizerState = true });
IDiffusionModel loaded = ModelSerializer.LoadDiffusion("diffusion.annm");
```

The file holds the denoiser, the schedule and conditioning settings and the position of the random numbers. The tests
check the linear and cosine schedules against their closed forms, the moments of the forward noising, that with the
exact noise of a single point DDPM and DDIM (also stochastic) give back that point, that with the exact noise
predictor of a Gaussian both sample its mean and deviation, that DDIM with η 1 over every step equals DDPM, the
conversions from v and x₀ and the guidance formula, that ε- and v-prediction models learn N(2, 0.5²) (DDPM samples
within 0.15 of the mean and 0.1 of the deviation, about a second each), that guidance follows the label of a two-class
mixture, that a convolutional denoiser trains, samples and saves and loads with its optimizer state, and that a
diffusion model with a U-Net denoiser (x₀-prediction, conditioning at every level) learns two 8 × 8 images of
squares in about two seconds: DDIM samples agree with one of them on more than 90 % of the pixels, both come up, and
the model saves and loads.

## Restricted Boltzmann machines

`NetworkFactory.BuildRestrictedBoltzmannMachine` builds a restricted Boltzmann machine (RBM): an energy-based model
E(v, h) = −bᵀv − cᵀh − vᵀWh of visible units v and binary hidden units h, with one weight matrix that works in both
directions and no connections within a group. It learns the distribution of its data without labels, generates new
samples, fills in missing values, scores inputs by their free energy, and gives features for other networks.

```csharp
IRestrictedBoltzmannMachine rbm = NetworkFactory.BuildRestrictedBoltzmannMachine(new RestrictedBoltzmannMachineSettings
{
    VisibleCount = 784,
    HiddenCount = 128,
    VisibleType = VisibleUnitType.Binary,   // or Gaussian (variance 1) for standardized real values
    GibbsSteps = 1,                         // CD-1
    PersistentChains = 0,                   // more for persistent contrastive divergence
    OptimizerType = OptimizerTypes.Momentum,
    Seed = 1,
});
foreach (LearningRateOptimizer optimizer in rbm.Optimizers) optimizer.LearningRate = 0.1f;

for (int epoch = 0; epoch < 50; epoch++) rbm.TrainBatch(images);   // returns the reconstruction error

Quad[] features = rbm.HiddenProbabilities(image);   // p(h = 1 | v)
Quad[] reconstruction = rbm.Reconstruct(image);
Quad energy = rbm.FreeEnergy(image);                // lower = more likely: anomaly scores
Quad[] sample = rbm.Generate(steps: 100);           // a Gibbs chain from random values
Quad[] completed = rbm.FillIn(partialImage);        // Quad?[]: known values stay clamped, null ones are sampled
```

Training follows Hinton's practical guide: contrastive divergence (CD-k) starts the negative phase at every sample and
uses visible probabilities with sampled hidden states, persistent contrastive divergence keeps fantasy chains running
between updates, and the updates go through the usual optimizers. As a vector network the machine maps visible values to
hidden probabilities and backpropagates like a sigmoid layer, so machines trained one after the other on each other's
hidden probabilities stack into a deep belief network that fine-tunes as a whole, for example in a nested network with
a classifier on top. Machines save and load (persistent chains start afresh), also inside nested networks; they cannot
be compacted or exported to ONNX.

The tests compare small machines with sums over every state: the free energy and the hidden probabilities, and the
gradient of the log-likelihood, which persistent chains estimate almost exactly (cosine 0.999) and CD-1 in nearly the
same direction (cosine 0.91). A machine of 16 hidden units learns the 14 bars-and-stripes patterns of 3 × 3 pixels (99%
of its probability on them, against 3% before training), 197 of 200 generated samples are bars or stripes, and it
completes a pattern from its first row. Gaussian machines learn real-valued clusters, and two stacked machines with a
classifier fine-tune into a deep belief network that tells bars from stripes.

## Self-organizing maps

`NetworkFactory.BuildSelfOrganizingMap` builds a Kohonen self-organizing map: a grid of nodes, each with a prototype
vector, that learns without labels to place similar inputs on neighbouring nodes. Training finds the best-matching unit
(the nearest prototype) of every input and moves it and its grid neighbours towards the input, with a neighbourhood
radius and a learning rate that shrink over training, so the map keeps the shape of the data: for clustering,
visualizing high-dimensional data in two dimensions, and vector quantization.

```csharp
ISelfOrganizingMap map = NetworkFactory.BuildSelfOrganizingMap(new SelfOrganizingMapSettings
{
    InputSize = 3, Width = 20, Height = 15,
    Topology = SomTopology.Hexagonal,           // or Rectangular
    Toroidal = false,                           // wrap around at the edges
    Neighborhood = SomNeighborhood.Gaussian,    // or Bubble
    Initialization = SomInitialization.Linear,  // along the data's two main directions, or Random
    Seed = 1,
});

map.TrainBatch(data, epochs: 30);     // batch SOM: deterministic, no learning rate, on all processors
// or map.Train(data, epochs: 30);    // online Kohonen training

int node = map.BestMatchingUnit(x);   // map.Coordinates(node), map.Propagate(x) = (x, y) on the grid
Quad fit = map.QuantizationError(data);
Quad order = map.TopographicError(data);
Quad[] u = map.UMatrix();             // high values mark the borders between clusters

map.Label(data, labels);              // every node takes the most common label of its samples
int label = map.Classify(x);
```

The neighbourhood is e^(−d²/2σ²) or a bubble of radius σ over grid distances, with 4 neighbours per node on a
rectangular grid and 6 on a hexagonal one, and the shortest way around on a torus. Radius and learning rate decay
exponentially or linearly between their first and last values (`InitialRadius` 0 means half the larger side of the
grid). Maps save and load with their labels and work in native builds; they are not trained by backpropagation and
cannot be compacted or exported to ONNX.

The tests check the grids, that the best-matching unit is the nearest prototype, and that an 8 × 8 map unfolds over
uniform data online and in batches (topographic error 0.006 and 0.02, neighbouring prototypes four times closer than
average), that a toroidal chain goes around ring-shaped data, that labelled nodes classify four clusters of colours
and the U-matrix is four times higher at their borders, and that the linear start lies in the main plane of the data.

## Hopfield networks

Hopfield networks are associative memories: they store patterns and, given a noisy or partial version, return the
stored pattern nearest to it.

**Classic** (`NetworkFactory.BuildHopfieldNetwork`, Hopfield 1982): units of −1 and 1, every one connected to every
other by a symmetric weight and none to itself. Patterns are stored in one go (Hebb's rule W += ppᵀ / N, or Storkey's
rule, which fits more), and recall updates the units until they settle in a minimum of the energy E = −½ sᵀWs.
Asynchronous recall (one unit at a time, random order) never raises the energy and always settles; synchronous recall
updates all units at once and can swing between two states, which the result reports.

```csharp
IHopfieldNetwork memory = NetworkFactory.BuildHopfieldNetwork(new HopfieldNetworkSettings
{
    Size = 100, LearningRule = HopfieldLearningRule.Storkey, Update = HopfieldUpdate.Asynchronous
});
memory.Store(patterns);                                   // values above 0 count as 1, the others as -1

HopfieldRecall recall = memory.Recall(noisyPattern);      // State, Converged, Sweeps, Energy
HopfieldRecall completed = memory.Recall(partialPattern); // Quad?[]: known units stay clamped
```

**Modern** (`NetworkFactory.BuildModernHopfieldNetwork`, Ramsauer et al. 2020): a dense associative memory of
real-valued patterns X that retrieves with ξ ← Xᵀ softmax(β X ξ), the update of attention. It stores exponentially many
patterns in their size, usually retrieves in one step, and every step lowers its energy −lse(β, Xξ) / β + ½ ξᵀξ.
`Attention(query)` shows which stored patterns a query matches; β sets how sharply.

**Trainable Hopfield layer** (`NetworkFactory.BuildHopfieldLayer`): a vector network whose output is the retrieval
Vᵀ softmax(β X ξ) from stored patterns X that learn by backpropagation, with values V = X or values of their own
(`OutputSize`), for example as a learned memory or prototype layer inside a nested network.

All three save and load and work in native builds; they cannot be compacted or exported to ONNX, and the two memories
store patterns instead of training by backpropagation. The tests check the Hebbian weights, that asynchronous recall
never raises the energy and synchronous recall can swing, recall from 15% noise and from half the units, and the
capacity of 100 units: Hebb's rule recalls 10 of 10 patterns but at most 8 of 20 (it breaks down near 0.14 N),
Storkey's rule recalls 20 of 20, and a modern network recalls at least 195 of 200 patterns from 20% noise. Modern
retrieval matches the attention update computed directly and lowers the energy step by step; the layer's gradients
match finite differences, and it learns to classify four clusters with one stored pattern per cluster.

## Spiking networks

A spiking neuron sends no numbers, only spikes: it adds the weights of the synapses whose source fired to its membrane
potential and fires when the potential reaches a threshold. Information is carried by how often neurons fire, and a
silent neuron costs no work. ANN.Net simulates spiking networks in discrete time steps with their own classes: the
synapses of the neuron networks wait every propagation until all inputs have delivered a value, which is the opposite
of sparse spikes, and their neurons forget everything between propagations, while a membrane potential has to last
from step to step. `SpikingSynapse` (source, target, weight) is stored in flat arrays grouped by source, 8 bytes per
synapse; a spike reads its source's weights one after another and adds them with SIMD when they go to consecutive
neurons, as in a fully connected layer. A synapse into a later layer delivers in the same step, a synapse within a
layer or back to an earlier one in the next step.

Every layer has a spike function, an `ISpikingActivation`, which can be replaced with `SetActivation`:

| Spike function | Fires for a constant input current c | Counterpart |
|---|---|---|
| `IntegrateAndFireActivation` | max(0, c) / threshold spikes per step; with `leak` below 1 a leaky integrate-and-fire neuron | ReLU |
| `SignedIntegrateAndFireActivation` | c / threshold spikes for c > 0, slope · c / threshold negative spikes for c < 0 | leaky ReLU (slope 1: identity) |
| `SigmoidRateActivation` | sigmoid(gain · c) spikes per step, the average input since the start | sigmoid (gain 2: tanh) |
| `PoissonActivation` | a random spike with probability \|c\| | random input encoding |

Integrate-and-fire neurons also take `resetToZero` (instead of subtracting the threshold) and `thresholdAdaptation`
(every spike raises the neuron's threshold, which decays by `adaptationDecay` per step). Any class implementing
`ISpikingActivation` can be a spike function.

### Train with ReLU or sigmoid, then convert

```csharp
IMatrixNetwork network = NetworkFactory.BuildMatrixFFN(settings, hidden);          // ReLU, leaky ReLU, identity, sigmoid or tanh
// ... train as usual ...

ISpikingNetwork spiking = SpikingNetworkConverter.Convert(network, new SpikingConversionOptions
{
    CalibrationInputs = trainingInputs.Take(500).ToList(),                          // float[] each
    TimeSteps = 16
});
float[] outputs = spiking.Propagate(input);                                          // about what network.Propagate computes
SpikingRun run = spiking.Run(input, timeSteps: 32);                                  // also counts spikes and synapse deliveries
```

`Convert` takes networks from `BuildFFN` (without recurrent connections), `BuildMatrixFFN` and `BuildGraph`;
`ConvertGraph` takes `GraphNetworkSettings` such as NEAT phenotypes. Every neuron becomes the spike function of its
activation. The calibration inputs normalize the inputs: each input is mapped onto [0, 1] (onto [-1, 1] with
`SignedInputs`) and fed every step as the current of an integrate-and-fire neuron, so an input of 0.25 fires every
fourth step. They also scale the weights so that the 99.9th percentile (`Percentile`) of every layer's activations
fires once per step. The outputs are read from the average input current of the output neurons and passed through the
original output activation and soft-max. Convolutional, nested and recurrent networks cannot be converted yet.

Measured with a 784-256-256-10 ReLU network (268,000 synapses) trained on 10 noisy prototypes, on one core:

| Time steps | Same class as the network | Output difference | Synapse deliveries | Time per input |
|---|---|---|---|---|
| 4 | 93 % | 0.22 | 0.9 × synapses | 71 µs |
| 8 | 100 % | 0.009 | 2.1 × | 187 µs |
| 16 | 100 % | 0.0008 | 4.3 × | 335 µs |
| 32 | 100 % | 0.0002 | 8.9 × | 679 µs |
| 64 | 100 % | 0.0001 | 18 × | 1,372 µs |
| compact network | | | 1 × (multiply and add) | 22.5 µs |

On a CPU a spiking network is therefore slower than a compact one, not faster: about a quarter of the neurons fire
in every step, every step repeats the work, and an addition costs a processor as much as a multiplication and
addition. Spiking networks save energy on neuromorphic chips, which spend power only on spikes. ReLU networks fire
least (a neuron with a negative input never fires), while sigmoid and tanh neurons fire about twice as often because
their zero is half the maximum rate. Time-to-first-spike coding needs far fewer spikes.

### Time-to-first-spike coding

```csharp
IFirstSpikeNetwork spiking = SpikingNetworkConverter.ConvertToFirstSpike(network, new SpikingConversionOptions
{
    CalibrationInputs = trainingInputs.Take(500).ToList(),
    TimeSteps = 256                                                                  // window of every layer
});
float[] outputs = spiking.Propagate(input);
IReadOnlyList<FirstSpike> spikes = spiking.GetLastSpikes();                         // neuron, step and sign of every spike
```

Here every neuron fires at most once: layer d fires in window d of W steps, and a neuron fires in step
round(W · (1 − |value| / scale)) of it, the larger its value the earlier; a value that rounds to 0 does not fire at
all. On a neuromorphic chip the spike switches on a constant current into every target that flows until the end of the
window, so a target receives weight · (W − step) / W; when its own window starts it has its whole input, and a ReLU
neuron fires when that input plus a rising ramp reaches its threshold. The simulation computes these spike steps
directly, one multiply-add per synapse of every neuron that fires, so the work does not grow with the window: a longer
window only gives finer values (1/W of every layer's scale) and a longer delay (`SpikingRun.TimeSteps`, one window per
layer). Neurons of any activation convert, also GELU and the like, with negative spikes for negative values.
`ConvertGraphToFirstSpike` converts graph settings such as NEAT phenotypes, connections that skip layers included.

The same 784-256-256-10 network, one core, best of 7 runs; once with 65 % of the inputs non-zero, once with 21 %
(as in handwritten digits):

| | Synapse deliveries | Time, 65 % non-zero | Time, 21 % non-zero |
|---|---|---|---|
| Rate coding, 16 steps | 4.3 × synapses | 335 µs | |
| First spike, window 16 (100 % same class) | 0.56 × / 0.25 × | 33 µs | 22 µs |
| First spike, window 256 | 0.59 × / 0.25 × | 38 µs | 23 µs |
| Compact network | the non-zero inputs | 22 µs | 11 µs |

Even a window of 4 steps gave the same classes, the outputs differing by 0.0002 on average. First-spike coding is 10
to 15 times faster than rate coding, but still about 1.5 to 2 times slower than the compact network: its saving is that
neurons with the value 0 cost nothing, and the compact network already skips zero inputs in its matrix products. What
is left is the bookkeeping of encoding every neuron's value as a spike step. Spikes therefore save processor time over
a dense network that multiplies zeros, not over one that skips them; their real advantage is on neuromorphic chips,
where first-spike coding needs the fewest spikes of all codings.

### Spiking networks of any topology

```csharp
ISpikingNetwork network = NetworkFactory.BuildSpiking(new SpikingGraphSettings
{
    Layers = { new SpikingGraphLayer(2), new SpikingGraphLayer(3, new IntegrateAndFireActivation(leak: 0.9f), learn: true), new SpikingGraphLayer(1) },
    Synapses = { new SpikingSynapse(0, 2, 0.8f), new SpikingSynapse(1, 3, 0.5f), new SpikingSynapse(0, 5, 1.2f), new SpikingSynapse(4, 4, 0.3f) },
    Bias = new[] { 0f, 0f, 0.1f, 0f, 0f, 0.05f },                                    // current per neuron and step
    Outputs = { 5, 4 },                                                              // neurons whose rates are the outputs
    TimeSteps = 40
});
```

Neurons are numbered across the layers, layer 0 holding the inputs, and a synapse may connect any two neurons except
into an input. A synapse into a later layer delivers in the same time step; one within a layer or back to an earlier
layer delivers in the next step, so cycles are allowed and give the network memory (a neuron exciting itself keeps
firing after its input made it fire once). NEAT.net builds the spiking networks of genomes this way.

### Learning with spike timing (STDP)

```csharp
// two neurons learn two patterns of 8 inputs (the setup of CompetingNeuronsLearnDifferentPatterns)
ISpikingNetwork network = NetworkFactory.BuildSpiking(new SpikingNetworkSettings
{
    InputCount = 8,                                                                 // inputs already in [0, 1]; else set InputScaling
    InputActivation = new PoissonActivation(seed: 0),
    TimeSteps = 40,
    Plasticity = new StdpOptions
    {
        PotentiationRate = 0.05f, DepressionRate = 0.03f,
        PotentiationTimeConstant = 4, DepressionTimeConstant = 4, IncomingWeightSum = 3
    },
    Layers =
    {
        new SpikingLayerSettings
        {
            NeuronsCount = 2, MinimumWeight = 0.2f, MaximumWeight = 0.5f, LateralInhibition = 3,
            Activation = new IntegrateAndFireActivation(leak: 0.9f, thresholdAdaptation: 0.05f, adaptationDecay: 0.999f)
        }
    }
});

for (int round = 0; round < 30; round++)
{
    network.Learn(first);                                                           // no labels
    network.Learn(second);
}
```

Spike-timing-dependent plasticity changes the synapses into layers with `Learn` set. When the target fires, a synapse
grows by `PotentiationRate` times its source's trace; when the source fires, it shrinks by `DepressionRate` times its
target's trace. A trace jumps by 1 at every spike of its neuron and decays with `PotentiationTimeConstant` or
`DepressionTimeConstant` steps, so sources that fire just before their target are strengthened and sources that fire
just after it are weakened. `SoftBounds` slows changes near `MinimumWeight` and `MaximumWeight`, and
`IncomingWeightSum` rescales each neuron's incoming weights after every input. STDP alone finds patterns but not
classes. Neurons that compete through `LateralInhibition` (the first to fire silence the others) and
`thresholdAdaptation` (frequent winners get harder to fire) learn different patterns: with the settings above, the two
neurons answered different patterns in 51 of 100 seeds before learning and in all 100 after it, each neuron's weights
from its own pattern ending up more than 12 times those from the other. The initial weights must differ (neurons with
equal weights receive the same input and stay identical), and random input spikes (`PoissonActivation`) keep two
neurons from reaching their thresholds in the same step and inhibiting each other equally. Larger inputs such as images need other
settings (thresholds, rates and weight sums grow with the number of inputs); label the learned neurons afterwards by
the class they answer most.

A spiking network keeps the state of its neurons, so one instance must not be used by several threads at once.
Spiking networks cannot be saved yet, and first-spike networks cannot learn with STDP.

## Splitting a neuron network across processes

`ANN.Net.Remote` runs the first layers of a neuron network in one process and
the remaining layers in another, connected through
[RPC.Library](https://github.com/xtremista89/RPC.Library) (checked out next to
this repository). Both processes describe the whole network the same way and
name the hidden layer whose outgoing synapses cross the wire. The head keeps
that layer's neurons; each of them gets a `RemoteSynapse`, a weightless axon
that sends the activation and receives the gradient. The tail is an ordinary
network whose identity input layer stands in for those neurons, so the weights
between the two layers live in the tail, and the whole boundary travels as one
message per propagation and one per backpropagation.

```csharp
NetworkSettings settings = /* input and output layers, as for BuildFFN */;
RecurrentLayerSettings[] hidden = { layer8, layer4 };   // two hidden layers

// process B: serve everything after hidden layer 0
INetwork tail = RemoteNetworkFactory.BuildTail(settings, hidden, boundaryLayer: 0);
using RemoteNetworkHost host = await RemoteNetworkHost.StartAsync(tail, new TcpTransport(), port: 8990);

// process A: the input layer and hidden layer 0, plus a remote synapse per neuron of that layer
SynapseConnection connection = await SynapseConnection.ConnectAsync(new TcpTransport(), "serverB", 8990);
using SplitNetwork network = RemoteNetworkFactory.BuildHead(settings, hidden, boundaryLayer: 0, connection);

network.SetLearningRate(0.1f);              // both sides
Quad[] output = network.Propagate(0, 1);    // outputs of the tail
Quad loss = network.Backpropagate(1);       // trains the tail, then the head
```

`SplitNetwork` is an `INetwork`, so training code does not change. The tail can
itself be a `SplitNetwork`, which chains three or more processes. The same
pieces work in one process with `new SynapseConnection(RemoteNetworkPart.Create(tail))`,
which is how the tests check the gradients without sockets.

### Breadth split: a run of layers shared by several machines

The depth cut leaves one side idle while the other computes. A breadth cut
spreads a run of hidden layers over several parts that each hold a slice of
every layer, so they are equally loaded and work on the same sample at the
same time; the price is one exchange of slices per layer. Each part keeps a
ghost identity neuron for every neuron the other parts own in the layer
before, so the weights stay where they are in one network, each in exactly one
part. Part 0 also coordinates: towards the stage in front it is an ordinary
remote part, behind it sits the tail (or the next section).

```csharp
// everybody: the same description; hidden layers 1 and 2 are shared by two parts
NetworkPartition partition = RemoteNetworkFactory.Partition(settings, hidden, firstLayer: 1, lastLayer: 2, parts: 2);

// machine 4: the tail behind the section
using RemoteNetworkHost tailHost = await RemoteNetworkHost.StartAsync(RemoteNetworkFactory.BuildTail(settings, hidden, 2), tcp, port: 8992);

// machine 2: part 0, coordinator; accepts part 1, connects to the tail, serves the section to the head
PartitionNode part0 = new PartitionNode(partition, 0);
await part0.StartAsync(tcp, new IPEndPoint(IPAddress.Any, 8991));
var toTail = await RemoteNetworkPeer.ConnectAsync(tcp, "machine4", 8992);
using PartitionCoordinator coordinator = new PartitionCoordinator(part0, toTail.Remote, toTail);
using RemoteNetworkHost sectionHost = await RemoteNetworkHost.StartAsync(coordinator, tcp, port: 8990);

// machine 3: part 1, connects to part 0 (parts with a higher index connect to the ones below)
PartitionNode part1 = new PartitionNode(partition, 1);
await part1.ConnectAsync(0, tcp, "machine2", 8991);

// machine 1: the head in front of the section
using SplitNetwork network = RemoteNetworkFactory.BuildHead(settings, hidden, 0, await SynapseConnection.ConnectAsync(tcp, "machine2", 8990));
```

`FourMachineSimulationTests` runs exactly this layout on four loopback
endpoints with random ports; `PartitionChainTests` runs it in one process with
`PartitionNode.ConnectInProcess`, which hops through the thread pool like the
messages would.

## Tokenizer

`NetworkFactory.BuildBpeTokenizer` builds a byte-level byte pair encoding
tokenizer behind the `ITokenizer` interface, so another tokenizer can be dropped
in later. The 256 byte values are the base vocabulary, which means any UTF-8 text
encodes without an unknown token and `Decode(Encode(text))` always returns the
original text. Merges never cross a word boundary (a word carries the whitespace
in front of it), and special tokens get the ids right after the bytes.

```csharp
ITokenizer tokenizer = NetworkFactory.BuildBpeTokenizer(new BpeTokenizerSettings
{
    VocabularySize = 1024,                       // 256 bytes + special tokens + learned merges
    MinimumPairFrequency = 2,                    // stop early when no pair repeats this often
    SpecialTokens = new List<string> { "<pad>", "<eos>" }
});

tokenizer.Train(lines);                          // IEnumerable<string>
int[] tokens = tokenizer.Encode("Здравей, свят!");
string text = tokenizer.Decode(tokens);
int endOfSequence = tokenizer.SpecialTokens["<eos>"];

// one-hot the ids to feed the transformer (InputDimension = tokenizer.VocabularySize)
Quad[][] sequence = new Quad[tokens.Length][];
for (int t = 0; t < tokens.Length; t++)
{
    sequence[t] = new Quad[tokenizer.VocabularySize];
    sequence[t][tokens[t]] = 1;
}
```

## Subword tokenizers

Besides the byte-level BPE tokenizer, the library has the subword tokenizers of the common pretrained models. They
implement `IVocabularyTokenizer`, which extends `ITokenizer` with the token strings, encoding with the special tokens
of the model (`[CLS] ... [SEP]`, `<s> ...`) and decoding without them:

- **WordPiece** (BERT): trained by merging the pair with the best likelihood score count(ab) / (count(a) × count(b)),
  with `##` in front of the pieces that continue a word. A word is split greedily, longest piece first; a word that
  cannot be split, or that is longer than `MaximumCharactersPerWord`, becomes `[UNK]` as a whole. The text goes
  through BERT's normalization (control characters removed, optional lower case and accent stripping, Chinese
  characters as words of their own) and is split on white space and punctuation.
- **Unigram** (SentencePiece's default, T5, ALBERT, XLNet): trained by expectation maximization over a seed of
  frequent substrings, pruned to the requested size while every single character is kept. Encoding finds the most
  probable segmentation (Viterbi); with `Sampling` set it draws a segmentation instead (subword regularization:
  `Alpha` smooths the distribution, `NBestSize` > 0 draws among the n best only, `Seed` makes the draws repeatable).
- **SentencePiece-style BPE** (Llama, Mistral): BPE over characters with `▁` marking the word starts.

The unigram and BPE tokenizers mark word starts with `▁` (U+2581) and can fall back to the bytes of characters they
have never seen (`ByteFallback`: tokens `<0x00>` to `<0xFF>`, which take 256 ids of the vocabulary), instead of the
unknown token.

```csharp
IVocabularyTokenizer wordPiece = NetworkFactory.BuildWordPieceTokenizer(new WordPieceTokenizerSettings
{
    VocabularySize = 30000,              // special tokens + characters + learned pieces
    LowerCase = true,                    // StripAccents defaults to LowerCase
    SpecialTokens = new List<string> { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]" }  // the defaults
});
wordPiece.Train(lines);

IVocabularyTokenizer unigram = NetworkFactory.BuildUnigramTokenizer(new UnigramTokenizerSettings
{
    VocabularySize = 8000,
    ByteFallback = true,
    Sampling = new SubwordSamplingSettings { Alpha = 0.1, Seed = 42 }   // null: always the best segmentation
});
unigram.Train(lines);

IVocabularyTokenizer bpe = NetworkFactory.BuildSentencePieceBpeTokenizer(new SentencePieceBpeTokenizerSettings { VocabularySize = 8000 });
bpe.Train(lines);

IReadOnlyList<string> pieces = wordPiece.Tokenize("Unaffable!");   // for example ["un", "##aff", "##able", "!"]
int[] ids = wordPiece.Encode("Unaffable!", addSpecialTokens: true);  // [CLS] ... [SEP]
string text = wordPiece.Decode(ids, skipSpecialTokens: true);       // "unaffable!"
int? id = wordPiece.TokenToId("##able");
```

Unlike the BPE tokenizer, these tokenizers find their special tokens in the text, as the reference libraries do:
`"a [MASK] b"` encodes `[MASK]` as its id, never split. Decoding gives back the normalized text: WordPiece loses the
case, the accents, repeated spaces and the spaces before punctuation; the others drop one space at the start of the text
(and turn characters they have never seen into the unknown token unless they fall back to bytes).

### Pretrained vocabularies

`TokenizerLoader` reads the files other libraries save, and encodes to the same ids as they do:

```csharp
IVocabularyTokenizer bert = TokenizerLoader.FromHuggingFace("tokenizer.json");
IVocabularyTokenizer t5 = TokenizerLoader.FromSentencePiece("spiece.model");
IVocabularyTokenizer vocab = TokenizerLoader.FromWordPieceVocabulary("vocab.txt", new WordPieceTokenizerSettings { LowerCase = false });
IVocabularyTokenizer gpt2 = TokenizerLoader.FromBpeVocabulary("vocab.json", "merges.txt");

TokenizerLoader.SaveHuggingFace(unigram, "tokenizer.json");          // also for the tokenizers trained here
```

| File | What is read |
|------|--------------|
| `tokenizer.json` (Hugging Face) | models WordPiece, WordLevel, Unigram, BPE (byte-level with `Ġ`, or SentencePiece-style with `▁` and byte fallback; merges as `"a b"` or `["a", "b"]`); added and special tokens; normalizers BertNormalizer, Lowercase, NFC, NFD, NFKC, NFKD, StripAccents, Nmt, Replace, Prepend, Strip, Precompiled, ByteLevel, Sequence; pre-tokenizers BertPreTokenizer, Whitespace, WhitespaceSplit, Metaspace, ByteLevel, Split, Punctuation, Digits, CharDelimiterSplit, FixedLength, Sequence; post-processors TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel, Sequence; decoders WordPiece, Metaspace, ByteLevel, BPEDecoder, ByteFallback, Fuse, Strip, Replace, Sequence |
| SentencePiece `.model` | unigram and BPE models with their normalization (the precompiled character map, extra white space removal, dummy prefix), user-defined, control, unused and byte pieces |
| `vocab.txt` | a WordPiece vocabulary, one token per line, with BERT's normalization |
| `vocab.json` + `merges.txt` | a GPT-2 style byte-level BPE vocabulary; tokens written `<\|...\|>` are special |

Anything else is refused with a `NotSupportedException` that names it, rather than loaded into a tokenizer that would
give other ids: for example the UnicodeScripts pre-tokenizer, the CTC decoder, BPE dropout, SentencePiece word and
character models, models that put the white space after words, and custom denormalization rules. Truncation and
padding settings are ignored. The tokenizers in the reference files were checked against the Python libraries
(`tokenizers` 0.23.3, `sentencepiece` 0.2.3) on text with accents, Chinese and Japanese, emoji, combining marks,
control characters and special tokens; the fixtures and the script that made them are in
`ANN.Net.Tests/Tokenizers/Fixtures`. The differences left are those of the platforms: regular expressions of a
`Split` step run on .NET's engine (a `.` or a character class sees the two halves of a character outside the basic
plane, where Oniguruma sees one character), and character classes follow the Unicode version of .NET.

Every subword tokenizer, trained or loaded, saves with `ModelSerializer.Save(tokenizer, stream)` and
`ModelSerializer.LoadTokenizer`, alone or inside a language model; a unigram tokenizer that samples resumes its random
draws where it stopped. A tokenizer loaded from a pretrained file cannot be trained again.

## Word2Vec embeddings

`NetworkFactory.BuildWord2Vec` builds a word2vec network behind the
`IEmbeddingNetwork` interface. It learns one dense vector per token id with
negative sampling, either as skip-gram (the center token predicts its context)
or as continuous bag of words (the context predicts the center token). Like the
other networks every embedding row has an optimizer and `Backpropagate` updates the
weights immediately, so the learning rate is set the same way. The input and
output matrices hold `2 * VocabularySize * EmbeddingDimension` weights, whose
optimizer state is kept in arrays, so size the vocabulary accordingly.

```csharp
IEmbeddingNetwork word2vec = NetworkFactory.BuildWord2Vec(new Word2VecSettings
{
    VocabularySize = tokenizer.VocabularySize,
    EmbeddingDimension = 64,
    Architecture = Word2VecArchitecture.SkipGram,
    WindowSize = 5,                // context tokens on each side of the center
    UseDynamicWindow = true,       // shrink the window at random, nearer tokens weigh more
    NegativeSamplesCount = 5,      // noise tokens scored against every real context token
    NoiseDistributionPower = 0.75f,
    SubsamplingThreshold = 1e-3f,  // drop very frequent tokens; 0 disables
    Seed = 42,                     // null for a different run every time
    OptimizerType = OptimizerTypes.Normal
});

foreach (LearningRateOptimizer optimizer in word2vec.Optimizers)
{
    optimizer.LearningRate = 0.025f;
}

// one call is one epoch; it returns the mean loss per sample
List<int[]> corpus = lines.Select(tokenizer.Encode).ToList();
for (int epoch = 0; epoch < 5; epoch++)
{
    Quad loss = word2vec.Train(corpus);
}

Quad[] vector = word2vec.GetEmbedding(tokenId);              // copy of the input embedding
Quad similarity = word2vec.CosineSimilarity(first, second);
var neighbours = word2vec.MostSimilar(tokenId, 10);          // (Token, Similarity), best first

// learned embeddings as transformer input (InputDimension = EmbeddingDimension)
Quad[][] sequence = word2vec.Embed(tokenizer.Encode(text));
```

`Propagate(inputTokens, outputTokens)` and `Backpropagate(targets)` are public
as well, for a custom training loop: the scores are the sigmoid of the dot
product between the mean input embedding of the input tokens and the output
embedding of every output token, and the targets are 1 for a real context token
and 0 for a noise token.

## fastText embeddings

`NetworkFactory.BuildFastText` builds a fastText network behind
`IFastTextNetwork`, which extends `IEmbeddingNetwork`. It trains like word2vec
(skip-gram or continuous bag of words with negative sampling), but a word is
represented by its own vector together with the vectors of its character
n-grams: `where` with n from 3 to 6 is `<wh`, `<whe`, `<wher`, `<where`, `whe`,
... `re>`, where `<` and `>` mark the start and end of the word. The n-grams are
hashed (FNV-1a) into `BucketCount` shared rows. Words with common pieces get
related vectors, and words that are not in the vocabulary, misspellings and
other forms of known words still get a vector from their n-grams.

fastText works on whole words, so its vocabulary is a list of words rather
than the ids of a tokenizer: the position of a word in the list is its token
id. `NetworkFactory.BuildWordVocabulary` collects the words of a corpus that
occur at least `minCount` times, the most frequent first.

```csharp
List<string[]> sentences = lines.Select(line => line.Split(' ', StringSplitOptions.RemoveEmptyEntries)).ToList();
IReadOnlyList<string> vocabulary = NetworkFactory.BuildWordVocabulary(sentences, minCount: 5);

IFastTextNetwork fastText = NetworkFactory.BuildFastText(new FastTextSettings
{
    EmbeddingDimension = 100,
    Architecture = Word2VecArchitecture.SkipGram,
    WindowSize = 5,
    NegativeSamplesCount = 5,
    NoiseDistributionPower = 0.5f, // fastText draws noise words by count^0.5
    SubsamplingThreshold = 1e-4f,
    MinN = 3,                      // n-gram lengths, counting the < and > markers
    MaxN = 6,                      // 0 turns subwords off: plain word2vec
    BucketCount = 200_000,         // rows the n-grams are hashed into; fastText uses 2,000,000
    Seed = 42,
    OptimizerType = OptimizerTypes.Normal
}, vocabulary);

foreach (LearningRateOptimizer optimizer in fastText.Optimizers)
{
    optimizer.LearningRate = 0.05f;
}

for (int epoch = 0; epoch < 5; epoch++)
{
    Quad loss = fastText.Train(sentences);              // words outside the vocabulary are left out
}

Quad[] known = fastText.GetWordVector("running");       // any word, in the vocabulary or not
Quad similarity = fastText.CosineSimilarity("running", "runnning");
var neighbours = fastText.MostSimilar("runnning", 10);  // (Word, Similarity), best first
IReadOnlyList<string> pieces = fastText.GetSubwords("running");
int[] tokens = fastText.Encode(sentence);               // ids of the known words, for Embed, Propagate, ...
```

The vector of a word of the vocabulary is the mean of its own row and its
n-gram rows; the vector of any other word is the mean of its n-gram rows, or
zero when it has none. `GetEmbedding`, `Embed` and `Embeddings` return those
vectors for token ids, computed on every call. During training every input
row takes the whole gradient of the hidden vector, as in the reference
implementation, rather than a share of it. The input matrix has one row per
word plus one per bucket, each with its optimizer, so `BucketCount` drives the
memory: 200,000 rows of 100 values are 80 MB before optimizer state.

### Saving fastText networks

`ModelSerializer` saves a fastText network with its settings, vocabulary, the
input rows of the words and of every n-gram bucket and the output rows (and,
with `SaveOptions.OptimizerState`, the state of every row's optimizer), and
how far its random numbers have got. A loaded network gives the same vectors
for every word, in the vocabulary or not, and trains on exactly as the saved
one would have, with the same windows, subsampling and negative samples:

```csharp
ModelSerializer.Save(fastText, "words.annm", new SaveOptions { OptimizerState = true });
IFastTextNetwork loaded = ModelSerializer.LoadFastText("words.annm");   // LoadEmbeddings works too

// the word vectors in the text format of the reference implementation: "words dimension", then "word v1 v2 ..."
ModelSerializer.SaveWordVectors(fastText, "words.vec");
IFastTextNetwork vectors = ModelSerializer.LoadWordVectors("words.vec");               // subwords off: exactly the vectors
IFastTextNetwork pretrained = ModelSerializer.LoadWordVectors("words.vec", settings);  // pretrained word rows, n-grams to train
```

`SaveWordVectors` writes the vector of every word of the vocabulary (its own
row with its n-grams, as `GetWordVector` gives it) in full precision, and
`LoadWordVectors` reads `.vec` files of the reference implementation too. A
`.vec` file holds no n-grams: loaded without settings, the network has subwords
off, so the words of the file have exactly their vectors and other words get
the zero vector; with settings that have subwords, the vectors become the word
rows and the n-gram rows start at random, as the `-pretrainedVectors` option of
the reference implementation does. The binary `.bin` format of the reference
implementation is not supported.

## Language model

`NetworkFactory.BuildLanguageModel` ties a trained tokenizer, optional word2vec
embeddings and a soft-max transformer into a next-token language model behind
`ILanguageModel`. It cuts token sequences into training windows, builds the
one-hot targets, trains one epoch per call, reports perplexity and generates
text. Build the pieces in this order, because the vocabulary size of the
trained tokenizer sizes the transformer.

```csharp
ITokenizer tokenizer = NetworkFactory.BuildBpeTokenizer(new BpeTokenizerSettings
{
    VocabularySize = 1024,
    SpecialTokens = new List<string> { "<bos>", "<eos>" }
});
tokenizer.Train(lines);
List<int[]> corpus = lines.Select(tokenizer.Encode).ToList();

ISequenceNetwork transformer = NetworkFactory.BuildTransformer(new TransformerSettings
{
    InputDimension = (ushort)tokenizer.VocabularySize,   // or the word2vec EmbeddingDimension
    ModelDimension = 64,
    HeadsCount = 4,
    FeedForwardDimension = 128,
    LayersCount = 2,
    OutputDimension = (ushort)tokenizer.VocabularySize,
    MaxSequenceLength = 64,
    UseCausalMask = true,          // required for next-token prediction
    OutputApplySoftMax = true,     // required, the outputs must be distributions
    OptimizerType = OptimizerTypes.Adam
});
foreach (LearningRateOptimizer optimizer in transformer.Optimizers)
{
    optimizer.LearningRate = 0.001f;
}

ILanguageModel model = NetworkFactory.BuildLanguageModel(new LanguageModelSettings
{
    ContextLength = 64,            // tokens the model sees at once, <= MaxSequenceLength
    WindowStride = 0,              // 0 = ContextLength, windows overlap by one token
    BeginToken = "<bos>",          // put in front of every sequence and every prompt
    EndToken = "<eos>",            // appended to every sequence, stops generation
    ShuffleWindows = true,
    Seed = 42
}, tokenizer, transformer);        // pass the word2vec network as 4th argument to embed with it

for (int epoch = 0; epoch < 10; epoch++)
{
    Quad trainLoss = model.Train(corpus);               // mean cross entropy per predicted token
    Quad perplexity = model.Perplexity(validation);     // exp of the validation loss, no weight update
}

string continuation = model.Generate("Once upon a", new GenerationSettings
{
    MaxNewTokens = 50,
    Temperature = 0.8f,            // 0 = greedy
    TopK = 40,                     // 0 = sample from the whole vocabulary
    TopP = 0.9f,                   // nucleus sampling: the most likely tokens up to 90% of the probability
    RepetitionPenalty = 1.2f,      // > 1 makes tokens already in the sequence less likely
    FrequencyPenalty = 0.1f,       // subtracted from the log-probability once per earlier occurrence
    PresencePenalty = 0.1f,        // subtracted once for every token that occurred
    StopAtEndToken = true
});
int[] best = model.Generate(prompt, new GenerationSettings { BeamWidth = 4, LengthPenalty = 1, MaxNewTokens = 20 });   // beam search
Quad[] next = model.PredictNext(tokenizer.Encode("Once upon a"));  // distribution over the next token
```

With word2vec embeddings the vectors are fixed input features and the
transformer's input projection learns on top of them; without them the
input is one-hot and the input projection is the embedding table. Generation
decodes with a key-value cache while the sequence fits in the context (see "Decoding with a key-value cache") and
re-propagates the last `ContextLength` tokens for every new token after that. Beam search keeps the `BeamWidth` most
likely sequences by log-probability, ends a beam at the end token and picks the best by log-probability /
length^`LengthPenalty`; it propagates every beam's context in full rather than through the cache.
