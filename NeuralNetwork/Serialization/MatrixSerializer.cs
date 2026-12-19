using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Enums;
using ANN.Net.Matrix;

namespace ANN.Net.Serialization
{
    /// <summary>
    /// Writes a <see cref="MatrixNetwork"/> as the layered network document the equivalent neuron-graph network would
    /// give, without building that network, so ONNX export and compacting work unchanged
    /// </summary>
    internal static class MatrixSerializer
    {
        public static NetworkDocument ToDocument(MatrixNetwork network, string format, int version)
        {
            var document = new NetworkDocument
            {
                Format = format,
                Version = version,
                Kind = NetworkKind.Layered,
                Matrix = true,
                LossType = network.LossType,
                LossOptions = network.LossOptions,
                ShouldNormalize = network.ShouldNormalize,
                OutputApplySoftMax = network.OutputApplySoftMax,
                SoftMaxType = network.SoftMaxType,
                MinMaxValues = network.MinMaxValues?.Select(x => new[] { (float)x.Item1, (float)x.Item2 }).ToList(),
                FrozenTensors = FineTuning.NetworkTensor.FrozenNames(network),
                Lora = network.Lora,
                LoraTensors = FineTuning.LoraPersistence.Save(network.LoraTargetsOf(LoraTargets.All))
            };

            List<MatrixLayer> layers = network.Layers;
            if (SaveScope.OptimizerState && layers.Any(x => x.WeightOptimizer.MasterValues != null))
            {
                document.Quantization = layers.Select(x => x.WeightOptimizer.Quantization).First(x => x != QuantizationFormat.None);
                document.MasterWeights = layers.Select(x => x.WeightOptimizer.MasterValues).ToList();
            }

            if (layers.Any(x => x.Dropout != null))
            {
                document.Dropout = layers.Take(layers.Count - 1)
                    .Select(x => x.Dropout == null ? null : new DropoutDocument
                    {
                        Rate = x.Dropout.Rate,
                        Seed = x.Dropout.Seed,
                        Position = x.Dropout.Position == 0 ? null : x.Dropout.Position,
                        Replicas = ModelSerializer.ReplicaPositions(x.Dropout)
                    })
                    .ToList();
            }

            // neuron groups: the inputs, every hidden layer and the outputs, each followed by the bias neuron that feeds the next layer
            var starts = new int[layers.Count + 1];
            List<int> Group(int count, NodeType type, ActivationTypes activation, bool? applyActivation, bool bias)
            {
                var indexes = new List<int>();
                for (int i = 0; i < count; i++)
                {
                    indexes.Add(document.Neurons.Count);
                    document.Neurons.Add(new NeuronDocument { Id = (uint)document.Neurons.Count, Type = type, Activation = activation, ApplyActivation = applyActivation });
                }

                if (bias)
                {
                    indexes.Add(document.Neurons.Count);
                    document.Neurons.Add(new NeuronDocument { Id = (uint)document.Neurons.Count, Type = NodeType.BIAS, Activation = ActivationTypes.Identity });
                }

                return indexes;
            }

            document.InputLayer = Group(network.InputCount, NodeType.INPUT, network.InputActivation, null, network.InputBias);
            for (int l = 0; l < layers.Count - 1; l++)
            {
                starts[l + 1] = document.Neurons.Count;
                document.HiddenLayers.Add(Group(layers[l].Outputs, NodeType.HIDDEN, layers[l].Activation, null, layers[l + 1].Bias != null));
            }

            MatrixLayer last = layers[^1];
            starts[layers.Count] = document.Neurons.Count;
            document.OutputLayer = Group(last.Outputs, NodeType.OUTPUT, last.Activation, last.Activate, false);

            // synapses in the order of the output synapses of the neurons: row by row of every weight matrix, the bias row last
            for (int l = 0; l < layers.Count; l++)
            {
                MatrixLayer layer = layers[l];
                int first = document.Synapses.Count;
                int rows = layer.Inputs + (layer.Bias != null ? 1 : 0);

                for (int i = 0; i < rows; i++)
                {
                    bool bias = i == layer.Inputs;
                    var optimizer = bias ? layer.BiasOptimizer : layer.WeightOptimizer;
                    for (int j = 0; j < layer.Outputs; j++)
                    {
                        document.Synapses.Add(new SynapseDocument
                        {
                            From = starts[l] + i,
                            To = starts[l + 1] + j,
                            Weight = bias ? layer.Bias[j] : layer.Weights[(i * layer.Outputs) + j],
                            Optimizer = optimizer.Type,
                            LearningRate = optimizer.LearningRate,
                            WeightDecay = Utils.NetworkUtils.SavedWeightDecay(optimizer),
                            Lookahead = Utils.NetworkUtils.SavedLookahead(optimizer),
                            State = SaveScope.OptimizerState ? optimizer.StateAt(bias ? j : (i * layer.Outputs) + j) : null
                        });
                    }
                }

                for (int j = 0; j < layer.Outputs; j++)
                {
                    document.Neurons[starts[l + 1] + j].Inputs = Enumerable.Range(0, rows).Select(i => first + (i * layer.Outputs) + j).ToList();
                }
            }

            return document;
        }

        /// <summary>
        /// Gives a loaded matrix network its saved LoRA adapters and frozen tensors
        /// </summary>
        public static MatrixNetwork RestoreFineTuning(MatrixNetwork network, NetworkDocument document)
        {
            FineTuning.LoraPersistence.Restore(network, document.Lora, document.LoraTensors, () => network.LoraTargetsOf(LoraTargets.All));
            FineTuning.NetworkTensor.RestoreFrozen(network, document.FrozenTensors ?? new List<string>());
            return network;
        }

        /// <summary>
        /// Continues the quantization-aware training of a loaded matrix network from its saved master weights
        /// </summary>
        public static MatrixNetwork RestoreMaster(MatrixNetwork network, NetworkDocument document)
        {
            if (document.MasterWeights == null && document.Quantization == null) return network;
            if (document.MasterWeights == null || document.Quantization == null || document.MasterWeights.Count != network.Layers.Count)
                throw new System.IO.InvalidDataException("The master weights need a format and one entry per layer");

            for (int l = 0; l < network.Layers.Count; l++)
            {
                if (document.MasterWeights[l] != null) network.Layers[l].WeightOptimizer.RestoreMaster(document.Quantization.Value, document.MasterWeights[l]);
            }

            return network;
        }

        /// <summary>
        /// Gives the hidden layers of a loaded matrix network their saved dropout
        /// </summary>
        public static MatrixNetwork RestoreDropout(MatrixNetwork network, List<DropoutDocument> dropout)
        {
            if (dropout == null) return network;
            if (dropout.Count != network.Layers.Count - 1)
                throw new System.IO.InvalidDataException($"The network has {network.Layers.Count - 1} hidden layers but the file holds dropout for {dropout.Count}");

            for (int l = 0; l < dropout.Count; l++)
            {
                if (dropout[l] == null) continue;
                if (!(dropout[l].Rate >= 0 && dropout[l].Rate < 1)) throw new System.IO.InvalidDataException($"Invalid dropout rate {dropout[l].Rate}");

                network.Layers[l].Dropout = new Utils.Dropout(dropout[l].Rate, dropout[l].Seed);
                network.Layers[l].Dropout.Restore(dropout[l].Seed, dropout[l].Position ?? 0, dropout[l].Replicas);
            }

            return network;
        }
    }
}
