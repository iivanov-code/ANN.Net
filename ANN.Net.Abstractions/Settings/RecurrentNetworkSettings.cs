using System.ComponentModel;
using ANN.Net.Abstractions.Enums;

namespace ANN.Net.Abstractions.Settings
{
    /// <summary>
    /// A stack of recurrent layers (LSTM, LSTM with peepholes, GRU or plain tanh RNN) and a linear output read from the
    /// last layer at every step
    /// </summary>
    public class RecurrentNetworkSettings
    {
        /// <summary>
        /// Size of every input vector
        /// </summary>
        public ushort InputDimension { get; set; }

        /// <summary>
        /// Size of the hidden state (and of the cell state of an LSTM) of every layer
        /// </summary>
        public ushort HiddenDimension { get; set; }

        /// <summary>
        /// Number of stacked recurrent layers; every layer reads the hidden states of the one below
        /// </summary>
        [DefaultValue(1)]
        public ushort LayersCount { get; set; } = 1;

        /// <summary>
        /// Which way every layer reads the sequence. <see cref="RecurrentDirection.Backward"/> reads it from the last
        /// step to the first; <see cref="RecurrentDirection.Both"/> gives every layer a forward and a backward half with
        /// their own weights and joins their hidden vectors, so every output sees the whole sequence (a bidirectional
        /// network, 2 · <see cref="HiddenDimension"/> values per step). Networks that read backwards need the whole
        /// sequence, so they cannot run step by step
        /// </summary>
        [DefaultValue(RecurrentDirection.Forward)]
        public RecurrentDirection Direction { get; set; } = RecurrentDirection.Forward;

        /// <summary>
        /// Size of every output vector
        /// </summary>
        public ushort OutputDimension { get; set; }

        /// <summary>
        /// <see cref="NeuronType.LSTM"/>, <see cref="NeuronType.LSTMPeepHole"/>, <see cref="NeuronType.GRU"/> or
        /// <see cref="NeuronType.RNN"/> (h = tanh(W [x, h] + b))
        /// </summary>
        [DefaultValue(NeuronType.LSTM)]
        public NeuronType CellType { get; set; } = NeuronType.LSTM;

        /// <summary>
        /// Only for <see cref="NeuronType.GRU"/>: applies the reset gate after the recurrent weights of the candidate,
        /// n = tanh(W_n x + b_in + r ⊙ (U_n h(t-1) + b_hn)), with a recurrent candidate bias b_hn of its own, as the GRU
        /// of PyTorch (nn.GRU) and of Keras (reset_after, its default) and ONNX GRU with linear_before_reset = 1 do.
        /// False (the default) applies it before them, n = tanh(W_n x + U_n (r ⊙ h(t-1)) + b_n), as Cho et al. and ONNX
        /// GRU with linear_before_reset = 0 do. Other cells throw <see cref="System.ArgumentException"/> when it is set
        /// </summary>
        public bool GruResetAfter { get; set; }

        /// <summary>
        /// Soft-max on every output vector, trained with cross entropy; otherwise the outputs are linear and trained with
        /// the squared error
        /// </summary>
        public bool OutputApplySoftMax { get; set; }

        /// <summary>
        /// Initial bias of the gates that keep the state: the forget gates of an LSTM and the update gates of a GRU.
        /// 1 keeps most of the state from the start, so gradients reach far back in time before the network has learned
        /// to keep anything
        /// </summary>
        [DefaultValue(1f)]
        public float ForgetGateBias { get; set; } = 1;

        /// <summary>
        /// Largest L2 norm of the gradient of all weights for one sequence; a larger gradient is scaled down to it. 0 for
        /// no clipping. Recurrent networks can have exploding gradients, and clipping keeps one bad sequence from
        /// throwing the weights away
        /// </summary>
        public float GradientClipping { get; set; }

        [DefaultValue(OptimizerTypes.Normal)]
        public OptimizerTypes OptimizerType { get; set; }

        [DefaultValue(WeightInitType.Xavier)]
        public WeightInitType InitializationType { get; set; }

        /// <summary>
        /// Seed of the initial weights; the same seed builds the same network. Null draws them from a shared random source
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Attention over the hidden states of the last layer (Bahdanau additive or Luong dot or general); the output
        /// layer then reads the attentional hidden state tanh(Wc [context; h] + bc). None by default
        /// </summary>
        public RecurrentAttentionType Attention { get; set; }

        /// <summary>
        /// Size of the hidden layer of additive attention; 0 uses the width of the last layer
        /// </summary>
        public ushort AttentionDimension { get; set; }
    }
}
