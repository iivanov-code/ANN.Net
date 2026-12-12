namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// Attention of a recurrent network over the hidden states of its last layer. A network that reads forward attends
    /// to the steps so far, so it still runs step by step; one that reads backward attends to the whole sequence
    /// </summary>
    public enum RecurrentAttentionType
    {
        None = 0,

        /// <summary>
        /// Bahdanau: score = vᵀ tanh(Wq h(t) + Wk h(s) + b)
        /// </summary>
        Additive = 1,

        /// <summary>
        /// Luong dot: score = h(t) · h(s)
        /// </summary>
        Dot = 2,

        /// <summary>
        /// Luong general: score = h(t)ᵀ W h(s)
        /// </summary>
        General = 3
    }
}
