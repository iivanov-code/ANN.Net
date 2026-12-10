namespace ANN.Net.Abstractions.Enums
{
    /// <summary>
    /// How a layer of a graph neural network combines a node with its neighbours
    /// </summary>
    public enum GraphLayerType : byte
    {
        /// <summary>
        /// Graph convolution (Kipf and Welling): the sum of the node and its neighbours, each weighted by
        /// 1 / sqrt(dᵢ dⱼ) with d the number of incoming edges plus one, then a linear layer
        /// </summary>
        Convolution = 0,

        /// <summary>
        /// GraphSAGE with the mean: a linear layer over the node joined with the mean of its neighbours
        /// </summary>
        Sage = 1,

        /// <summary>
        /// Graph attention (GAT): every head weights the node and its neighbours by a soft-max over
        /// LeakyReLU(a · [W hᵢ, W hⱼ]); the heads are joined
        /// </summary>
        Attention = 2,
    }
}
