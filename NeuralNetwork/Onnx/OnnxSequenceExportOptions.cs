using ANN.Net.Abstractions.Enums;

namespace ANN.Net
{
    /// <summary>
    /// Names and options of a transformer or encoder-decoder transformer exported by
    /// <see cref="OnnxExporter.Export(Abstractions.Interfaces.ISequenceNetwork, OnnxSequenceExportOptions)"/> and
    /// <see cref="OnnxExporter.Export(Abstractions.Interfaces.IEncoderDecoderNetwork, OnnxSequenceExportOptions)"/>
    /// </summary>
    public sealed class OnnxSequenceExportOptions
    {
        /// <summary>
        /// Name of the float input of a transformer, of shape [batch, sequence, input dimension]
        /// </summary>
        public string InputName { get; set; } = "input";

        /// <summary>
        /// Name of the float source input of an encoder-decoder transformer, of shape [batch, source sequence, source dimension]
        /// </summary>
        public string SourceName { get; set; } = "source";

        /// <summary>
        /// Name of the float decoder input of an encoder-decoder transformer, of shape [batch, target sequence, decoder input dimension]
        /// </summary>
        public string DecoderInputName { get; set; } = "decoder_input";

        /// <summary>
        /// Name of the float output, of shape [batch, sequence, output dimension] (the target sequence of an encoder-decoder)
        /// </summary>
        public string OutputName { get; set; } = "output";

        public string GraphName { get; set; } = "ann_net";

        /// <summary>
        /// When set, a transformer gets a second float input of this name and shape [batch, sequence, sequence] holding
        /// 1 where query position i may attend to key position j and 0 where it may not: what an
        /// <see cref="Abstractions.Interfaces.AttentionMask"/> passed to
        /// <see cref="Abstractions.Interfaces.IMaskedSequenceNetwork.Propagate(Quad[][], Abstractions.Interfaces.AttentionMask)"/>
        /// does. Like that mask it replaces the causal mask of the settings, while sliding windows and sparse patterns
        /// still apply, and a position that may attend to nothing gets the bias of the output projection. Null (the
        /// default) leaves the input out and the model applies the masks of the settings
        /// </summary>
        public string AttentionMaskName { get; set; }

        /// <summary>
        /// Number format of the weight matrices in the file, as in <see cref="OnnxExportOptions.WeightPrecision"/>: float16
        /// weights are cast to float and int8 weights are dequantized with one scale per output
        /// </summary>
        public WeightPrecision WeightPrecision { get; set; } = WeightPrecision.Single;
    }
}
