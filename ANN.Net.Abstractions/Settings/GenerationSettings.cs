using System.ComponentModel;

namespace ANN.Net.Abstractions.Settings
{
    public class GenerationSettings
    {
        /// <summary>
        /// Most tokens generated after the prompt
        /// </summary>
        [DefaultValue(64)]
        public ushort MaxNewTokens { get; set; } = 64;

        /// <summary>
        /// 0 picks the most likely token every time; higher values flatten the distribution before sampling
        /// </summary>
        [DefaultValue(1f)]
        public float Temperature { get; set; } = 1f;

        /// <summary>
        /// Sampling only considers this many most likely tokens; 0 considers all of them
        /// </summary>
        [DefaultValue(0)]
        public ushort TopK { get; set; }

        /// <summary>
        /// Stop as soon as the end token is produced
        /// </summary>
        [DefaultValue(true)]
        public bool StopAtEndToken { get; set; } = true;

        /// <summary>
        /// Decode with a key-value cache (or, in a recurrent network, the state) while the sequence fits in the context,
        /// when the network supports it (<see cref="Interfaces.IIncrementalDecoder"/>): each new token then costs one step
        /// instead of a propagation of the whole context. The tokens are the same; once the sequence is longer than the
        /// context, every token propagates the last context again
        /// </summary>
        [DefaultValue(true)]
        public bool UseCache { get; set; } = true;

        /// <summary>
        /// Nucleus sampling: only the most likely tokens whose probabilities (after the temperature) add up to TopP are
        /// considered. 0 or 1 considers all of them; it applies together with <see cref="TopK"/>
        /// </summary>
        public float TopP { get; set; }

        /// <summary>
        /// Penalty of tokens already in the sequence (prompt and generated, CTRL): their log-probability is multiplied by
        /// it, so values above 1 make repetition less likely. 1 for none
        /// </summary>
        [DefaultValue(1f)]
        public float RepetitionPenalty { get; set; } = 1f;

        /// <summary>
        /// Subtracted from the log-probability of a token once for every time it is already in the sequence
        /// </summary>
        public float FrequencyPenalty { get; set; }

        /// <summary>
        /// Subtracted from the log-probability of every token that is already in the sequence
        /// </summary>
        public float PresencePenalty { get; set; }

        /// <summary>
        /// Beam search with this many beams: the most likely sequences are kept at every step and the best finished one
        /// wins, without sampling (temperature, top-k and top-p do not apply). 0 or 1 samples or picks greedily
        /// </summary>
        public ushort BeamWidth { get; set; }

        /// <summary>
        /// Beam search compares sequences by their log-probability divided by length^LengthPenalty: 0 compares the plain
        /// log-probabilities (shorter sequences win), 1 the mean per token
        /// </summary>
        [DefaultValue(1f)]
        public float LengthPenalty { get; set; } = 1f;
    }
}
