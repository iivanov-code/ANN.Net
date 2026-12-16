using System.Collections.Generic;
using System.Text.Json;

namespace ANN.Net.Tokenizers.Pipeline
{
    /// <summary>
    /// Adds the special tokens of a model around the ids of one text (for example [CLS] ... [SEP])
    /// </summary>
    internal abstract class PostProcessor
    {
        public abstract List<int> Process(List<int> ids);

        public abstract void Write(Utf8JsonWriter writer);

        protected static void Start(Utf8JsonWriter writer, string type)
        {
            writer.WriteStartObject();
            writer.WriteString("type", type);
        }

        protected static void WriteToken(Utf8JsonWriter writer, string name, (string Token, int Id) token)
        {
            writer.WriteStartArray(name);
            writer.WriteStringValue(token.Token);
            writer.WriteNumberValue(token.Id);
            writer.WriteEndArray();
        }
    }

    /// <summary>
    /// A template of special tokens and the sequence ("$A"); the template of pairs is kept for saving only
    /// </summary>
    internal sealed class TemplatePostProcessor : PostProcessor
    {
        public TemplatePostProcessor(IReadOnlyList<TemplateItem> single, IReadOnlyList<TemplateItem> pair,
                                     IReadOnlyDictionary<string, (IReadOnlyList<string> Tokens, IReadOnlyList<int> Ids)> specialTokens)
        {
            Single = single;
            Pair = pair;
            SpecialTokens = specialTokens;
        }

        public IReadOnlyList<TemplateItem> Single { get; }

        public IReadOnlyList<TemplateItem> Pair { get; }

        public IReadOnlyDictionary<string, (IReadOnlyList<string> Tokens, IReadOnlyList<int> Ids)> SpecialTokens { get; }

        public override List<int> Process(List<int> ids)
        {
            var result = new List<int>(ids.Count + 4);
            foreach (TemplateItem item in Single)
            {
                if (item.IsSequence) result.AddRange(ids);
                else result.AddRange(SpecialTokens[item.Id].Ids);
            }

            return result;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "TemplateProcessing");
            WriteItems(writer, "single", Single);
            WriteItems(writer, "pair", Pair);
            writer.WriteStartObject("special_tokens");
            foreach (var entry in SpecialTokens)
            {
                writer.WriteStartObject(entry.Key);
                writer.WriteString("id", entry.Key);
                writer.WriteStartArray("ids");
                foreach (int id in entry.Value.Ids) writer.WriteNumberValue(id);
                writer.WriteEndArray();
                writer.WriteStartArray("tokens");
                foreach (string token in entry.Value.Tokens) writer.WriteStringValue(token);
                writer.WriteEndArray();
                writer.WriteEndObject();
            }

            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        private static void WriteItems(Utf8JsonWriter writer, string name, IReadOnlyList<TemplateItem> items)
        {
            writer.WriteStartArray(name);
            foreach (TemplateItem item in items)
            {
                writer.WriteStartObject();
                writer.WriteStartObject(item.IsSequence ? "Sequence" : "SpecialToken");
                writer.WriteString("id", item.Id);
                writer.WriteNumber("type_id", item.TypeId);
                writer.WriteEndObject();
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
        }
    }

    internal readonly record struct TemplateItem(bool IsSequence, string Id, int TypeId);

    /// <summary>
    /// [CLS] text [SEP], also used for RoBERTa's &lt;s&gt; text &lt;/s&gt;
    /// </summary>
    internal sealed class BertPostProcessor : PostProcessor
    {
        public BertPostProcessor((string Token, int Id) separator, (string Token, int Id) classification, bool roberta, bool trimOffsets, bool addPrefixSpace)
        {
            Separator = separator;
            Classification = classification;
            Roberta = roberta;
            TrimOffsets = trimOffsets;
            AddPrefixSpace = addPrefixSpace;
        }

        public (string Token, int Id) Separator { get; }

        public (string Token, int Id) Classification { get; }

        public bool Roberta { get; }

        public bool TrimOffsets { get; }

        public bool AddPrefixSpace { get; }

        public override List<int> Process(List<int> ids)
        {
            var result = new List<int>(ids.Count + 2) { Classification.Id };
            result.AddRange(ids);
            result.Add(Separator.Id);
            return result;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, Roberta ? "RobertaProcessing" : "BertProcessing");
            WriteToken(writer, "sep", Separator);
            WriteToken(writer, "cls", Classification);
            if (Roberta)
            {
                writer.WriteBoolean("trim_offsets", TrimOffsets);
                writer.WriteBoolean("add_prefix_space", AddPrefixSpace);
            }

            writer.WriteEndObject();
        }
    }

    /// <summary>
    /// The byte-level post-processor only trims offsets, which do not change the ids
    /// </summary>
    internal sealed class ByteLevelPostProcessor : PostProcessor
    {
        public ByteLevelPostProcessor(bool addPrefixSpace, bool trimOffsets, bool useRegex)
        {
            AddPrefixSpace = addPrefixSpace;
            TrimOffsets = trimOffsets;
            UseRegex = useRegex;
        }

        public bool AddPrefixSpace { get; }

        public bool TrimOffsets { get; }

        public bool UseRegex { get; }

        public override List<int> Process(List<int> ids) => ids;

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "ByteLevel");
            writer.WriteBoolean("add_prefix_space", AddPrefixSpace);
            writer.WriteBoolean("trim_offsets", TrimOffsets);
            writer.WriteBoolean("use_regex", UseRegex);
            writer.WriteEndObject();
        }
    }

    internal sealed class SequencePostProcessor : PostProcessor
    {
        public SequencePostProcessor(IReadOnlyList<PostProcessor> processors)
        {
            Processors = processors;
        }

        public IReadOnlyList<PostProcessor> Processors { get; }

        public override List<int> Process(List<int> ids)
        {
            foreach (PostProcessor processor in Processors) ids = processor.Process(ids);
            return ids;
        }

        public override void Write(Utf8JsonWriter writer)
        {
            Start(writer, "Sequence");
            writer.WriteStartArray("processors");
            foreach (PostProcessor processor in Processors) processor.Write(writer);
            writer.WriteEndArray();
            writer.WriteEndObject();
        }
    }
}
