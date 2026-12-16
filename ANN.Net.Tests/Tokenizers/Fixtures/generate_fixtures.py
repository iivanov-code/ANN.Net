# Generates the tokenizer fixtures of ANN.Net.Tests/Tokenizers/Fixtures with the reference implementations:
#   pip install tokenizers==0.23.3 sentencepiece==0.2.3 transformers==5.27.1 protobuf
#   python generate_fixtures.py <output directory>
# Every fixture is a small tokenizer trained here on CORPUS, and <name>.expected.json holds what the reference
# library returns for each of TEXTS: ids without and with the special tokens of the post-processor, the token
# strings and the decoded text (special tokens kept)
# bpe-tokenizer-57cf899.annm is not made here: it is the BpeTokenizer of NetworkFactory.BuildBpeTokenizer (vocabulary
# size 270, special tokens <bos> and <eos>) trained on 5 times "the cat sat on the mat and the dog sat on the log" and
# saved with ModelSerializer.Save by the library at commit 57cf899, before the subword tokenizers were added
import json
import os
import sys

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as spm_pb2
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")
os.makedirs(WORK, exist_ok=True)

CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! Hello again, wonderful world.",
    "the cat sat on the mat and the dog sat on the log",
    "Tokenizers split text into words and subwords: playing, played, player, plays.",
    "Café naïve résumé façade crème brûlée",
    "日本語のテキストです。中文字符也在这里。",
    "Numbers like 12345 and 3.14 appear in text, don't they? I'm sure they do.",
    "Ελληνικά γράμματα και σοφία",
    "unbelievable unhappiness rethinking reworked",
    "<s> markers </s> and [CLS] brackets [SEP]",
    "A tokenizer turns text into a sequence of integer ids that a network can read.",
    "Subword units balance the size of the vocabulary against the length of the sequences.",
    "Rare words are split into frequent pieces, frequent words stay whole.",
    "Training learns merges from the statistics of a corpus of sentences.",
    "The unigram language model keeps the pieces that best explain the training data.",
    "WordPiece prefers merges whose pair is frequent compared to its parts.",
    "Byte pair encoding merges the most frequent adjacent pair again and again.",
    "Speakers of many languages write with many different alphabets and scripts.",
    "Running, runner, runs and ran share the stem run in some of their forms.",
    "Interesting international interactions internally interconnected.",
    "Thinking about rethinking makes overthinking the underlying problem easy.",
    "She sells sea shells by the sea shore, and the shells she sells are surely seashells.",
    "Peter Piper picked a peck of pickled peppers; where is the peck he picked?",
    "How much wood would a woodchuck chuck if a woodchuck could chuck wood?",
    "Machine learning models learn patterns from examples and generalize to new inputs.",
    "Neural networks have layers of neurons connected by weighted synapses.",
    "Attention lets every position of a sequence look at every other position.",
    "Les élèves étudient à l'école où le professeur explique la leçon.",
    "Der schnelle braune Fuchs springt über den faulen Hund.",
    "Größere Wörter wie Donaudampfschifffahrt sind im Deutschen häufig.",
    "東京と大阪は日本の大きな都市です。",
    "我们喜欢学习新的语言和文化。",
    "Привет мир, как дела у тебя сегодня?",
    "Email me at someone@example.com or visit https://example.org/path?query=1.",
    "Prices rose 4.5% to $1,234.56 in 2024 while volumes fell 12%.",
]

TEXTS = [
    "Hello, world!",
    "the cat sat on the mat",
    "  leading and trailing  ",
    "multiple   spaces\tand\ttabs\nnewline",
    "Café naïve résumé FAÇADE ÀÉÎÕÜ",
    "e\u0301 decomposed accent",
    "日本語のテキスト 中文字符",
    "emoji 😀🐈 here",
    "punctuation: (a) [b] {c} -- 'quotes' \"double\" ... ?!",
    "don't can't I'm",
    "numbers 12345 3.14",
    "special [CLS] tokens [SEP] inside",
    "<s> and </s> markers",
    "ﬁ ligature ① ＡＢＣ fullwidth ｶﾀｶﾅ",
    "ŞİŞLİ İstanbul",
    "control\u0000chars\u0007and\ufeffbom\u200b zero\u00a0width",
    "",
    " ",
    "a" * 120,
    "x" * 100,
    "unknown ☃ ⚡ symbols",
    "Ελληνικά ΣΟΦΙΑ σοφία",
    "क्षत्रिय हिन्दी",
    "\u2581 already metaspace \u2581x",
    "unbelievable rethinking",
    "<|endoftext|> boundary<|endoftext|>",
    "\U0002b820 rare cjk \U0002b740",
]


def write_json(name, data):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=None, separators=(",", ":"))


def hf_expected(name, tokenizer, texts=TEXTS):
    cases = []
    for text in texts:
        plain = tokenizer.encode(text, add_special_tokens=False)
        special = tokenizer.encode(text, add_special_tokens=True)
        cases.append({
            "text": text,
            "ids": plain.ids,
            "idsWithSpecialTokens": special.ids,
            "tokens": plain.tokens,
            "decoded": tokenizer.decode(plain.ids, skip_special_tokens=False),
        })
    write_json(name + ".expected.json", {"cases": cases})


def save_hf(name, tokenizer):
    tokenizer.save(os.path.join(OUT, name + ".tokenizer.json"), pretty=False)
    # what is saved is what is checked: reload it
    reloaded = Tokenizer.from_file(os.path.join(OUT, name + ".tokenizer.json"))
    hf_expected(name, reloaded)


# --- WordPiece, BERT pipeline (uncased) --------------------------------------------------------------------------
def bert(name, lowercase, strip_accents):
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", max_input_chars_per_word=100))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True,
                                                strip_accents=strip_accents, lowercase=lowercase)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(vocab_size=420, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    tok.train_from_iterator(CORPUS * 3, trainer)
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                       special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    save_hf(name, tok)
    return tok


bert_uncased = bert("wordpiece-uncased", True, None)
bert("wordpiece-cased", False, False)

# vocab.txt of the uncased tokenizer, read by the BERT tokenizer of transformers
vocab = bert_uncased.get_vocab()
with open(os.path.join(OUT, "wordpiece-uncased.vocab.txt"), "w", encoding="utf-8", newline="\n") as f:
    for token, _ in sorted(vocab.items(), key=lambda x: x[1]):
        f.write(token + "\n")
from transformers import BertTokenizerFast

bert_from_vocab = BertTokenizerFast(vocab=os.path.join(OUT, "wordpiece-uncased.vocab.txt"), do_lower_case=True)
hf_expected("wordpiece-vocab", bert_from_vocab.backend_tokenizer)

# --- Unigram with Metaspace (trained by tokenizers) ---------------------------------------------------------------
uni = Tokenizer(models.Unigram())
uni.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Replace(Regex(" {2,}"), " ")])
uni.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
uni.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
uni_trainer = trainers.UnigramTrainer(vocab_size=300, special_tokens=["<pad>", "<unk>", "<s>", "</s>"], unk_token="<unk>",
                                      shrinking_factor=0.75, max_piece_length=16, n_sub_iterations=2)
uni.train_from_iterator(CORPUS * 3, uni_trainer)
bos, eos = uni.token_to_id("<s>"), uni.token_to_id("</s>")
uni.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", eos)])
save_hf("unigram-metaspace", uni)

# --- Unigram with byte fallback, split-less Metaspace with prepend "first" and Precompiled-free pipeline --------
uni_vocab = json.loads(uni.to_str())["model"]["vocab"]
pieces = [p for p in uni_vocab if p[0] not in ("<pad>", "<unk>", "<s>", "</s>")]
byte_vocab = [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0]] + [["<0x%02X>" % b, 0.0] for b in range(256)] + pieces
ubf = Tokenizer(models.Unigram([tuple(p) for p in byte_vocab], unk_id=0, byte_fallback=True))
ubf.normalizer = normalizers.Sequence([normalizers.Strip(left=True, right=True), normalizers.NFC()])
ubf.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="first", split=False)
ubf.add_special_tokens(["<s>", "</s>"])
ubf.decoder = decoders.Sequence([decoders.Metaspace(replacement="\u2581", prepend_scheme="first", split=False),
                                 decoders.ByteFallback(), decoders.Fuse()])
ubf.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
save_hf("unigram-bytefallback", ubf)

# --- byte-level BPE --------------------------------------------------------------------------------------------
bl = Tokenizer(models.BPE())
bl.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
bl.decoder = decoders.ByteLevel()
bl.post_processor = processors.ByteLevel(trim_offsets=False)
bl_trainer = trainers.BpeTrainer(vocab_size=420, special_tokens=["<|endoftext|>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=2)
bl.train_from_iterator(CORPUS * 3, bl_trainer)
save_hf("bytelevel-bpe", bl)
bl_json = json.loads(bl.to_str())
with open(os.path.join(OUT, "bytelevel-bpe.vocab.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(bl_json["model"]["vocab"], f, ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(OUT, "bytelevel-bpe.merges.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write("#version: 0.2\n")
    for merge in bl_json["model"]["merges"]:
        f.write((merge if isinstance(merge, str) else " ".join(merge)) + "\n")

# the same with the legacy "a b" merges, prefix space and the RoBERTa post-processor
bl_legacy = json.loads(bl.to_str())
bl_legacy["model"]["merges"] = [" ".join(m) for m in bl_legacy["model"]["merges"]]
bl_legacy["pre_tokenizer"]["add_prefix_space"] = True
bl_legacy["post_processor"] = None
bl_legacy = Tokenizer.from_str(json.dumps(bl_legacy))
bl_legacy.add_special_tokens(["<s>", "</s>"])
bl_legacy.post_processor = processors.RobertaProcessing(("</s>", bl_legacy.token_to_id("</s>")),
                                                        ("<s>", bl_legacy.token_to_id("<s>")))
save_hf("bytelevel-bpe-prefix", bl_legacy)

# --- SentencePiece models ----------------------------------------------------------------------------------------
corpus_file = os.path.join(WORK, "corpus.txt")
with open(corpus_file, "w", encoding="utf-8", newline="\n") as f:
    for _ in range(3):
        for line in CORPUS:
            f.write(line + "\n")

# a small custom normalization table, compiled by the trainer into precompiled_charsmap
rules_file = os.path.join(WORK, "rules.tsv")
with open(rules_file, "w", encoding="utf-8", newline="\n") as f:
    # source code points <tab> target code points
    rules = {
        "FB01": "66 69",  # ﬁ -> fi
        "2460": "31",  # ① -> 1
        "FF21": "41", "FF22": "42", "FF23": "43",  # fullwidth ABC
        "3000": "20",  # ideographic space -> space
        "9": "20",  # tab -> space
        "A": "20",  # newline -> space
        "A0": "20",  # no-break space -> space
        "65 301": "E9",  # e + combining acute -> é
        "C9": "E9",  # É -> é
        "FEFF": "",  # byte order mark removed
    }
    for source, target in rules.items():
        f.write(source + "\t" + target + "\n")


def spm_train(name, **kwargs):
    prefix = os.path.join(WORK, name)
    spm.SentencePieceTrainer.train(input=corpus_file, model_prefix=prefix, minloglevel=2, **kwargs)
    with open(prefix + ".model", "rb") as f:
        data = f.read()
    with open(os.path.join(OUT, name + ".model"), "wb") as f:
        f.write(data)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    cases = []
    for text in TEXTS:
        ids = sp.encode(text)
        cases.append({"text": text, "ids": ids, "tokens": [sp.id_to_piece(i) for i in ids], "decoded": sp.decode(ids)})
    # decoding of control and unknown ids
    extra = []
    for ids in ([sp.bos_id()] + sp.encode("Hello world") + [sp.eos_id()], [sp.unk_id(), sp.unk_id()] + sp.encode("cat"),
                sp.encode("cat") + [sp.unk_id()] + sp.encode(" dog")):
        ids = [i for i in ids if i >= 0]
        extra.append({"ids": ids, "decoded": sp.decode(ids)})
    write_json(name + ".expected.json", {"cases": cases, "decodes": extra})
    return prefix + ".model"


spm_train("spm-unigram", model_type="unigram", vocab_size=200, normalization_rule_tsv=rules_file,
          user_defined_symbols=["[CLS]", "[SEP]"], character_coverage=1.0)
spm_train("spm-unigram-bytefallback", model_type="unigram", vocab_size=450, normalization_rule_name="identity",
          byte_fallback=True, character_coverage=0.98, add_dummy_prefix=True, remove_extra_whitespaces=False)
bpe_model = spm_train("spm-bpe", model_type="bpe", vocab_size=450, normalization_rule_name="identity", byte_fallback=True,
                      character_coverage=0.98, remove_extra_whitespaces=False)
spm_train("spm-bpe-nodummy", model_type="bpe", vocab_size=200, normalization_rule_tsv=rules_file,
          add_dummy_prefix=False, character_coverage=1.0, user_defined_symbols=["<|endoftext|>"])

# --- SentencePiece-style BPE in tokenizer.json (as converted for Llama-like models) ------------------------------
from transformers.convert_slow_tokenizer import SpmConverter, import_protobuf


def llama_like(model_file):
    proto = spm_pb2.ModelProto()
    with open(model_file, "rb") as f:
        proto.ParseFromString(f.read())
    vocab = {p.piece: i for i, p in enumerate(proto.pieces)}
    scores = {p.piece: p.score for p in proto.pieces}
    # merges: every split of a piece into two pieces, ordered as the converter of transformers orders them
    merges = []
    for piece, pid in vocab.items():
        local = []
        for i in range(1, len(piece)):
            left, right = piece[:i], piece[i:]
            if left in vocab and right in vocab:
                local.append((left, right, pid))
        local.sort(key=lambda x: (vocab[x[0]], vocab[x[1]]))
        merges.extend(local)
    merges.sort(key=lambda x: x[2])
    model = models.BPE(vocab=vocab, merges=[(a, b) for a, b, _ in merges], unk_token="<unk>", fuse_unk=True,
                       byte_fallback=True)
    tok = Tokenizer(model)
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse(),
                                     decoders.Strip(content=" ", left=1, right=0)])
    tok.add_special_tokens(["<unk>", "<s>", "</s>"])
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", vocab["<s>"])])
    return tok


save_hf("spm-bpe-hf", llama_like(bpe_model))

# --- Precompiled charsmap in tokenizer.json (as converted for T5/ALBERT-like models) ----------------------------
proto = spm_pb2.ModelProto()
with open(os.path.join(OUT, "spm-unigram.model"), "rb") as f:
    proto.ParseFromString(f.read())
pc = Tokenizer(models.Unigram([(p.piece, p.score) for p in proto.pieces], unk_id=0))
pc.normalizer = normalizers.Sequence([normalizers.Replace("``", '"'), normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap),
                                      normalizers.Lowercase(), normalizers.Replace(Regex(" {2,}"), " ")])
pc.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")])
pc.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")
pc.add_special_tokens(["<unk>", "<s>", "</s>"])
pc.add_tokens(["[CLS]", "[SEP]"])
pc.post_processor = processors.TemplateProcessing(single="[CLS]:0 $A:0 [SEP]:0",
                                                  special_tokens=[("[CLS]", pc.token_to_id("[CLS]")), ("[SEP]", pc.token_to_id("[SEP]"))])
save_hf("unigram-precompiled", pc)

# --- a kitchen sink of the other components, over a word-level vocabulary --------------------------------------
words = {"[UNK]": 0}
for line in CORPUS + TEXTS:
    for w in line.replace("\u00a0", " ").split():
        for token in (w, w.lower(), w.strip(".,!?:;()[]{}'\"")):
            words.setdefault(token, len(words))
words = dict(list(words.items())[:400])
ks = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
ks.normalizer = normalizers.Sequence([normalizers.NFKD(), normalizers.StripAccents(), normalizers.Lowercase(),
                                      normalizers.Strip(left=True, right=False), normalizers.Replace("``", '"')])
ks.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation(behavior="isolated"),
                                            pre_tokenizers.Digits(individual_digits=True)])
ks.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.Strip(content="t", left=1, right=0)])
ks.add_tokens(["[CLS]"])
ks.add_special_tokens(["[SEP]"])
ks.post_processor = processors.BertProcessing(("[SEP]", ks.token_to_id("[SEP]")), ("[CLS]", ks.token_to_id("[CLS]")))
save_hf("wordlevel-kitchen", ks)

ks2 = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
ks2.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Nmt(), normalizers.Prepend("> ")])
ks2.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=False),
                                             pre_tokenizers.Split(Regex("[aeiou]"), behavior="merged_with_previous"),
                                             pre_tokenizers.Split("th", behavior="merged_with_next", invert=False),
                                             pre_tokenizers.CharDelimiterSplit("x")])
ks2.decoder = decoders.BPEDecoder(suffix="</w>")
ks2.add_tokens([tokenizers_added := __import__("tokenizers").AddedToken("sat", single_word=True, lstrip=True, rstrip=False, normalized=True)])
save_hf("wordlevel-split", ks2)

ks3 = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
ks3.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Strip(), normalizers.Lowercase()])
ks3.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex("\\s+"), behavior="removed"),
                                             pre_tokenizers.Split(Regex("[.,!?]"), behavior="contiguous", invert=False),
                                             pre_tokenizers.Split(Regex("o"), behavior="isolated", invert=True)])
ks3.decoder = decoders.WordPiece(prefix="##", cleanup=False)
save_hf("wordlevel-invert", ks3)
print("done")
