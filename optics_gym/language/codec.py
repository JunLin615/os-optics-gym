"""Tokenize only the supported Qwen tool-call format. All tokenizer inputs are local."""

from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from ..checkpoint import read
from ..dialogue import qwen
from ..records import require

SPECIAL = ("<|endoftext|>", "<|im_start|>", qwen.END)


class Codec:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.size = tokenizer.get_vocab_size()
        self.identity = sha256(tokenizer.to_str().encode()).hexdigest()
        self.pad, self.start, self.end = (tokenizer.token_to_id(s) for s in SPECIAL)
        require(all(tokenizer.token_to_id(s) is not None
                    and self.encode(s) == [tokenizer.token_to_id(s)] for s in SPECIAL),
                "Expected Qwen's atomic turn markers")

    def encode(self, text):
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        require(self.decode(ids) == text, "Tokenization lost text")
        return ids

    def decode(self, ids):
        return self._tokenizer.decode(list(ids), skip_special_tokens=False)

    def save(self, path):
        self._tokenizer.save(str(path), pretty=False)

    @classmethod
    def read(cls, path):
        return cls(Tokenizer.from_file(str(path)))


def local(directory):
    """Load local JSON for the pinned tool template. No loader code or Hub access."""
    directory = Path(directory)
    template = read(directory / "tokenizer_config.json").get("chat_template")
    require(type(template) is str and sha256(template.encode()).hexdigest() == qwen.TEMPLATE_SHA256,
            "Expected the pinned Qwen chat template")
    return Codec.read(directory / "tokenizer.json")


def fixture(turns):
    """Train a tiny byte BPE on the verified training turns only."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=768, show_progress=False, special_tokens=list(SPECIAL),
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()))
    texts = (qwen.render(qwen.messages(t["context"])) + qwen.completion(qwen.assistant(t["target"]))
             for t in turns)
    tokenizer.train_from_iterator(texts, trainer)
    return Codec(tokenizer)
