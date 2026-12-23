"""Local CPU Qwen2 policies. A snapshot is complete only after its manifest is published."""

from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from ..checkpoint import read, save
from ..dialogue import qwen
from ..records import digest, integer, require
from .batches import Window
from .codec import Codec


def cpu(seed):
    require(integer(seed, minimum=0), "Invalid CPU seed")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def tiny(codec, window):
    """Exercise the real causal model without downloading any weights."""
    config = Qwen2Config(
        vocab_size=codec.size, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
        max_position_embeddings=window.context, pad_token_id=codec.pad,
        bos_token_id=codec.pad, eos_token_id=codec.end,
        attention_dropout=0., tie_word_embeddings=False, attn_implementation="sdpa")
    return Qwen2ForCausalLM(config)


def _check(model, codec, window):
    config = model.config
    require(config.vocab_size >= codec.size and config.eos_token_id == codec.end
            and config.pad_token_id in (None, codec.pad), "Model/tokenizer mismatch")
    require(config.max_position_embeddings >= window.context, "Insufficient model context")
    require(config.attention_dropout == 0, "Expected zero attention dropout")


def local(directory, codec, window):
    """Read a trusted single-file Qwen2 causal model. No auto classes or remote code."""
    directory = Path(directory)
    config = read(directory / "config.json")
    require(config.get("model_type") == "qwen2" and "quantization_config" not in config
            and (directory / "model.safetensors").is_file()
            and not (directory / "adapter_config.json").exists(),
            "Expected a full local Qwen2 safetensors file")
    model, info = Qwen2ForCausalLM.from_pretrained(
        directory, local_files_only=True, token=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    require(not any(info.values()), "Incomplete or unexpected model weights")
    _check(model, codec, window)
    return model


def _files(directory):
    result = {}
    for path in directory.iterdir():
        if path.name != "manifest.json":
            with path.open("rb") as stream:
                result[path.name] = file_digest(stream, "sha256").hexdigest()
    return result


def snapshot(directory, model, codec, window, provenance):
    """Write a new inference checkpoint. Keep the returned digest with the experiment."""
    _check(model, codec, window)
    directory = Path(directory)
    directory.mkdir(parents=True)
    model.save_pretrained(directory, max_shard_size="10GB")
    require((directory / "model.safetensors").is_file(), "Expected a single weights file")
    codec.save(directory / "tokenizer.json")
    manifest = {"schema": "gym.qwen-policy.v1", "provenance": provenance,
                "template_sha256": qwen.TEMPLATE_SHA256, "tokenizer_sha256": codec.identity,
                "window": asdict(window), "files": _files(directory),
                "packages": {p: version(p) for p in ("torch", "transformers", "tokenizers",
                                                       "safetensors")}}
    save(directory / "manifest.json", manifest)
    return digest(manifest)


def restore(directory, expected):
    """Verify the snapshot against a separately retained identity before loading tensors."""
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    require(digest(manifest) == expected and manifest["schema"] == "gym.qwen-policy.v1"
            and manifest["template_sha256"] == qwen.TEMPLATE_SHA256
            and _files(directory) == manifest["files"], "Policy checkpoint changed")
    window = Window(**manifest["window"])
    codec = Codec.read(directory / "tokenizer.json")
    require(codec.identity == manifest["tokenizer_sha256"], "Tokenizer changed")
    return local(directory, codec, window).eval(), codec, window, manifest["provenance"]
