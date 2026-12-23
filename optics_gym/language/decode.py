"""Generate Qwen calls from the public conversation. No private lesson or target input."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..checkpoint import read
from ..dialogue import qwen
from ..records import digest, require
from . import policy
from .batches import Window, prompt
from .codec import Codec


@dataclass(frozen=True)
class Decoder:
    model: torch.nn.Module
    codec: Codec
    window: Window
    identity: str

    @classmethod
    def load(cls, path, expected):
        model, codec, window, _ = policy.restore(path, expected)
        return cls(model, codec, window, expected)

    @torch.inference_mode()
    def greedy(self, view):
        """One unconstrained parsing diagnostic without dispatch or intervention."""
        ids, dropped = prompt(view, self.codec, self.window)
        tokens, cache = [], None
        inputs = ids
        for _ in range(self.window.action):
            output = self.model(torch.tensor([inputs]), cache=cache, use_cache=True, logits_to_keep=1)
            scores = output.logits[0, -1]
            require(torch.isfinite(scores).all().item(), "Nonfinite model output")
            token = scores.argmax().item()
            tokens.append(token)
            if token == self.codec.end:
                break
            inputs, cache = [token], output.cache
        text = self.codec.decode(tokens)
        try:
            require(all(t < self.codec.size for t in tokens), "Token outside vocabulary")
            parsed = qwen.parse(text, view)
        except ValueError:
            parsed = None
        return {"prompt_sha256": digest(ids), "dropped": dropped, "tokens": tokens,
                "text": text, "parsed": parsed}

    @torch.inference_mode()
    def sample(self, view, calls, generator):
        """Normalize over distinct legal next tokens at each branch of the call prefix."""
        ids, dropped = prompt(view, self.codec, self.window)
        paths = []
        for call in calls:
            text = qwen.completion(qwen.assistant(call))
            path = self.codec.encode(text)
            require(len(path) <= self.window.action and path[-1] == self.codec.end
                    and path not in paths, "Invalid or repeated candidate")
            require(self.codec.encode(self.codec.decode(ids) + text) == ids + path,
                    "Unstable candidate boundary")
            paths.append(path)
        require(len(paths) >= 2, "Expected a policy choice")
        tokens, choices = [], []
        while not tokens or tokens[-1] != self.codec.end:
            i = len(tokens)
            allowed = sorted({p[i] for p in paths})
            if len(allowed) == 1:
                token = allowed[0]
            else:
                logits = self.model(torch.tensor([ids + tokens]), use_cache=False,
                                    logits_to_keep=1).logits[0, -1]
                logp = torch.log_softmax(logits[allowed].double(), dim=0)
                require(torch.isfinite(logp).all().item(), "Nonfinite token probabilities")
                index = torch.multinomial(logp.exp(), 1, generator=generator).item()
                token = allowed[index]
                choices.append({"position": i, "allowed": allowed, "logp": logp[index].item()})
            tokens.append(token)
            paths = [p for p in paths if p[i] == token]
        call = qwen.parse(self.codec.decode(tokens), view)
        require(call in calls, "Generated call differs from the menu")
        return call, {"call_id": call["call_id"], "prompt": ids, "dropped": dropped,
                      "tokens": tokens, "choices": choices}


def pair(directory):
    """Check that the two policies belong to one supervised experiment."""
    directory = Path(directory)
    report = read(directory / "experiment.json")
    manifest = read(directory / "trained/manifest.json")
    require(digest(manifest) == report["trained"] and manifest["provenance"]["kind"] == "sft"
            and manifest["provenance"]["initial"] == report["initial"], "Unmatched SFT policies")
    return {name: Decoder.load(directory / name, report[name]) for name in ("initial", "trained")}
