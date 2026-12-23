"""One supervised assistant action per causal example, with right padding."""

from dataclasses import dataclass

import torch

from ..dialogue import qwen
from ..records import integer, require

IGNORE = -100


@dataclass(frozen=True)
class Window:
    context: int = 2048
    action: int = 192

    def __post_init__(self):
        require(integer(self.context, minimum=2) and integer(self.action, minimum=1)
                and self.action < self.context, "Invalid token window")


@dataclass(frozen=True)
class Example:
    ids: tuple[int, ...]
    prompt_size: int
    dropped: int


def prompt(view, codec, window):
    """Use the same reserve at training and inference, independent of the unseen answer."""
    chat = qwen.messages(view)
    pairs = (len(chat) - 2) // 2
    for dropped in range(max(1, pairs)):
        text = qwen.render(chat[:2] + chat[2 + 2 * dropped:])
        ids = codec.encode(text)
        if len(ids) <= window.context - window.action:
            return ids, dropped
    raise ValueError("Window cannot retain the brief and latest complete exchange")


def example(turn, codec, window):
    ids, dropped = prompt(turn["context"], codec, window)
    answer = qwen.completion(qwen.assistant(turn["target"]))
    target = codec.encode(answer)
    require(len(target) <= window.action and target[-1] == codec.end,
            "Cannot fit the complete action")
    require(codec.encode(codec.decode(ids) + answer) == ids + target, "Unstable prompt boundary")
    return Example(tuple(ids + target), len(ids), dropped)


def batch(examples, pad):
    """Return unshifted labels. The causal loss shifts them against the preceding logits."""
    require(bool(examples), "Empty batch")
    width = max(len(row.ids) for row in examples)
    inputs = torch.full((len(examples), width), pad, dtype=torch.long)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, IGNORE)
    for i, row in enumerate(examples):
        n = len(row.ids)
        inputs[i, :n] = torch.tensor(row.ids)
        mask[i, :n] = 1
        labels[i, row.prompt_size:n] = inputs[i, row.prompt_size:n]
    return {"input_ids": inputs, "attention_mask": mask, "labels": labels}
