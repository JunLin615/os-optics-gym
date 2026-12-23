"""One reproducible epoch of supervised Qwen2 training on verified optical decisions."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from ..checkpoint import save
from ..records import digest, require
from . import codec, policy
from .batches import IGNORE, Window, batch, example
from .turns import collect


def action_loss(model, inputs):
    """Score each action token from its predecessor. Avoid projecting the whole prompt."""
    labels = inputs["labels"][:, 1:]
    active = labels != IGNORE
    targets = labels[active]
    require(targets.numel() > 0, "Missing action targets")
    hidden = model.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                         use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[:, :-1][active])
    loss = cross_entropy(logits, targets)
    require(torch.isfinite(loss).item(), "Nonfinite action loss")
    return loss, targets.numel()


def _batches(rows, pad):
    for i in range(0, len(rows), 2):
        yield batch(rows[i:i + 2], pad)


@torch.no_grad()
def evaluate(model, rows, pad):
    model.eval()
    nll, count = 0., 0
    for inputs in _batches(rows, pad):
        loss, n = action_loss(model, inputs)
        nll += loss.item() * n
        count += n
    return {"tokens": count, "nats_per_token": nll / count}


def update(model, inputs, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, n = action_loss(model, inputs)
    loss.backward()
    norm = math.hypot(*(p.grad.norm().item() for p in model.parameters() if p.grad is not None))
    require(math.isfinite(norm), "Nonfinite gradient")
    optimizer.step()
    return {"tokens": n, "nats_per_token": loss.item(), "gradient_l2": norm}


def fit(directory, *, weights=None, window=Window(), seed=815, shuffle_seed=816):
    """Start a fresh run. The only labels come from regenerated training conversations."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    turns, sources = collect()
    policy.cpu(seed)
    if weights is None:
        tokenizer = codec.fixture(turns)
        model = policy.tiny(tokenizer, window)
        rate = 0.003
    else:
        tokenizer = codec.local(weights)
        model = policy.local(weights, tokenizer, window)
        rate = 0.00001

    rows = [example(turn, tokenizer, window) for turn in turns]
    start = {"kind": "tiny" if weights is None else "local", "seed": seed,
             "parameters": sum(p.numel() for p in model.parameters()),
             "sources": sources, "sources_sha256": digest(sources),
             "examples_sha256": digest([asdict(row) for row in rows])}
    initial = policy.snapshot(directory / "initial", model, tokenizer, window, start)
    before = evaluate(model, rows, tokenizer.pad)
    settings = {"lr": rate, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.,
                "foreach": False, "fused": False}
    optimizer = torch.optim.AdamW(model.parameters(), **settings)
    generator = torch.Generator().manual_seed(shuffle_seed)
    order = torch.randperm(len(rows), generator=generator).tolist()
    shuffled = [rows[i] for i in order]
    steps = [update(model, x, optimizer) for x in _batches(shuffled, tokenizer.pad)]
    after = evaluate(model, rows, tokenizer.pad)
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), "Nonfinite weights")
    recipe = {"kind": "sft", "initial": initial, "shuffle_seed": shuffle_seed, "order": order,
              "epochs": 1, "batch": 2, "precision": "float32", "device": "cpu",
              "attention": "sdpa", "optimizer": "AdamW", "settings": settings, "steps": steps,
              "before": before, "after": after}
    trained = policy.snapshot(directory / "trained", model, tokenizer, window, recipe)
    report = {"initial": initial, "trained": trained, "before": before, "after": after}
    save(directory / "experiment.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new local output directory")
    parser.add_argument("--weights", type=Path, help="trusted local Qwen2 directory")
    parser.add_argument("--context", type=int, default=2048)
    args = parser.parse_args()
    result = fit(args.directory, weights=args.weights, window=Window(args.context))
    for name in ("initial", "trained"):
        print(name, result[name])
    print("training action tokens", result["before"]["tokens"])
    print("nats/token", result["before"]["nats_per_token"], "to", result["after"]["nats_per_token"])


if __name__ == "__main__":
    main()
