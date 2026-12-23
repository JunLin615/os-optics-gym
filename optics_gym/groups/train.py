"""Run a small CPU GRPO experiment on the G11 teaching briefs, then validate separately."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch

from ..checkpoint import read, save
from ..language import policy, validation
from ..language.turns import SOURCES
from ..records import canonical, digest, require
from . import Plan, frozen, sample
from .objective import CLIP, WORK_PRICE, objective, prepare

PLANS = tuple(Plan(source.lesson, 31 + i, 6) for i, source in enumerate(SOURCES))
PASSES = 2
SGD = {"lr": 0.03, "momentum": 0., "weight_decay": 0., "foreach": False, "fused": False}


def starting_point(experiment):
    """Use a trusted local tiny SFT run. Check ancestry before any weight load."""
    root = Path(experiment)
    report = read(root / "experiment.json")
    initial = read(root / "initial/manifest.json")
    trained = read(root / "trained/manifest.json")
    origin = initial["provenance"]
    recipe = trained["provenance"]
    require(digest(initial) == report["initial"] and origin["kind"] == "tiny"
            and digest(trained) == report["trained"] and recipe["kind"] == "sft"
            and recipe["initial"] == report["initial"]
            and [s["selection"] for s in origin["sources"]] == [asdict(s) for s in SOURCES],
            "Expected a tiny G11 supervised experiment")
    return root / "trained", report["trained"]


def learn(directory, expected, batch, destination):
    """Advance one verified batch. Keep the behavior distribution fixed across both passes."""
    require(batch.policy == expected, "Stale training batch")
    policy.cpu(0)
    model, codec, window, _ = policy.restore(directory, expected)
    # Match rollout mode with autograd enabled. No dropout or random batches.
    optimizer = torch.optim.SGD(model.parameters(), **SGD)
    steps = []
    for epoch in range(PASSES):
        optimizer.zero_grad(set_to_none=True)
        loss, stats = objective(model, batch)
        if epoch == 0:
            require(all(abs(r - 1) <= 2e-6 for row in stats["ratios"] for r in row),
                    "Wrong behavior probabilities")
        if not any(stats["advantages"]):
            break
        loss.backward()
        norm = math.hypot(*(p.grad.norm().item() for p in model.parameters() if p.grad is not None))
        require(math.isfinite(norm), "Nonfinite gradient")
        optimizer.step()
        require(all(torch.isfinite(p).all().item() for p in model.parameters()), "Nonfinite weights")
        steps.append(stats | {"gradient_l2": norm})
    with torch.no_grad():
        _, after = objective(model, batch)
    recipe = {"kind": "grpo", "parent": expected, "group_sha256": batch.group_sha256,
              "device": "cpu", "precision": "float32", "seed": 0, "optimizer": "SGD",
              "settings": SGD, "passes": PASSES, "reference_penalty": 0., "clip": CLIP,
              "work_price": WORK_PRICE, "rewards": list(batch.rewards),
              "steps": steps, "after": after}
    return policy.snapshot(destination, model, codec, window, recipe)


def entry(plan, group, destination, updated):
    """Bind the saved update to raw decisions and separately total the policy charges."""
    manifest = read(destination / "manifest.json")
    recipe = manifest["provenance"]
    require(digest(manifest) == updated and recipe["group_sha256"] == digest(group)
            and recipe["parent"] == group["policy"], "Unmatched update")
    results = [a["result"] for a in group["attempts"]]
    return {"plan": asdict(plan), "parent": recipe["parent"], "policy": updated,
            "group_sha256": recipe["group_sha256"], "updates": len(recipe["steps"]),
            "sampled": sum(r["sampled"] for r in results),
            "submitted": sum(r["outcome"] is not None for r in results),
            "met": sum(bool(r["outcome"] and r["outcome"]["meets"]) for r in results),
            "charges": {k: sum(r["usage"][k] for r in results) for k in results[0]["usage"]}}


def check_plans(plans):
    require(type(plans) is tuple and 1 <= len(plans) <= 16
            and all(type(p) is Plan for p in plans), "Expected 1 to 16 training groups")
    streams = [seed for plan in plans for seed in plan.streams]
    require(len(set(streams)) == len(streams), "Repeated training stream")


def fit(experiment, output, plans=PLANS):
    """No validation inputs. Reload each newly saved policy to collect the next group."""
    check_plans(plans)
    directory, key = starting_point(experiment)
    root = Path(output)
    root.mkdir(parents=True)
    report = {"schema": "gym.optical-grpo.v1", "sft": key, "groups": []}
    for index, plan in enumerate(plans):
        path = root / f"group-{index}.json"
        save(path, sample(plan, directory, key))
        group = read(path)
        batch = prepare(group, plan, directory, key)
        destination = root / f"policy-{index}"
        key = learn(directory, key, batch, destination)
        report["groups"].append(entry(plan, group, destination, key))
        directory = destination
    save(root / "training.json", report)
    return report


def validate(experiment, output, lessons=validation.LESSONS):
    """Pair G11 streams and budgets. Reload both policies and recheck every submission."""
    directory, start = starting_point(experiment)
    root = Path(output)
    report = read(root / "training.json")
    require(report["sft"] == start, "Wrong supervised run")
    last = len(report["groups"]) - 1

    def models():
        return {"sft": frozen(directory, start),
                "grpo": frozen(root / f"policy-{last}", report["groups"][last]["policy"])}

    path = root / "validation.json"
    save(path, validation.compare(models(), lessons, diagnostic=False))
    return validation.compare(models(), lessons, diagnostic=False, saved=read(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="trusted local G11 tiny experiment")
    parser.add_argument("output", type=Path, help="new directory for training and validation")
    args = parser.parse_args()
    training = fit(args.experiment, args.output)
    print("training", digest(training), flush=True)
    for group in training["groups"]:
        print(group["policy"], group["updates"], "steps", group["met"], "met the brief",
              group["charges"]["work"], "work", flush=True)
    panel = validate(args.experiment, args.output)
    print("replayed", digest(panel))
    for name, summary in panel["summary"].items():
        print(name, canonical(summary))


if __name__ == "__main__":
    main()
