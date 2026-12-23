"""Matched validation with separate free-form parsing and live constrained tool calls."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from ..checkpoint import read, save
from ..curriculum.tasks import LEVELS, Lesson
from ..dialogue.client import prefix
from ..records import canonical, digest, require
from . import decode, policy, rollout

LESSONS = tuple(Lesson("telephoto", level, seed) for level in LEVELS for seed in (0, 1, 2))
REPLICAS = (21, 22)


def stream(spec, replica):
    """Separate CPU draws between tasks and pair them across policies."""
    return int(digest({"lesson": asdict(spec), "replica": replica})[:8], 16)


def first_view(item):
    conversation = item["record"]["conversation"]
    first = item["decisions"][0]["call_id"]
    i = next(i for i, call in enumerate(conversation["messages"][1::2]) if call["call_id"] == first)
    return prefix(conversation, i)


def summarize(cases, name):
    free = [case["greedy"][name] for case in cases if case["greedy"]]
    results = [case["runs"][name]["result"] for case in cases]
    ends = [r["outcome"] for r in results if r["outcome"] is not None]
    errors = [e["worst_um"] for e in ends if e["worst_um"] is not None]
    return {"episodes": len(results), "greedy": len(free),
            "parsed": sum(d["parsed"] is not None for d in free),
            "generated_calls": sum(r["policy_calls"] for r in results),
            "host_calls": sum(len(r["host_calls"]) for r in results),
            "tokens": sum(r["tokens"] for r in results), "sampled": sum(r["sampled"] for r in results),
            "changes": {k: sum(r["changes"][k] for r in results) for k in ("edit", "optimize")},
            "charges": {k: sum(r["usage"][k] for r in results)
                        for k in ("calls", "work", "failed_calls", "kit_trials")},
            "submissions": len(ends), "met": sum(e["meets"] for e in ends),
            "failed": dict(Counter(c for e in ends for c in e["failed"])),
            "unavailable": len(ends) - len(errors),
            "mean_worst_um": fmean(errors) if errors else None,
            "max_worst_um": max(errors, default=None)}


def compare(models, lessons=LESSONS, *, diagnostic=True, saved=None):
    """Create a panel or verify one with independently reloaded decoders."""
    cases, seeds = [], set()
    for lesson in lessons:
        for replica in REPLICAS:
            seed = stream(lesson, replica)
            require(seed not in seeds, "Repeated validation stream")
            seeds.add(seed)
            runs, greedy = {}, {}
            for name, model in models.items():
                if saved is None:
                    item = rollout.episode(model, lesson, "validation", seed)
                else:
                    item = saved["cases"][len(cases)]["runs"][name]
                    rollout.check(item, model, lesson, "validation", seed)
                if diagnostic and replica == REPLICAS[0]:
                    greedy[name] = model.greedy(first_view(item))
                runs[name] = item
            require(len({r["record"]["session"]["brief_sha256"] for r in runs.values()}) == 1,
                    "Unmatched validation briefs")
            cases.append({"lesson": asdict(lesson), "replica": replica,
                          "seed": seed, "runs": runs, "greedy": greedy})
    panel = {"schema": "gym.call-validation.v1", "cases": cases,
             "summary": {name: summarize(cases, name) for name in models}}
    require(saved is None or canonical(saved) == canonical(panel), "Changed validation panel")
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    policy.cpu(815)
    data = compare(decode.pair(args.experiment))
    save(args.output, data)
    checked = compare(decode.pair(args.experiment), saved=read(args.output))
    print("replayed", digest(checked))
    for name, stats in checked["summary"].items():
        print(name, canonical(stats))


if __name__ == "__main__":
    main()
