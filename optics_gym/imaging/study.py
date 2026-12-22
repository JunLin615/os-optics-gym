"""Regenerate an imaging task set and its one-surface baseline offline."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from ..records import canonical, digest, integer, require, unique_fields
from .baseline import baseline, peak
from .engine import check_measurement
from .sources import ROOT, SOURCES, check_partition
from .tasks import Spec, generate, verify


def selection(split, seed):
    """Assign the same three consecutive conditions within each source family."""
    require(split in ("train", "evaluation"), "Select train or evaluation")
    require(integer(seed, minimum=0) and integer(seed + 2), "Invalid starting seed")
    check_partition(SOURCES)
    return [Spec(source.name, kind, seed + i) for source in SOURCES if source.split == split
            for i, kind in enumerate(("refine", "repair", "redesign"))]


def case(spec):
    task = generate(spec)
    require(task["status"] == "verified", "Unresolved task")
    # The baseline receives a detached, newly generated brief only.
    return {"task": task, "baseline": baseline(deepcopy(task["brief"]))}


def _header(split, seed):
    return {"schema": "gym.imaging-study.v1", "split": split, "seed": seed,
            "license": (ROOT / "LICENSE").read_text(encoding="utf-8")}


def study(split, seed=0):
    cases = [case(s) for s in selection(split, seed)]
    require(len({digest(c["task"]["brief"]) for c in cases}) == len(cases), "Duplicate brief")
    return _header(split, seed) | {"cases": cases}


def check_case(saved, spec):
    require(type(saved) is dict and saved.keys() == {"task", "baseline"}, "Expected one study case")
    brief = verify(saved["task"], spec)
    recorded = deepcopy(saved["baseline"])
    require(type(recorded) is dict and type(recorded.get("trials")) is list, "Missing baseline trials")
    fresh = baseline(brief)
    for old, new in zip(recorded["trials"], fresh["trials"], strict=True):
        require(type(old) is dict, "Invalid baseline trial")
        if new["evidence"] is not None:
            check_measurement(old.get("evidence"), new["evidence"])
            old["evidence"] = new["evidence"]
    require(canonical(recorded) == canonical(fresh), "Baseline changed")
    return digest(brief)


def replay(saved, split, seed=0):
    """Compare to the caller's split and seed, never a selection from the file."""
    specs = selection(split, seed)
    require(type(saved) is dict and type(saved.get("cases")) is list
            and len(saved["cases"]) == len(specs), "Invalid study size")
    header = {k: v for k, v in saved.items() if k != "cases"}
    require(canonical(header) == canonical(_header(split, seed)), "Study inputs changed")
    ids = {check_case(c, s) for c, s in zip(saved["cases"], specs, strict=True)}
    require(len(ids) == len(specs), "Duplicate brief")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "evaluation"))
    parser.add_argument("--seed", type=int, default=0, help="First of three consecutive seeds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="New private file including witnesses and the MIT notice")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    try:
        if args.replay:
            result = json.loads(args.replay.read_bytes(), object_pairs_hook=unique_fields)
            replay(result, args.split, args.seed)
        else:
            result = study(args.split, args.seed)
        if args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                stream.write(canonical(result) + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for item in result["cases"]:
        task, run = item["task"], item["baseline"]
        spec, trials, chosen = task["spec"], run["trials"], run["chosen"]
        best = peak(trials[chosen]["evidence"]) if chosen is not None else None
        print(spec["source"], spec["kind"], "measurements", run["measurements"],
              "peak RMS (um)", peak(trials[0]["evidence"]), "->", best, "met goals", run["success"])
    print("Private study", digest(result))


if __name__ == "__main__":
    main()
