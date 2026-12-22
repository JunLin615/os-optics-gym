"""Compare a local Kit search with a scaled eyepiece from OS Lens."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

from ..records import canonical, digest, require, unique_fields
from .agent import Agent, request
from .baseline import peak
from .design import lens_model, named
from .tasks import Spec
from .transcript import replay

POLICY = "eyepiece-v1"
LIMITS = {"calls": 17, "work": 41}
FACE = {"element": "L1", "surface": "S2"}


def _reference_faces(reference, element):
    models = reference["optical_models"]
    group, = [m["model"] for m in models if m["model"]["model_kind"] == "COMPOUND"]
    member = named(group["members"], "member_id", element)
    return named(models, "model_id", member["model_id"])["model"]["surfaces"]


def _scaled_radius(project, references):
    """Match the second lens by its curved face, then reuse its scale on L1."""
    second = lens_model(project, "L2")["surfaces"]
    i, = [i for i, f in enumerate(second) if "radius_mm" in f]
    for source in references:
        face = _reference_faces(source, "L2")[i]
        if "radius_mm" in face:
            scale = Decimal(second[i]["radius_mm"]) / Decimal(face["radius_mm"])
            rear = _reference_faces(source, "L1")[1]
            return float(scale * Decimal(rear["radius_mm"]))
    raise ValueError("No matching eyepiece")


def _rank(reading, samples):
    worst = peak(reading["evidence"]) if reading["available"] else None
    return (not reading["meets"], -samples, float("inf") if worst is None else worst)


def choose(call, seed):
    """Policy inputs are limited to tool responses and the chosen sampling seed."""
    def run(tool, **args):
        response = call(tool, **args)
        require(response["ok"], f'{tool} failed: {response["error"]}')
        return response["result"]

    initial = run("inspect")["project"]
    matches = run("retrieve", focal_mm=[25, 26])["matches"]
    references = [run("retrieve", record_id=m["record_id"])["project"]
                  for m in sorted(matches, key=lambda m: m["source_efl"]["value"])]
    run("measure")
    search = run("fork")["branch"]
    action = FACE | {"op": "radius", "unit": "mm"}
    raw = float(_reference_faces(references[0], "L1")[1]["radius_mm"])
    rejected = call("edit", action=action | {"value": raw})
    require(rejected["error"] == "invalid_edit", "Expected the unscaled radius to be refused")
    run("optimize", **FACE, lower_mm=-45, upper_mm=-20, evaluations=10)
    offsets = FACE | {"half_range_mm": 0.08, "samples": 3, "seed": seed}
    trials = run("tolerance", **offsets)["study"]

    run("switch", branch="b0")
    scaled = run("fork")["branch"]
    run("edit", action=action | {"value": _scaled_radius(initial, references)})
    alternative = run("tolerance", **offsets)["study"]
    pair = run("compare", branch=search)
    base = run("compare", branch="b0")["other"]
    ranks = {search: _rank(pair["other"], trials["met"]),
             scaled: _rank(pair["current"], alternative["met"]),
             "b0": _rank(base, 0)}
    winner = min(ranks, key=ranks.get)
    if winner != scaled:
        run("switch", branch=winner)
    run("submit")


def _eyepiece(spec):
    require(spec.parent.split == "train" and spec.kind == "refine" and spec.profile == "auto",
            "Select a training eyepiece refinement")


def example(spec, seed=24):
    _eyepiece(spec)
    with Agent(spec, **LIMITS, policy=POLICY, seed=seed) as agent:
        choose(agent.call, seed)
        return agent.finish()


def verify(saved, spec, seed=24, *, expected_sha256=None):
    """Check both the session physics and the decisions of this particular script."""
    _eyepiece(spec)
    fresh = replay(saved, spec, **LIMITS, policy=POLICY, seed=seed, expected_sha256=expected_sha256)
    steps = iter(fresh["steps"])

    def checked_call(tool, **args):
        step = next(steps, None)
        require(step is not None and canonical(step["command"]) ==
                canonical(request(step["before"], tool, **args)), "Scripted decision changed")
        return step["response"]

    choose(checked_call, seed)
    require(next(steps, None) is None, "Extra decision")
    return fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("ramsden", "huygens"), default="ramsden")
    parser.add_argument("--seed", type=int, default=0, help="Task seed")
    parser.add_argument("--sampling-seed", type=int, default=24, help="Paired tolerance seed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="New JSON file with calls, evidence and notices")
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--expected-sha256", help="Trusted canonical session digest for replay")
    parser.add_argument("--project", type=Path, help="New native Project file")
    args = parser.parse_args()
    if args.expected_sha256 is not None and not args.replay:
        parser.error("Use --expected-sha256 with --replay")
    try:
        spec = Spec(args.source, "refine", args.seed)
        if args.replay:
            saved = json.loads(args.replay.read_bytes(), object_pairs_hook=unique_fields)
            result = verify(saved, spec, args.sampling_seed, expected_sha256=args.expected_sha256)
        else:
            result = example(spec, args.sampling_seed)
        if args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                stream.write(canonical(result) + "\n")
        if args.project:
            with args.project.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(result["submitted"], indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for step in result["steps"]:
        reply = step["response"]
        if reply["error"]:
            print("Recovered from", reply["error"])
        if step["command"]["tool"] == "tolerance":
            study = reply["result"]["study"]
            print(step["before"]["branch"], "radius (mm)", study["nominal_mm"],
                  "peak RMS (um)", peak(reply["result"]["reading"]["evidence"]),
                  "met", study["met"], "of", len(study["samples"]))
    final = result["steps"][-1]["response"]
    print("Submitted", final["observation"]["branch"], "meets goals", final["result"]["meets"],
          "remaining", final["observation"]["remaining"])
    print("Session", digest(result))


if __name__ == "__main__":
    main()
