"""Compare a frozen CPU update with its initial actor and a curvature search."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from .. import checkpoint
from ..imaging.baseline import estimate, peak
from ..imaging.engine import check_measurement, measure
from ..imaging.sources import SOURCES, check_partition, search
from ..imaging.tasks import Spec, meets
from ..records import canonical, digest, require
from .environment import CALLS, DECISIONS, PERCENT, SUBMIT, VERSION, WORK, Refinement
from .rollout import SEED
from .update import update

TASKS = tuple(Spec(name, "refine", seed) for name in ("triplet", "four") for seed in range(3))
CLIENTS = ("initial", "updated", "scripted")


def _initial(trained, expected):
    # Rebuild the comparison policy before any optical evaluation.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        policy = type(trained)(trained.observation_space, trained.action_space,
                               lambda _: 0., net_arch=trained.net_arch)
    policy.set_training_mode(False)
    require(digest({k: v.tolist() for k, v in policy.state_dict().items()}) == expected,
            "Initial actor changed")
    return policy


def _scripted(obs, step):
    """Use only measured probes. Reconstruct worst RMS in units of the task limit."""
    lower, upper = (PERCENT.index(percent) + 1 for percent in (90, 110))
    if step < 2:
        return (lower, upper)[step]

    def radius(index):
        q = float(obs["history"][index])
        return 1 / q - 1 if q > 0 else None

    target = estimate(radius(0), radius(lower), radius(upper))
    if target is None:
        # Fall back to the best observed setting, preferring the start on a tie.
        best = max((0, lower, upper), key=lambda i: obs["history"][i])
        return best or PERCENT.index(100) + 1
    allowed = [i for i, p in enumerate(PERCENT, start=1) if p <= 120 and obs["mask"][i]]
    return min(allowed, key=lambda i: abs(PERCENT[i - 1] / 100 - target))


def _outcome(session, decisions):
    """Retrace the submitted Project outside the policy budget before counting it."""
    steps, project = session["steps"], session["submitted"]
    first = steps[0]["response"]["result"]["brief"]
    final = steps[-1]["response"]["result"]
    fresh = measure(project)
    check_measurement(final["evidence"], fresh)
    require(final["meets"] == meets(first, project, fresh), "Submission goals changed")
    reads = [s["response"]["result"] for s in steps if s["command"]["tool"] in ("measure", "submit")]
    return {"success": final["meets"], "available": final["available"],
            "initial_um": peak(reads[0]["evidence"]) if reads[0]["available"] else None,
            "worst_um": peak(fresh) if final["available"] else None,
            "invalid": sum(not d["valid"] for d in decisions),
            "unavailable": sum(not r["available"] for r in reads),
            "measurements": len(reads),
            "calls": sum(s["response"]["cost"]["calls"] for s in steps),
            "work": sum(s["response"]["cost"]["work"] for s in steps)}


def _episode(task, label, policy):
    decisions = []
    with Refinement(task) as env:
        obs, _ = env.reset()
        for step in range(DECISIONS):
            if step == DECISIONS - 1:
                action, by = SUBMIT, "client"
            elif label == "scripted":
                action, by = _scripted(obs, step), label
            else:
                chosen, _ = policy.predict(obs, deterministic=True)
                action, by = int(chosen), label
            inputs = {k: v.tolist() for k, v in obs.items()}
            obs, _, done, cut, info = env.step(action)
            decisions.append({"input": inputs, "action": action, "by": by,
                              "valid": info["valid_action"], "error": info["error"]})
            if done or cut:
                break
        session = env.transcript()
    require(session["terminal"] == "submission", "Missing evaluation submission")
    return {"decisions": decisions, "session": session, "outcome": _outcome(session, decisions)}


def _case(task, initial, trained):
    require(task in TASKS and task.parent.split == "evaluation", "Expected a held-out refinement")
    runs = {label: _episode(task, label, policy)
            for label, policy in (("initial", initial), ("updated", trained), ("scripted", None))}
    require(len({r["session"]["brief_sha256"] for r in runs.values()}) == 1, "Different briefs")
    return {"task": asdict(task), "runs": runs}


def _summary(runs):
    rows = [r["outcome"] for r in runs]
    valid = [r["worst_um"] for r in rows if r["available"]]
    return {"submitted": len(rows), "successes": sum(r["success"] for r in rows),
            "available": len(valid), "mean_worst_um": mean(valid) if valid else None,
            "client_submissions": sum(r["decisions"][-1]["by"] == "client" for r in runs),
            "decisions": sum(len(r["decisions"]) for r in runs),
            **{key: sum(r[key] for r in rows)
               for key in ("invalid", "unavailable", "measurements", "calls", "work")}}


def evaluate(training, policy_file):
    """Verify the policy from training data first. Freeze both policies for all six cases."""
    check_partition(SOURCES)
    trained, receipt = update(training, policy_file, create=False)
    before = receipt["training"]["policy"]["initial_sha256"]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        initial = _initial(trained, before)
        cases = [_case(task, initial, trained) for task in TASKS]
    finally:
        torch.set_num_threads(threads)
    return {
        "schema": "gym.held-out-refinement.v1", "split": "evaluation",
        "recipe_sha256": checkpoint._hash(Path(__file__)), "environment": VERSION,
        "limits": {"calls": CALLS, "work": WORK, "submit_on": DECISIONS},
        "sources": search("evaluation")["matches"],
        "license": (checkpoint.ROOT / "LICENSE").read_text(encoding="utf-8"),
        "training_sha256": receipt["training_sha256"], "policy_sha256": receipt["artifact_sha256"],
        "initial_sha256": before, "trained_sha256": receipt["trained_sha256"],
        "cases": cases,
        "summary": {label: _summary([c["runs"][label] for c in cases]) for label in CLIENTS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="Seed 17 training rollout")
    parser.add_argument("policy", type=Path, help="Saved policy from one verified CPU step")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="New private evaluation file")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    try:
        record = evaluate(checkpoint.read(args.training), args.policy)
        if args.replay:
            require(canonical(checkpoint.read(args.replay)) == canonical(record), "Evaluation changed")
        if args.save:
            checkpoint.save(args.save, record)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    for case in record["cases"]:
        print(case["task"]["source"], "seed", case["task"]["seed"])
        for label, run in case["runs"].items():
            print(label, [s["action"] for s in run["decisions"]], canonical(run["outcome"]))
    print("Summary", canonical(record["summary"]))
    print("Private evaluation", digest(record))


if __name__ == "__main__":
    main()
