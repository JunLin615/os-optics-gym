"""Measure fresh G13 runs. Keep all clock and memory data outside the training records."""

import argparse
from collections import defaultdict
from pathlib import Path
import resource
from time import perf_counter_ns

from ..benchmark import hardware, latency
from ..checkpoint import _hash, read
from ..groups import train
from ..records import canonical, digest, require
from . import run
from .timing import PHASES


def measure(experiment, output, workers, plans=train.PLANS):
    """One run per fresh process, including pool startup, verification and shutdown."""
    output = Path(output)
    timings, admitted, completed = [], {}, {}

    def observe(event, group, index):
        if event == "admitted":
            admitted[group, index] = perf_counter_ns()
        elif event == "completed":
            completed[group, index] = perf_counter_ns()

    start = perf_counter_ns()
    result = run(experiment, output, workers=workers, plans=plans,
                 on_event=observe, timings=timings)
    wall = (perf_counter_ns() - start) / 1e9
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    collection = 0
    for i, plan in enumerate(plans):
        keys = [(i, j) for j in range(plan.size)]
        collection += max(completed[k] for k in keys) - min(admitted[k] for k in keys)
    for row in timings:
        if row["slot"] is not None:
            k = row["group"], row["slot"]
            row["latency_s"] = (completed[k] - admitted[k]) / 1e9
    return {"schema": "gym.training-benchmark.v2", "hardware": hardware(),
            "profiler_sha256": [_hash(Path(__file__).with_name(name + ".py"))
                                for name in ("benchmark", "timing")],
            "schedule_sha256": digest(read(output / "schedule.json")),
            "sizes": [p.size for p in plans], "result": result, "workers": workers,
            "wall_s": wall, "collection_s": collection / 1e9,
            "peak_parent_mib": parent / 1024, "largest_child_mib": child / 1024,
            "timings": timings}


def _phases(rows, n):
    return {name: sum(row["phases_s"].get(name, 0) for row in rows) / n
            for name in PHASES if any(name in row["calls"] for row in rows)}


def _summary(workers, reports):
    n = len(reports)
    wall = sum(r["wall_s"] for r in reports)
    collection = sum(r["collection_s"] for r in reports)
    slots, steps = [], []
    for report in reports:
        for item in report["timings"]:
            if item["slot"] is None:
                steps.append(item)
            else:
                slots.append(item)
    busy = sum(row["service_s"] for row in slots)
    replay = {}
    if reports[0]["schema"] == "gym.training-benchmark.v2":
        checks = [check for step in steps for check in step["replays"]]
        replay_busy = sum(row["service_s"] for row in checks)
        barrier = sum(row["phases_s"]["verify"] for row in steps)
        replay = {"mean_replay_s": _phases(checks, n),
                  "mean_replay_cpu_s": sum(r["cpu_s"] for r in checks) / n,
                  "replay_busy_fraction": replay_busy / (workers * barrier),
                  "combined_busy_fraction": (busy + replay_busy) / (workers * wall)}
    return {**replay, "workers": workers, "trials": n, "slots": len(slots),
            "mean_wall_s": wall / n, "mean_collection_s": collection / n,
            "slots_per_s": len(slots) / wall,
            "steps_per_s": sum(r["result"]["updates"] for r in reports) / wall,
            "latency_s": latency(r["latency_s"] for r in slots),
            "busy_fraction": busy / (workers * wall),
            "collection_busy_fraction": busy / (workers * collection),
            "mean_sampler_cpu_s": sum(r["cpu_s"] for r in slots) / n,
            "mean_sampler_s": _phases(slots, n), "mean_coordinator_s": _phases(steps, n),
            "peak_parent_mib": max(r["peak_parent_mib"] for r in reports),
            "largest_child_mib": max(r["largest_child_mib"] for r in reports),
            "rss_bound_mib": max(r["peak_parent_mib"] + (workers if workers > 1 else 0)
                                 * r["largest_child_mib"] for r in reports)}


def summarize(reports):
    """Pool timings by worker count only when the exact workload and results match."""
    require(reports, "No reports")
    common = ("schema", "hardware", "profiler_sha256", "schedule_sha256", "sizes", "result")
    first = reports[0]
    grouped = defaultdict(list)
    for trial in reports:
        require(all(trial[key] == first[key] for key in common), "Incomparable trials")
        result = trial["result"]
        sizes = trial["sizes"]
        counts = result["counts"]
        expected = {(i, j) for i, size in enumerate(sizes) for j in (*range(size), None)}
        seen = [(r["group"], r["slot"]) for r in trial["timings"]]
        require(trial["schema"] in ("gym.training-benchmark.v1", "gym.training-benchmark.v2")
                and result["complete"]
                and result["training_sha256"] and trial["workers"] in (1, 2)
                and counts["admissions"] == counts["completed"] == sum(sizes) > 0
                and not counts["outstanding"] and len(seen) == len(expected)
                and set(seen) == expected, "Expected a fresh complete trial")
        if trial["schema"] == "gym.training-benchmark.v2":
            for step in trial["timings"]:
                if step["slot"] is None:
                    actual = sorted(r["slot"] for r in step.get("replays", ()))
                    require(actual == list(range(sizes[step["group"]])), "Incomplete replay timings")
        grouped[trial["workers"]].append(trial)
    schema = first["schema"].replace("benchmark.", "benchmark-summary.")
    return {"schema": schema, **{key: first[key] for key in common[1:]},
            "rows": [_summary(w, trials) for w, trials in sorted(grouped.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    new = commands.add_parser("run", help="Train once in a fresh process and emit timing JSON")
    new.add_argument("experiment", type=Path)
    new.add_argument("output", type=Path)
    new.add_argument("--workers", choices=(1, 2), type=int, default=1)
    compare = commands.add_parser("summary", help="Pool like-for-like runs")
    compare.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        print(canonical(measure(args.experiment, args.output, args.workers)))
    else:
        print(canonical(summarize([read(path) for path in args.reports])))


if __name__ == "__main__":
    main()
