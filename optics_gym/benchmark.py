"""Measure one fresh process running the standard G3/G4 mix on Linux."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

from . import checkpoint
from .records import canonical, digest, require
from .simulation import mix, simulate


def _cpu():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.partition(":")[2].strip()
    return platform.machine()


def hardware():
    return {"cpu": _cpu(), "logical_cpus": len(os.sched_getaffinity(0)),
            "ram_mib": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20,
            "system": platform.system(), "kernel": platform.release(), "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("os-optics", "os-optics-kit", "os-optics-lens")}}


def latency(samples):
    """Nearest-rank percentiles of per-episode completion latency, in seconds."""
    ordered = sorted(samples)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None
            for p in (50, 95)}


def measure(directory, *, cache, workers):
    """Measure setup and execution separately. Never attach timing to optical records."""
    admitted, published = {}, {}
    start = perf_counter_ns()
    jobs = mix()

    def record(job, event):
        now = perf_counter_ns()
        if event == "admitted":
            admitted[job.key] = now
        else:
            published[job.key] = {"source": job.source, "via": event,
                                  "latency_s": (now - admitted[job.key]) / 1e9}

    error = run = None
    try:
        result = simulate(jobs, directory, cache=cache, workers=workers, on_event=record)
        require(result["complete"], "Incomplete run")
        run = result
    except (OSError, RuntimeError, ValueError) as exc:
        error = type(exc).__name__
    elapsed = (perf_counter_ns() - start) / 1e9
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    completed = len(published)
    failed = len(admitted) - completed
    hits = sum(row["via"] == "cache" for row in published.values())
    phase = "warm" if hits == len(jobs) else "mixed" if hits else "cold"
    return {
        "schema": "gym.benchmark.v1", "hardware": hardware(), "workers": workers,
        "mode": phase if run else "incomplete", "error": error,
        "run_sha256": digest(run) if run else None,
        "code_sha256": {p: checkpoint._hash(Path(__file__).with_name(p + ".py"))
                        for p in ("checkpoint", "simulation", "result_cache", "benchmark")},
        "setup_s": (min(admitted.values()) - start) / 1e9 if admitted else None,
        "wall_s": elapsed, "episodes_s": completed / elapsed,
        "admitted": len(admitted), "published": completed, "unpublished": failed,
        "skipped": len(jobs) - len(admitted),
        "failure_rate": failed / len(admitted) if admitted else None,
        "episodes": list(published.values()), "peak_parent_mib": parent / 1024,
        "largest_child_mib": child / 1024,
        "latency_s": latency(row["latency_s"] for row in published.values()),
    }


def summarize(reports):
    """Pool like-for-like measurements. Refuse partial or incomparable trials."""
    require(reports, "No reports")
    first = reports[0]
    common = ("schema", "hardware", "code_sha256", "run_sha256")
    groups = defaultdict(list)
    for report in reports:
        require(report["schema"] == "gym.benchmark.v1" and report["mode"] in ("cold", "warm")
                and report["error"] is None and report["run_sha256"]
                and report["admitted"] == report["published"] == len(report["episodes"]) > 0
                and report["skipped"] == report["unpublished"] == 0, "Expected complete cold or warm runs")
        require(all(report[k] == first[k] for k in common), "Benchmark inputs or optical results differ")
        groups[report["mode"], report["workers"]].append(report)
    rows = []
    for (mode, workers), trials in sorted(groups.items()):
        seconds = sum(t["wall_s"] for t in trials)
        samples = [e["latency_s"] for t in trials for e in t["episodes"]]
        failures = sum(t["unpublished"] for t in trials)
        attempts = sum(t["admitted"] for t in trials)
        rows.append({"mode": mode, "workers": workers, "trials": len(trials), "episodes": len(samples),
                     "mean_wall_s": seconds / len(trials), "episodes_s": len(samples) / seconds,
                     "mean_setup_s": sum(t["setup_s"] for t in trials) / len(trials),
                     "latency_s": latency(samples), "failure_rate": failures / attempts,
                     "peak_parent_mib": max(t["peak_parent_mib"] for t in trials),
                     "largest_child_mib": max(t["largest_child_mib"] for t in trials)})
    samples = []
    for report in reports:
        keys = ("mode", "workers", "setup_s", "wall_s", "peak_parent_mib", "largest_child_mib",
                "admitted", "unpublished")
        samples.append({**{k: report[k] for k in keys},
                        "latency_s": {e["source"]: e["latency_s"] for e in report["episodes"]}})
    return {"schema": "gym.benchmark-summary.v1", **{k: first[k] for k in common[1:]},
            "rows": rows, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="command")
    single = modes.add_parser("run", help="Write optical checkpoints and print timing JSON")
    single.add_argument("directory", type=Path)
    single.add_argument("--cache", type=Path, required=True)
    single.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    summary = modes.add_parser("summary", help="Compare complete reports on one machine")
    summary.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        report = measure(args.directory, cache=args.cache, workers=args.workers)
        print(canonical(report))
        if report["error"]:
            raise SystemExit(1)
    else:
        try:
            print(canonical(summarize([checkpoint.read(f) for f in args.files])))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
