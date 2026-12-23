"""Run and replay a bounded, private mix of G3 baselines and G4 tool sessions."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import localcontext
from functools import partial
import multiprocessing
import os
from pathlib import Path
from threading import Thread

from . import checkpoint
from .records import canonical, digest, integer, require
from .result_cache import open_cache


@dataclass(frozen=True)
class Job:
    workload: str
    source: str
    kind: str
    seed: int
    sampling_seed: int | None = None

    def __post_init__(self):
        require(self.workload in ("baseline", "eyepiece"), "Unknown workload")
        spec = self.spec
        if self.workload == "eyepiece":
            require(spec.parent.split == "train" and spec.kind == "refine"
                    and integer(self.sampling_seed, minimum=0), "Expected a seeded training eyepiece")
        else:
            require(self.sampling_seed is None, "Baseline does not draw samples")

    @property
    def spec(self):
        from .imaging.tasks import Spec
        return Spec(self.source, self.kind, self.seed)

    @property
    def key(self):
        return digest(asdict(self))


def mix(seed=0):
    """Fixed order before any scheduling. Seeds never depend on worker identity."""
    require(integer(seed, minimum=0) and integer(seed + 24), "Invalid mix seed")
    return (Job("eyepiece", "ramsden", "refine", seed, seed + 24),
            Job("baseline", "triplet", "repair", seed + 1),
            Job("eyepiece", "huygens", "refine", seed + 1, seed + 24),
            Job("baseline", "four", "redesign", seed + 2))


def _execute(job):
    with localcontext(checkpoint.prescription_context()):
        if job.workload == "baseline":
            from .imaging.study import case
            return case(job.spec)
        from .imaging.eyepiece import example
        return example(job.spec, job.sampling_seed)


def _exit_with_parent():
    # A dead coordinator cannot send the executor's shutdown sentinels.
    # Only the coordinator publishes results. Drop any in-flight local copy.
    multiprocessing.parent_process().join()
    os._exit(1)


def _initialize():
    Thread(target=_exit_with_parent, daemon=True).start()
    # Apply before G5's lazy imports. G13 also sets these before launching.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


@contextmanager
def scheduler(workers, execute):
    """Reuse spawned workers across barriers. Each dispatch drains before returning."""
    require(integer(workers, minimum=1) and workers <= 4, "Choose 1 to 4 workers")
    if workers == 1:
        yield partial(_dispatch, execute, workers, None)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_initialize) as pool:
            yield partial(_dispatch, execute, workers, pool)


def _dispatch(execute, workers, pool, jobs, publish):
    if pool is None:
        for job in jobs:
            publish(job, execute(job))
        return

    queue = iter(jobs)
    pending = {}
    while True:
        while len(pending) < workers:
            job = next(queue, None)
            if job is None:
                break
            pending[pool.submit(execute, job)] = job
        if not pending:
            break
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            publish(pending.pop(future), future.result())


def _plan(jobs):
    require(type(jobs) in (list, tuple) and 1 <= len(jobs) <= 64
            and all(type(job) is Job for job in jobs), "Expected 1 to 64 optical jobs")
    selection = {j.key: asdict(j) for j in jobs}
    require(len(selection) == len(jobs), "Duplicate job")
    return {"schema": "gym.simulation-plan.v1", "jobs": selection, "inputs": checkpoint.inputs(),
            "license": (checkpoint.ROOT / "LICENSE").read_text(encoding="utf-8")}


def simulate(jobs, directory, *, workers=1, resume=False, stop_after=None, cancel=None,
             cache=None, on_event=None):
    """Publish one checkpoint per episode, draining work in flight on cooperative cancellation."""
    require(integer(workers, minimum=1) and workers <= 4, "Choose 1 to 4 workers")
    require(stop_after is None or integer(stop_after, minimum=0), "Invalid stop count")
    plan = _plan(jobs)
    results = {}

    def notify(job, event):
        if on_event is not None:
            on_event(job, event)

    with checkpoint.workspace(directory, create=not resume) as root:
        manifest = root / "plan.json"
        if resume:
            require(canonical(checkpoint.read(manifest)) == canonical(plan), "Simulation plan changed")
        else:
            checkpoint.save(manifest, plan)

        def path(job):
            return root / (job.key + ".json")

        def identity(job):
            return digest({"job": job.key, "inputs": plan["inputs"]})

        def finish(job, result, origin):
            checkpoint.store(path(job), identity(job), result)
            results[job.key] = result
            notify(job, origin)

        expected = {manifest} | {path(job) for job in jobs}
        require(set(root.glob("*.json")) <= expected, "Unexpected checkpoint")
        for job in jobs:
            if path(job).exists():
                results[job.key] = checkpoint.load(path(job), identity(job))
                notify(job, "checkpoint")
        pending = [j for j in jobs if j.key not in results]
        with open_cache(cache, plan) as reuse:
            def ready():
                for job in pending[:stop_after]:
                    if cancel is not None and cancel.is_set():
                        break
                    notify(job, "admitted")
                    hit = reuse.get(job) if reuse else None
                    if hit is None:
                        yield job
                    else:
                        finish(job, hit, "cache")

            def publish(job, result):
                if reuse:
                    reuse.put(job, result)
                finish(job, result, "executed")

            with scheduler(workers, _execute) as dispatch:
                dispatch(ready(), publish)

    return {"plan": plan, "complete": len(results) == len(jobs), "episodes": results}


def replay(jobs, directory):
    """Check a complete run on fresh OS sessions with caller-selected jobs."""
    from .imaging import eyepiece, study

    run = simulate(jobs, directory, resume=True, stop_after=0)
    require(run["complete"], "Incomplete simulation")
    for job in jobs:
        record = run["episodes"][job.key]
        with localcontext(checkpoint.prescription_context()):
            if job.workload == "baseline":
                study.check_case(record, job.spec)
            else:
                eyepiece.verify(record, job.spec, job.sampling_seed)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--cache", type=Path, help="Dedicated local episode cache")
    parser.add_argument("--stop-after", type=int, help="Limit new completions in this invocation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    try:
        jobs = mix(args.seed)
        if args.reverse:
            jobs = jobs[::-1]
        if args.replay:
            require(args.stop_after is None and args.workers == 1 and args.cache is None,
                    "Replay runs all jobs serially without a cache")
            run = replay(jobs, args.directory)
        else:
            events = Counter()

            def count(job, event):
                events[event] += 1

            run = simulate(jobs, args.directory, workers=args.workers, resume=args.resume,
                           stop_after=args.stop_after, cache=args.cache, on_event=count)
            print("Executed", events["executed"], "cached", events["cache"], "resumed", events["checkpoint"])
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    for job in jobs:
        result = run["episodes"].get(job.key)
        if result is None:
            continue
        if job.workload == "baseline":
            outcome = result["baseline"]["success"]
            cost = f'measurements {result["baseline"]["measurements"]}'
        else:
            outcome = result["steps"][-1]["response"]["result"]["meets"]
            cost = f'work units {sum(s["response"]["cost"]["work"] for s in result["steps"])}'
        print(job.source, job.kind, "seed", job.seed, "met goals", outcome, cost)
    print("Complete" if run["complete"] else "Paused", len(run["episodes"]), "of", len(jobs), digest(run))


if __name__ == "__main__":
    main()
