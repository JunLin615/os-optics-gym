"""Bounded CPU collection and restart for the tiny G12 run. Only the learner publishes."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from decimal import localcontext
from functools import lru_cache, partial
from importlib.metadata import version
from pathlib import Path
import resource
from tempfile import TemporaryDirectory

from .. import checkpoint
from ..checkpoint import ROOT, read, save
from ..groups import Plan, _match, _regenerate, assemble, frozen, member, train
from ..groups.objective import _batch
from ..hybrid import LIMITS
from ..language import policy
from ..records import canonical, digest, integer, require
from ..simulation import scheduler

TRIES = 2
ADDRESS_SPACE = 4 * 1024**3


@dataclass(frozen=True)
class Slot:
    group: int
    index: int
    plan: Plan
    directory: Path
    policy: str
    replay: bool = False

    @property
    def name(self):
        return f"{self.group}-{self.index}"

    def ticket(self, number):
        return {"parent": self.policy, "group": self.group, "slot": self.index,
                "plan": asdict(self.plan), "seed": self.plan.streams[self.index],
                "try": number, "limits": LIMITS}


@lru_cache(maxsize=1)
def _sampler(directory, key):
    return frozen(directory, key)


def _execute(job):
    with localcontext(checkpoint.prescription_context()):
        if job.replay:
            # Verification gets a new decoder, even when it runs on the same worker.
            _sampler.cache_clear()
            decoder = frozen(job.directory, job.policy)
            return _regenerate(decoder, job.plan, job.index)
        decoder = _sampler(job.directory, job.policy)
        return member(decoder, job.plan, job.index)


@contextmanager
def _bounded():
    """Apply to the dedicated learner and its spawned children. Keep stricter limits."""
    original = resource.getrlimit(resource.RLIMIT_AS)
    limit = min([ADDRESS_SPACE] + [x for x in original if x != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (limit, original[1]))
    try:
        policy.cpu(0)
        yield
    finally:
        _sampler.cache_clear()
        resource.setrlimit(resource.RLIMIT_AS, original)


def _manifest(plans, key):
    inputs = checkpoint.inputs()
    inputs["packages"].update({name: version(name) for name in
                               ("torch", "transformers", "tokenizers", "safetensors")})
    files = [ROOT / "tools" / f"{name}-requirements.txt" for name in ("rl", "lm")]
    files.extend((Path(__file__).resolve(), ROOT / "optics_gym/simulation.py"))
    for folder in ("curriculum", "dialogue", "hybrid", "language", "groups"):
        files.extend((ROOT / "optics_gym" / folder).glob("*.py"))
    inputs["files"].update({p.relative_to(ROOT).as_posix(): checkpoint._hash(p) for p in files})
    return {"schema": "gym.training-schedule.v1", "sft": key, "inputs": inputs,
            "groups": [asdict(p) | {"streams": list(p.streams)} for p in plans],
            "limits": LIMITS, "attempt_limit": TRIES, "passes": train.PASSES,
            "optimizer": train.SGD}


def _publish(path, data):
    if path.exists():
        require(canonical(read(path)) == canonical(data), f"Changed checkpoint {path.name}")
    else:
        save(path, data)


def _verify(slots, group, dispatch, replays):
    """Reconstruct independently behind the group barrier, without charging new attempts."""
    fresh = {}

    def collect(job, result):
        if replays is not None:
            result, metrics = result
            replays.append(metrics | {"slot": job.index})
        fresh[job.index] = result

    dispatch((replace(job, replay=True) for job in slots), collect)
    ordered = [fresh[job.index] for job in slots]
    return _batch(_match(group, slots[0].plan, slots[0].policy, ordered))


def _step(root, slots, group, dispatch, replays=None):
    """The directory rename commits both passes together. SGD has no persistent moments."""
    start = slots[0]
    index, plan, directory, key = start.group, start.plan, start.directory, start.policy
    _publish(root / f"group-{index}.json", group)
    target = root / f"policy-{index}"
    restored = target.exists()
    if restored:
        updated = digest(read(target / "manifest.json"))
        policy.restore(target, updated)
    else:
        batch = _verify(slots, group, dispatch, replays)
        with TemporaryDirectory(dir=root, suffix=".partial") as tmp:
            path = Path(tmp) / "next"
            updated = train.learn(directory, key, batch, path)
            policy.restore(path, updated)
            path.rename(target)
    row = train.entry(plan, group, target, updated)
    _publish(root / f"step-{index}.json", row)
    return target, updated, row, restored


def _collect(slots, log, dispatch, remaining, counts, notify, timings):
    """One durable reservation per admission and one accepted result per logical slot."""
    attempts, starts = {}, {}
    missing = []
    for job in slots:
        starts[job] = 0
        for number in range(TRIES):
            path = log / f"{job.name}-try-{number}.json"
            if path.exists():
                require(number == starts[job], "Missing reservation")
                _publish(path, job.ticket(number))
                starts[job] += 1
        path = log / f"{job.name}.json"
        if path.exists():
            require(starts[job] > 0, "Missing slot reservation")
            attempts[job] = checkpoint.load(path, digest(job.ticket(starts[job] - 1)))
        else:
            missing.append(job)

    def ready():
        for job in missing[:remaining]:
            n = starts[job]
            require(n < TRIES, f"Retry limit reached at group {job.group} slot {job.index}")
            save(log / f"{job.name}-try-{n}.json", job.ticket(n))
            starts[job] += 1
            notify("admitted", job.group, job.index)
            yield job

    def finish(job, result):
        if timings is not None:
            result, metrics = result
            timings.append(metrics | {"group": job.group, "slot": job.index})
        key = digest(job.ticket(starts[job] - 1))
        checkpoint.store(log / f"{job.name}.json", key, result)
        attempts[job] = result
        notify("completed", job.group, job.index)

    dispatch(ready(), finish)
    for job in slots:
        counts["admissions"] += starts[job]
        counts["retries"] += max(0, starts[job] - 1)
        if job in attempts:
            counts["completed"] += 1
            for unit in ("calls", "work"):
                counts[unit] += attempts[job]["result"]["usage"][unit]
    return [attempts[job] for job in slots if job in attempts], len(missing[:remaining])


def run(experiment, output, *, workers=1, plans=train.PLANS, resume=False,
        stop_after=None, on_event=None, timings=None):
    """Run in a dedicated Linux process. stop_after bounds new slots, even across groups."""
    require(integer(workers, minimum=1) and workers <= 2, "Choose 1 or 2 sampling workers")
    require(stop_after is None or integer(stop_after, minimum=0), "Invalid stop count")
    train.check_plans(plans)
    directory, key = train.starting_point(experiment)
    manifest = _manifest(plans, key)
    report = {"schema": "gym.optical-grpo.v1", "sft": key, "groups": []}
    counts = dict(admissions=0, completed=0, retries=0, calls=0, work=0)
    remaining = sum(p.size for p in plans) if stop_after is None else stop_after

    def notify(event, group, index):
        if on_event is not None:
            on_event(event, group, index)

    with _bounded(), checkpoint.workspace(output, create=not resume) as root:
        log = root / "slots"
        if resume:
            require(canonical(read(root / "schedule.json")) == canonical(manifest),
                    "Training schedule changed")
        else:
            log.mkdir()
            save(root / "schedule.json", manifest)
        worker = _execute
        if timings is not None:
            from .timing import timed
            worker = partial(timed, _execute)
        with scheduler(workers, worker) as dispatch:
            for i, plan in enumerate(plans):
                slots = [Slot(i, j, plan, directory, key) for j in range(plan.size)]
                attempts, used = _collect(slots, log, dispatch, remaining, counts, notify, timings)
                remaining -= used
                if len(attempts) < plan.size:
                    break
                group = assemble(plan, key, attempts)
                args = (root, slots, group, dispatch)
                if timings is None:
                    result = _step(*args)
                else:
                    replays = []
                    result, metrics = timed(_step, *args, replays, coordinator=True)
                    timings.append(metrics | {"group": i, "slot": None, "replays": replays})
                directory, key, row, restored = result
                report["groups"].append(row)
                notify("restored" if restored else "committed", i, None)
        complete = len(report["groups"]) == len(plans)
        if complete:
            _publish(root / "training.json", report)
    abandoned = counts["admissions"] - counts["completed"]
    counts["outstanding"] = sum(p.size for p in plans) - counts["completed"]
    counts["unreported"] = abandoned
    counts["reserved"] = {k: abandoned * LIMITS[k] for k in ("calls", "work")}
    counts["upper_bound"] = {k: counts[k] + counts["reserved"][k] for k in ("calls", "work")}
    return {"complete": complete, "policy": key, "updates": sum(r["updates"] for r in report["groups"]),
            "counts": counts, "training_sha256": digest(report) if complete else None}
