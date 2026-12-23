"""Run the frozen optical comparison and replay it without teaching on the final split."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import localcontext
from functools import lru_cache, partial
from pathlib import Path

from .. import checkpoint, dialogue
from ..checkpoint import read, save
from ..curriculum import families
from ..curriculum.tasks import Lesson, generate
from ..dialogue import client
from ..hybrid import LIMITS
from ..hybrid.benchmark import POLICIES
from ..language import rollout
from ..records import canonical, digest, integer, require
from ..scaling import _bounded
from ..simulation import scheduler
from . import protocol, report


@dataclass(frozen=True)
class Episode:
    spec: Lesson
    wavelength_nm: int
    brief_sha256: str
    replica: int
    seed: int
    split: str = "final"

    @property
    def file(self):
        s = self.spec
        return f"{s.source}-{s.level}-{s.seed}-{self.replica}.json"


@contextmanager
def _access(spec):
    token = families._final_source.set(spec.source)
    try:
        yield
    finally:
        families._final_source.reset(token)


def _select(recipe):
    """Publish every admission decision before sampling. No substitutions."""
    candidates, jobs, seen = [], [], set()
    for row in recipe["candidates"]:
        spec = Lesson(**row["spec"])
        with _access(spec):
            lesson = generate(spec, "final")
        brief = lesson["brief"]
        identity = digest(brief)
        require(lesson["origin"]["root_sha256"] == recipe["roots"][spec.source]
                and brief["field"]["wavelength_nm"] == row["wavelength_nm"],
                "Changed starting optics")
        status = lesson["status"]
        require(status in ("verified", "unresolved"), "Unknown lesson status")
        if status == "verified":
            if identity in seen:
                status = "duplicate"
            else:
                seen.add(identity)
                for draw in row["streams"]:
                    jobs.append(Episode(spec, row["wavelength_nm"], identity, **draw))
        candidates.append({"spec": row["spec"], "status": status, "brief_sha256": identity,
                           "lesson_sha256": digest(lesson),
                           "witness_spots": lesson["witness"]["evidence"]["spots"]})
    require(len({j.seed for j in jobs}) == len(jobs), "Repeated final stream")
    return candidates, jobs


def _control(name, job, saved):
    identity, controller = POLICIES[protocol.CONTROLS[name]]
    options = LIMITS | {"policy": identity, "seed": job.seed}
    if saved is None:
        record = client.run(job.spec, job.split, controller, **options)
    else:
        record = dialogue.replay(saved["record"], job.spec, job.split,
                                 expected_sha256=saved["record_sha256"], **options)
        client.check_decisions(record, controller)
        if record["session"]["terminal"] == "submission":
            client.retrace(record)
    return {"policy": identity, "record": record, "record_sha256": digest(record),
            "decisions": [], "result": rollout.describe(record, [])}


def _learned(decoder, job, saved):
    if saved is None:
        return rollout.episode(decoder, job.spec, job.split, job.seed)
    record = rollout.check(saved, decoder, job.spec, job.split, job.seed)
    decisions = saved["decisions"]
    return {"policy": decoder.identity, "record": record, "record_sha256": digest(record),
            "decisions": decisions, "result": rollout.describe(record, decisions)}


_models = lru_cache(maxsize=1)(protocol.models)


def _case(job, *, inputs, directory, checking):
    pair = _models(*inputs)
    saved = read(directory / job.file) if checking else None
    runs = {}
    with localcontext(checkpoint.prescription_context()), _access(job.spec):
        for name in report.NAMES:
            old = saved["runs"][name] if checking else None
            require(not checking or type(old) is dict, "Missing policy evidence")
            item = _learned(pair[name], job, old) if name in pair else _control(name, job, old)
            require(item["record"]["session"]["brief_sha256"] == job.brief_sha256, "Unequal brief")
            runs[name] = item
    case = asdict(job) | {"runs": runs}
    if checking:
        require(canonical(saved) == canonical(case), "Final episode changed")
        return report.row(case)
    return case


def _phase(inputs, directory, workers, checking):
    # Verify both checkpoints in the parent before granting any access.
    # Spawned processes verify their own copies before running policies.
    try:
        _models(*inputs)
        recipe = protocol.recipe()
        selected, jobs = _select(recipe)
        runtime = checkpoint.inputs()
        for source in (__file__, families.__file__, protocol.__file__, report.__file__):
            path = Path(source).resolve()
            runtime["files"][path.relative_to(checkpoint.ROOT).as_posix()] = checkpoint._hash(path)
        manifest = {"schema": "gym.final-selection.v1", "protocol": recipe,
                    "inputs": runtime, "candidates": selected}
        path = directory / "selection.json"
        if checking:
            require(canonical(read(path)) == canonical(manifest), "Final selection changed")
        else:
            save(path, manifest)
        work = partial(_case, inputs=inputs, directory=directory, checking=checking)
        rows = {}

        def collect(job, value):
            if checking:
                rows[job] = value
            else:
                save(directory / job.file, value)

        with scheduler(workers, work) as dispatch:
            dispatch(jobs, collect)
        if checking:
            ordered = [rows[j] for j in jobs]
            return {"schema": "gym.final-comparison.v1", "selection_sha256": digest(manifest),
                    "protocol_sha256": digest(recipe), "cases": ordered,
                    "admission": dict(Counter(c["status"] for c in selected)),
                    "summary": report.summarize(ordered)}
    finally:
        _models.cache_clear()


def evaluate(experiment, training, directory, *, workers=1, replay=False):
    """Only a complete, independently replayed panel produces a report."""
    require(integer(workers, minimum=1) and workers <= 2, "Choose one or two workers")
    inputs = Path(experiment), Path(training)
    with _bounded(), checkpoint.workspace(directory, create=not replay) as root:
        if not replay:
            _phase(inputs, root, workers, False)
        result = _phase(inputs, root, workers, True)
        path = root / "comparison.json"
        if replay:
            require(canonical(read(path)) == canonical(result), "Final report changed")
        else:
            save(path, result)
        return result
