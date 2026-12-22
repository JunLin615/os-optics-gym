"""Reproducible public-brief search and training-only curriculum progression."""

from copy import deepcopy
from decimal import localcontext
from statistics import fmean

from ..checkpoint import prescription_context
from ..imaging.baseline import baseline, peak
from ..imaging.transcript import compare
from ..records import digest, require
from .families import FAMILIES, check_partition
from .tasks import LEVELS, Lesson, apply, generate, satisfied

SEEDS = (0, 1, 2, 3)


def panel(split, level):
    """Resolve family ownership before selecting anyone's starting points."""
    require(split in ("train", "validation") and level in LEVELS, "Unknown panel")
    check_partition(FAMILIES)
    return [Lesson(f.name, level, seed) for f in FAMILIES if f.split == split for seed in SEEDS]


def search(brief):
    """Keep the G3 choices unchanged. Rebuild designs and apply the G8 constraints."""
    with localcontext(prescription_context()):
        run = baseline(deepcopy(brief))
        designs = []
        attempts = 0
        for trial in run["trials"]:
            action, parent = trial["action"], trial["parent"]
            if action is None:
                project = brief["initial"]
            else:
                attempts += 1
                project = (None if trial["outcome"] == "invalid_edit"
                           else apply(brief, designs[parent], action))
            if project is not None:
                require(digest(project) == trial["evidence"]["project_sha256"], "Trial design changed")
            designs.append(project)
        chosen = run["chosen"]
        project = designs[chosen] if chosen is not None else None
        met = project is not None and satisfied(brief, project, run["trials"][chosen]["evidence"])
    return {"legacy_search": run, "project": project, "met": met,
            "work": {"edits": attempts, "measurements": run["measurements"]}}


def _case(spec, split):
    lesson = generate(spec, split)
    result = search(lesson["brief"]) if lesson["status"] == "verified" else None
    return {"lesson": lesson, "result": result}


def _progress(level, cases):
    admitted = [c for c in cases if c["result"] is not None]
    sources = {c["lesson"]["spec"]["source"] for c in admitted}
    complete = sources == {f.name for f in FAMILIES if f.split == "train"}
    if not complete or not all(c["result"]["met"] for c in admitted):
        return {"decision": "repeat", "next": level}
    if level == LEVELS[-1]:
        return {"decision": "complete", "next": None}
    return {"decision": "advance", "next": LEVELS[LEVELS.index(level) + 1]}


def study(split, *, train_from=None):
    """Benchmark all levels or exercise the training gate until the first repeat."""
    require(train_from is None or (split == "train" and train_from in LEVELS),
            "Progression requires a training level")
    levels = LEVELS if train_from is None else LEVELS[LEVELS.index(train_from):]
    sections = []
    for level in levels:
        cases = [_case(spec, split) for spec in panel(split, level)]
        require(len({digest(c["lesson"]["brief"]) for c in cases}) == len(cases), "Repeated brief")
        step = _progress(level, cases) if split == "train" else None
        sections.append({"level": level, "cases": cases, "progression": step})
        if train_from is not None and step["decision"] == "repeat":
            break
    return {"schema": "gym.curriculum-study.v1", "split": split, "train_from": train_from,
            "sections": sections}


def replay(saved, split, *, train_from=None):
    """Only a caller-selected fresh run supplies results or progression."""
    require(type(saved) is dict and saved.get("split") == split and saved.get("train_from") == train_from,
            "Unexpected curriculum selection")
    fresh = study(split, train_from=train_from)
    compare(saved, fresh)
    return fresh


def worst(result):
    run = result["legacy_search"]
    if run["chosen"] is not None:
        return peak(run["trials"][run["chosen"]]["evidence"])


def summary(section):
    cases = section["cases"]
    runs = [c["result"] for c in cases if c["result"] is not None]
    measured = [value for r in runs if (value := worst(r)) is not None]
    edits = sum(r["work"]["edits"] for r in runs)
    traces = sum(r["work"]["measurements"] for r in runs)
    return {"level": section["level"], "admitted": len(runs), "unresolved": len(cases) - len(runs),
            "met": sum(r["met"] for r in runs), "unavailable": len(runs) - len(measured),
            "mean_worst_um": fmean(measured) if measured else None, "max_worst_um": max(measured, default=None),
            "attempts": edits, "measurements": traces, "work": edits + traces}
