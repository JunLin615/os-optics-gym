"""Matched G8 starts, common G9 limits and retraced submissions."""

from dataclasses import asdict
from functools import partial
from statistics import fmean

from ..curriculum.study import SEEDS, panel
from ..curriculum.tasks import LEVELS, generate
from ..dialogue import scripted
from ..dialogue.client import check_decisions, retrace, run
from ..records import canonical, digest, require
from . import LIMITS, OPTIONS, bounds, choose
from .report import outcome, usage


def numerical(client):
    """Give the same signed interval and trial count to Kit alone."""
    brief = client.view()["messages"][0]["content"]["brief"]
    client.call("optimize", **bounds(brief))
    client.call("submit")


POLICIES = {
    "scripted": (scripted.OPTIONS["policy"], scripted.choose),
    "numerical": ("kit-only-v1", numerical),
    "hybrid": (OPTIONS["policy"], choose),
    "polished": ("polished-v1", partial(choose, polish=True)),
}


def play(spec, split, strategy):
    policy, control = POLICIES[strategy]
    return run(spec, split, control, policy=policy, **LIMITS)


def compare(spec, split):
    """Charge only the client's tools. Construction and audit retraces occur out of band."""
    lesson = generate(spec, split)
    brief = lesson["brief"]
    runs = {}
    if lesson["status"] == "verified":
        for strategy, (_, control) in POLICIES.items():
            record = play(spec, split, strategy)
            session = record["session"]
            require(session["brief_sha256"] == digest(brief), "Unequal start")
            check_decisions(record, control)
            retrace(record)
            final = record["conversation"]["messages"][-1]["content"]["result"]
            runs[strategy] = {"record": record, "usage": usage(record),
                              "outcome": outcome(brief, session["submitted"], final)}
    return {"spec": asdict(spec), "brief_sha256": digest(brief),
            "status": lesson["status"], "runs": runs}


def summary(cases, strategy):
    runs = [c["runs"][strategy] for c in cases if c["status"] == "verified"]
    spots = [v for r in runs if (v := r["outcome"]["worst_um"]) is not None]
    usage = {k: sum(r["usage"][k] for r in runs) for k in runs[0]["usage"]} if runs else {}
    return {"admitted": len(runs), "unresolved": len(cases) - len(runs),
            "met": sum(r["outcome"]["meets"] for r in runs),
            "unavailable": len(runs) - len(spots), "mean_worst_um": fmean(spots) if spots else None,
            "max_worst_um": max(spots, default=None), "usage": usage}


def study(split, *, seed=0):
    require(seed is None or type(seed) is int and seed in SEEDS, "Unknown seed")
    specs = [spec for level in LEVELS for spec in panel(split, level)
             if seed is None or spec.seed == seed]
    cases = [compare(spec, split) for spec in specs]
    require(len({c["brief_sha256"] for c in cases}) == len(cases), "Repeated brief")
    families = {}
    for name in sorted({s.source for s in specs}):
        group = [case for case in cases if case["spec"]["source"] == name]
        families[name] = {key: summary(group, key) for key in POLICIES}
    return {"schema": "gym.search-study.v1", "split": split, "seed": seed,
            "cases": cases, "families": families}


def verify(saved, split, *, seed=0):
    """Recompute the entire panel from caller-selected inputs on the pinned runtime."""
    require(type(saved) is dict and saved.get("split") == split, "Wrong split")
    fresh = study(split, seed=seed)
    require(canonical(saved) == canonical(fresh), "Search study changed")
    return fresh
