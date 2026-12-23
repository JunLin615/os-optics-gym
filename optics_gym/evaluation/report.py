"""Report matched, independently replayed attempts. Keep inference separate from optics."""

from collections import Counter
from statistics import fmean

from ..curriculum.tasks import LEVELS
from ..records import digest
from .protocol import CONTRASTS, CONTROLS, SOURCES
from .statistics import paired, usable

NAMES = (*CONTROLS, "sft", "grpo")


def _attempt(item):
    result = item["result"]
    session = item["record"]["session"]
    # Decoder.sample runs a full, uncached prefix only at a token choice.
    inputs = sum(len(d["prompt"]) + c["position"]
                 for d in item["decisions"] for c in d["choices"])
    return {"record_sha256": item["record_sha256"], "terminal": session["terminal"],
            "submitted_sha256": digest(session["submitted"]) if session["submitted"] else None,
            "outcome": result["outcome"], "usage": result["usage"],
            "inference": {"selected_calls": result["policy_calls"], "emitted_tokens": result["tokens"],
                          "forward_passes": result["sampled"], "input_tokens": inputs}}


def row(case):
    return {**case, "case_sha256": digest(case),
            "runs": {name: _attempt(case["runs"][name]) for name in NAMES}}


def _metrics(attempts):
    ends = [a["outcome"] for a in attempts if a["outcome"] is not None]
    spots = [s for e in ends if (s := usable(e)) is not None]
    usage, inference = Counter(), Counter()
    for a in attempts:
        usage.update(a["usage"])
        inference.update(a["inference"])
    return {"attempts": len(attempts), "submitted": len(ends),
            "met": sum(e["meets"] for e in ends),
            "terminal": dict(Counter(a["terminal"] for a in attempts)),
            "failed": dict(Counter(k for e in ends for k in e["failed"])),
            "usable": len(spots), "unusable_submissions": len(ends) - len(spots),
            "mean_worst_um": fmean(spots) if spots else None,
            "max_worst_um": max(spots, default=None),
            "usage": dict(usage), "inference": dict(inference)}


def _section(rows):
    return {"briefs": len({r["brief_sha256"] for r in rows}), "streams": len(rows),
            "policies": {name: _metrics([r["runs"][name] for r in rows]) for name in NAMES},
            "paired": [paired(rows, a, b) for a, b in CONTRASTS]}


def summarize(rows):
    return {"all": _section(rows),
            "families": {s: _section([r for r in rows if r["spec"]["source"] == s])
                         for s in SOURCES},
            "levels": {level: _section([r for r in rows if r["spec"]["level"] == level])
                       for level in LEVELS}}
