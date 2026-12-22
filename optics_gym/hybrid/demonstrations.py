"""Collect policy targets from solved, independently regenerated hybrid training runs."""

from ..dialogue.client import prefix
from ..records import canonical, digest, require
from .benchmark import play, study, summary

DEFAULT = "polished"
VARIANTS = ("hybrid", "polished")
_MISSING = object()


def _rank(row):
    mean = row["mean_worst_um"]
    return (-row["met"], row["unavailable"], mean if mean is not None else float("inf"),
            row["usage"]["work"])


def selection():
    """Select a setting using only the complete, regenerated validation panel."""
    panel = study("validation", seed=None)
    rows = {key: summary(panel["cases"], key) for key in VARIANTS}
    require(all(row["admitted"] for row in rows.values()), "No validation cases")
    return {"validation_sha256": digest(panel), "settings": rows,
            "choice": min(VARIANTS, key=lambda key: _rank(rows[key]))}


def _ancestry(data):
    """Walk the actual Kit parents backwards from the submitted node."""
    path = {data["state"]["kit_node"]}
    for reply in reversed(data["messages"][2::2]):
        response = reply["content"]
        if response["ok"] and reply["name"] in ("edit", "optimize"):
            result = response["result"]
            edit = result if reply["name"] == "edit" else result["edit"]
            if edit and edit["kit_node"] in path:
                path.add(edit["parent"])
    return path


def _exclude(call, reply, path, submitted):
    if not reply["ok"]:
        return "refusal"
    if call["name"] in ("edit", "optimize"):
        node = reply["observation"]["kit_node"]
        if node not in path:
            return "discarded_branch"
        if call["name"] == "optimize":
            if not reply["result"]["reading"]["meets"]:
                return "missed_fit"
        elif call["arguments"]["action"]["op"] in ("radius", "curvature") and node != submitted:
            # Successive absolute L1 S1 probes overwrite one another on this path.
            return "superseded_probe"


def _collect(record):
    """Use the outcome to select targets, never to extend the public prefix."""
    session, data = record["session"], record["conversation"]
    messages = data["messages"]
    require(session["split"] == "train" and session["terminal"] == "submission"
            and messages[-1]["content"]["result"]["meets"], "Require a solved training run")
    path = _ancestry(data)
    decisions, recovery, omitted = [], [], []
    for i, call in enumerate(messages[1::2]):
        reply = messages[2 * i + 2]["content"]
        reason = _exclude(call, reply, path, data["state"]["kit_node"])
        if reason:
            omitted.append({"call_id": call["call_id"], "reason": reason})
            continue
        bucket = recovery if call["name"] in ("rollback", "switch") else decisions
        bucket.append({"context": prefix(data, i), "target": call})
    return {"schema": "gym.hybrid-demonstration.v1", "split": "train", "policy": session["policy"],
            "source": session["source"], "brief_sha256": session["brief_sha256"],
            "record_sha256": digest(record), "decisions": decisions, "recovery": recovery,
            "omitted": omitted}


def export(spec, *, strategy=DEFAULT, recorded=_MISSING):
    """Build the lesson on the training split even if a caller supplies a dialogue."""
    require(strategy in VARIANTS, "Unknown demonstration strategy")
    fresh = play(spec, "train", strategy)
    if recorded is not _MISSING:
        require(canonical(fresh) == canonical(recorded), "Unexpected hybrid dialogue")
    return _collect(fresh)


def verify(data, spec, *, strategy=DEFAULT):
    """Only the caller's selection and freshly regenerated labels are authoritative."""
    require(type(data) is dict and data.get("split") == "train", "Training demonstration required")
    fresh = export(spec, strategy=strategy)
    require(canonical(fresh) == canonical(data), "Hybrid demonstration changed")
    return fresh
