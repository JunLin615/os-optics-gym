"""A small public action menu over the charged G9 interface. Every selected call is executed."""

import torch

from ..dialogue import replay, request
from ..dialogue.client import check_decisions, retrace, run
from ..hybrid import LIMITS, bounds, replacement
from ..hybrid.report import outcome, usage
from ..imaging.baseline import bend, first_curve
from ..records import canonical, digest, require


def _edits(view, brief):
    for factor in (0.9, 1.1):
        yield bend(first_curve(brief["initial"]), factor)
    for selector in brief["variables"]:
        if selector["op"] == "gap":
            yield selector | {"value": sum(brief["goals"]["spacer_mm"]) / 2, "unit": "mm"}
        if selector["op"] == "insert":
            last = view["messages"][-1]
            if last["name"] == "paraxial" and last["content"]["ok"]:
                part = replacement(brief, selector, last["content"]["result"])
                if part:
                    yield part


def menu(view):
    """Offer a first intervention, optional Kit fit and one-step undo, using observations only."""
    messages = view["messages"]
    brief = messages[0]["content"]["brief"]
    state = view["state"]
    remaining = state["remaining"]
    submit = request(view, "submit")
    past = [(messages[i]["name"], messages[i - 1]["content"]["observation"]["kit_node"])
            for i in range(1, len(messages), 2)
            if messages[i]["name"] in ("edit", "optimize", "rollback")]
    if remaining["calls"] <= 1 or remaining["work"] <= 1 or (past and past[-1][0] == "rollback"):
        return [submit]

    candidates = []
    if not past and remaining["work"] >= 3 and remaining["calls"] >= 3:
        candidates.extend(request(view, "edit", action=a) for a in _edits(view, brief))
    if (not past or past[-1][0] == "edit") and remaining["work"] >= 16:
        candidates.append(request(view, "optimize", **bounds(brief)))
    if past:
        _, parent = past[-1]
        if parent != state["kit_node"]:
            candidates.append(request(view, "rollback", kit_node=parent))
        candidates.append(submit)
    return candidates or [submit]


def _controller(decoder, seed, decisions):
    def choose(client):
        generator = torch.Generator().manual_seed(seed)
        initial = client.view()["messages"][0]["content"]["brief"]
        client.call("measure")
        if "insert" in initial["allowed_ops"]:
            client.call("paraxial")
        while (view := client.view())["next_id"] is not None:
            options = menu(view)
            if len(options) == 1:
                call = options[0]
            else:
                call, trace = decoder.sample(view, options, generator)
                decisions.append(trace)
            response = client.call(call["name"], **call["arguments"])
            if call["name"] == "edit" and response["ok"]:
                client.call("measure")
    return choose


def options(identity, seed):
    return LIMITS | {"policy": "qwen-menu-v1:" + identity, "seed": seed}


def describe(record, decisions):
    """Count model choices separately from host diagnostics and mandatory closure."""
    messages = record["conversation"]["messages"]
    session = record["session"]
    brief = messages[0]["content"]["brief"]
    final = None
    if session["terminal"] == "submission":
        final = outcome(brief, session["submitted"], messages[-1]["content"]["result"])
    chosen = {d["call_id"] for d in decisions}
    changes = {"edit": 0, "optimize": 0}
    host = []
    for i in range(1, len(messages), 2):
        command = messages[i]
        if command["call_id"] not in chosen:
            host.append(command["call_id"])
        elif command["name"] in changes:
            parent = messages[i - 1]["content"]["observation"]
            reply = messages[i + 1]["content"]
            if reply["ok"] and parent["project_sha256"] != reply["observation"]["project_sha256"]:
                changes[command["name"]] += 1
    return {"policy_calls": len(decisions), "host_calls": host, "changes": changes,
            "tokens": sum(len(d["tokens"]) for d in decisions),
            "sampled": sum(len(d["choices"]) for d in decisions),
            "usage": usage(record), "outcome": final}


def episode(decoder, spec, split, seed):
    decisions = []
    record = run(spec, split, _controller(decoder, seed, decisions), **options(decoder.identity, seed))
    return {"policy": decoder.identity, "record": record, "record_sha256": digest(record),
            "decisions": decisions, "result": describe(record, decisions)}


def check(saved, decoder, spec, split, seed):
    """Replay optics from trusted inputs, then regenerate decisions from each public prefix."""
    require(saved["policy"] == decoder.identity, "Wrong policy")
    record = replay(saved["record"], spec, split, expected_sha256=saved["record_sha256"],
                    **options(decoder.identity, seed))
    if record["session"]["terminal"] == "submission":
        retrace(record)
    fresh = []
    check_decisions(record, _controller(decoder, seed, fresh))
    require(canonical(saved["decisions"]) == canonical(fresh), "Changed generated tokens or choices")
    require(canonical(saved["result"]) == canonical(describe(record, fresh)), "Changed report")
    return record
