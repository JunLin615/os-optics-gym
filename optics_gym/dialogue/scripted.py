"""Probe one surface, compare Kit branches and submit the best observed design."""

from ..imaging.baseline import bend, estimate, first_curve, peak
from ..records import require
from .client import run


OPTIONS = {"policy": "curvature-client-v1", "calls": 16, "work": 9}


def _worst(reading):
    if reading["available"]:
        return peak(reading["evidence"])


def _rank(option):
    _, reading = option
    rms = _worst(reading)
    return (not reading["meets"], rms if rms is not None else float("inf"))


def choose(client):
    """Use only the public starting prescription and observations of charged trials."""
    def ask(name, **args):
        response = client.call(name, **args)
        require(response["ok"], f'{name} failed with {response["error"]}')
        return response["result"]

    start = client.view()
    original = start["state"]["branch"]
    initial = start["messages"][0]["content"]["brief"]["initial"]
    face = first_curve(initial)
    centre = ask("measure")
    probes = ask("fork")["branch"]
    # A plane requires zero curvature. Deliberately exercise a common units error.
    bad = client.call("edit", action={"op": "radius", "element": "L1",
                                     "surface": face["surface_id"], "value": 0, "unit": "mm"})
    require(bad["error"] == "invalid_edit", "Zero radius should fail")

    def probe(factor):
        # Always set absolute curvature relative to the original prescription.
        ask("edit", action=bend(face, factor))
        return ask("measure")

    lower = probe(0.9)
    upper = probe(1.1)
    factor = estimate(_worst(centre), _worst(lower), _worst(upper))
    if factor is not None:
        # Retain the probe history on its branch and fit on a clean copy of the root.
        fit = ask("fork")["branch"]
        ask("rollback", kit_node=centre["kit_node"])
        probe(factor)
        pair = ask("compare", branch=probes)
        extra = [(fit, pair["current"])]
        upper = pair["other"]
    else:
        extra = []
    reference = ask("compare", branch=original)
    options = [(original, reference["other"]), (probes, lower), (probes, upper), *extra]
    winner, reading = min(options, key=_rank)
    if winner != client.view()["state"]["branch"]:
        ask("switch", branch=winner)
    if reading["kit_node"] != client.view()["state"]["kit_node"]:
        ask("rollback", kit_node=reading["kit_node"])
    ask("submit")


def example(spec, split):
    return run(spec, split, choose, **OPTIONS)
