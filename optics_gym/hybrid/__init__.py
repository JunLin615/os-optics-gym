"""Combine assembly decisions, a bounded Kit fit and measured rollback."""

from ..dialogue.client import run
from ..imaging.baseline import bend, estimate, first_curve, peak
from ..records import require
from .repair import replacement

LIMITS = {"calls": 20, "work": 26, "first_order": True}
OPTIONS = LIMITS | {"policy": "hybrid-v1"}


def bounds(brief):
    """Use one signed interval containing the starting radius."""
    radius = float(first_curve(brief["initial"])["radius_mm"])
    low, high = max(15, abs(radius) * 0.5), min(500, abs(radius) * 1.6)
    if radius < 0:
        low, high = -high, -low
    return {"element": "L1", "surface": "S1", "lower_mm": low, "upper_mm": high, "evaluations": 12}


def _ask(client, name, **args):
    response = client.call(name, **args)
    require(response["ok"], f'{name} failed with {response["error"]}')
    return response["result"]


def _quality(reading, goals):
    """Ignore spots with incomplete fields, failed convergence or insufficient aperture."""
    if reading and reading["available"]:
        evidence = reading["evidence"]
        if all(len(s["rays_arrived"]) == 2 and s["rays_arrived"][-1] >= goals["min_fine_rays"]
               for s in evidence["spots"]):
            return peak(evidence)


def _rank(reading, goals):
    rms = _quality(reading, goals)
    return not reading["meets"], rms if rms is not None else float("inf")


def _retain(client, readings, goals):
    """All candidates in this fit are ancestors of the last successful edit."""
    winner = min(readings, key=lambda r: _rank(r, goals))
    if winner["kit_node"] != client.view()["state"]["kit_node"]:
        _ask(client, "rollback", kit_node=winner["kit_node"])
    return winner


def _refine(client, centre, goals):
    """Fit squared worst-field RMS about the retained lens using full-aperture probes."""
    face = first_curve(_ask(client, "inspect")["project"])
    readings = [centre]

    def probe(factor):
        if client.call("edit", action=bend(face, factor))["ok"]:
            reading = _ask(client, "measure")
            readings.append(reading)
            return _quality(reading, goals)

    factor = estimate(_quality(centre, goals), probe(0.9), probe(1.1))
    if factor is not None:
        probe(factor)
    _retain(client, readings, goals)


def _assembly(client, brief):
    for selector in brief["variables"]:
        if selector["op"] == "insert":
            response = client.call("paraxial")
            if response["ok"]:
                return replacement(brief, selector, response["result"])
        if selector["op"] == "gap":
            centre = sum(brief["goals"]["spacer_mm"]) / 2
            return selector | {"value": centre, "unit": "mm"}


def choose(client, *, polish=False):
    """Use a G9 public view. Leave a measured branch intact until the final comparison."""
    start = client.view()
    original = start["state"]["branch"]
    brief = start["messages"][0]["content"]["brief"]
    goals = brief["goals"]
    parent = _ask(client, "measure")
    _ask(client, "fork")
    action = _assembly(client, brief)
    if action and client.call("edit", action=action)["ok"]:
        parent = _ask(client, "measure")

    fit = client.call("optimize", **bounds(brief))
    if fit["ok"]:
        parent = _retain(client, [parent, fit["result"]["reading"]], goals)
    if polish or not parent["meets"]:
        _refine(client, parent, goals)

    pair = _ask(client, "compare", branch=original)
    if _rank(pair["other"], goals) < _rank(pair["current"], goals):
        _ask(client, "switch", branch=original)
    _ask(client, "submit")


def example(spec, split):
    return run(spec, split, choose, **OPTIONS)
