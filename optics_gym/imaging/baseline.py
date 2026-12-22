"""Reproducible single-surface baseline using only the public brief and observed spots."""

from .design import lens_model, optical_order
from .engine import measure
from .session import available
from .tasks import meets, task_edit


def peak(evidence):
    """Return the largest available field radius only for a complete set of valid spots."""
    if evidence and evidence["spots"] and all(s["rms_um"] is not None for s in evidence["spots"]):
        return max(s["rms_um"] for s in evidence["spots"])
    return None


def first_curve(project):
    return next(f for f in lens_model(project, "L1")["surfaces"] if "radius_mm" in f)


def bend(face, factor):
    return {"op": "curvature", "element": "L1", "surface": face["surface_id"],
            "unit": "1/mm", "value": round(factor / float(face["radius_mm"]), 7)}


def estimate(centre, lower, upper):
    """Vertex of a quadratic fit to squared worst-field radii at 90, 100 and 110% power."""
    if None in (centre, lower, upper):
        return None
    a, b, c = lower**2, centre**2, upper**2
    denominator = 2 * (a - 2 * b + c)
    if denominator <= 0:
        return None
    position = (a - c) / denominator
    return 1 + 0.1 * max(-2.5, min(position, 2.5))


def baseline(brief):
    """Try up to five native measurements. Never consult a witness or vary lens count."""
    trials = []
    designs = []

    def trial(parent=None, action=None):
        try:
            project = brief["initial"] if parent is None else task_edit(brief, designs[parent], action)
        except ValueError:
            project, outcome, evidence, success = None, "invalid_edit", None, False
        else:
            evidence = measure(project)
            outcome = "measured" if available(project, evidence) else "unavailable"
            success = meets(brief, project, evidence)
        trials.append({"parent": parent, "action": action, "outcome": outcome,
                       "evidence": evidence, "success": success})
        designs.append(project)
        return len(trials) - 1

    def quality(index):
        t = trials[index]
        return peak(t["evidence"]) if t["outcome"] == "measured" else None

    base = trial()
    if len(optical_order(designs[base])) - 1 == brief["goals"]["lens_count"]:
        glass = brief["goals"]["L1_glass"]
        if glass:
            base = trial(base, {"op": "glass", "element": "L1", "value": glass})
        if designs[base] is not None:
            face = first_curve(designs[base])
            lo = trial(base, bend(face, 0.9))
            hi = trial(base, bend(face, 1.1))
            factor = estimate(quality(base), quality(lo), quality(hi))
            if factor is not None:
                trial(base, bend(face, factor))

    choices = [(not t["success"], quality(i), i) for i, t in enumerate(trials) if quality(i) is not None]
    chosen = min(choices)[2] if choices else None
    return {"schema": "gym.curvature-baseline.v1", "trials": trials, "chosen": chosen,
            "measurements": sum(t["evidence"] is not None for t in trials),
            "success": chosen is not None and trials[chosen]["success"]}
