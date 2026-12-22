"""Private generation records and public, fixed-conjugate lens exercises."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import localcontext

from ..checkpoint import prescription_context
from ..imaging.design import edit
from ..imaging.engine import measure
from ..imaging.tasks import meets, task_edit
from ..imaging.transcript import compare
from ..records import digest, integer, require
from .families import reference, select

LEVELS = ("focus",)
WAVES = (550, 500, 620)


@dataclass(frozen=True)
class Lesson:
    source: str
    level: str
    seed: int

    def __post_init__(self):
        require(type(self.source) is str and type(self.level) is str and self.level in LEVELS,
                "Unknown lesson")
        require(integer(self.seed, minimum=0), "Expected a nonnegative seed")


def permitted(brief, action):
    """Check variable selection separately from the native edit's units and limits."""
    return type(action) is dict and any(
        all(action.get(k) == v for k, v in selector.items()) for selector in brief["variables"])


def apply(brief, project, action):
    require(permitted(brief, action), "Variable outside the lesson")
    return task_edit(brief, project, action)


def _changes(spec, family):
    radius = family.elements[0].front_mm
    offset = (-18, -12, -8, 8, 12, 18)[int(digest(asdict(spec))[:8], 16) % 6]
    face = {"op": "radius", "element": "L1", "surface": "S1"}
    variables = [face, face | {"op": "curvature"}]
    request = face | {"unit": "mm"}
    return ([request | {"value": radius * (100 + offset) / 100}],
            [request | {"value": radius}], variables)


def generate(spec, split):
    """Select a root before perturbation. The complete return value stays in the harness."""
    require(type(spec) is Lesson, "Expected a lesson")
    family = select(spec.source, split)
    with localcontext(prescription_context()):
        nominal, origin = reference(spec.source, split, wavelength_nm=WAVES[spec.seed % len(WAVES)])
        changes, actions, variables = _changes(spec, family)
        initial = nominal
        for change in changes:
            initial = edit(initial, change)
        goals = {"lens_count": len(family.elements), "max_rms_um": 15, "min_fine_rays": 4690,
                 "L1_glass": None}
        brief = {"schema": "gym.lesson-brief.v1", "kind": spec.level, "initial": initial,
                 **deepcopy(origin["bench"]), "goals": goals, "variables": variables,
                 "allowed_ops": sorted({v["op"] for v in variables})}
        project = initial
        for action in actions:
            project = apply(brief, project, action)
        require(digest(initial) != digest(project), "Witness made no change")
        evidence = measure(project)
        status = "verified" if meets(brief, project, evidence) else "unresolved"
    return {"schema": "gym.lesson.v1", "spec": asdict(spec), "split": split, "origin": origin,
            "changes": changes, "brief": brief, "status": status,
            "witness": {"actions": actions, "project": project, "evidence": evidence}}


def verify(record, spec, split):
    """Regenerate from caller-selected inputs and release only a fresh feasible brief."""
    fresh = generate(spec, split)
    compare(record, fresh)
    require(fresh["status"] == "verified", "Unresolved design")
    return fresh["brief"]
