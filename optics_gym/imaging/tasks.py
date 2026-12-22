"""Seeded local imaging tasks with private, OS-verified feasibility evidence."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal

from ..records import canonical, digest, integer, require
from .benches import adapt, insert_actions
from .design import edit, lens_model, optical_order
from .engine import check_measurement, measure
from .session import available
from .sources import SOURCES

# Off-axis degrees, wavelength (nm), stop radius (mm), RMS limit (um), fine-grid arrivals.
PROFILES = {
    "green": (2, 550, 3, 10, 4690),
    "blue": (1.5, 500, 3, 15, 4690),
    "red": (2.5, 620, 2.5, 20, 3250),
    "probe": (1.5, 500, 2.75, 15, 3930),
}
SHAPE = ("radius", "curvature", "conic", "a4", "a6", "gap", "thickness")
ACTIONS = {
    "refine": SHAPE,
    "repair": SHAPE + ("insert", "remove"),
    "redesign": SHAPE + ("glass", "stop"),
}


@dataclass(frozen=True)
class Spec:
    source: str
    kind: str
    seed: int
    profile: str = "auto"

    def __post_init__(self):
        require(type(self.source) is str and any(s.name == self.source for s in SOURCES), "Unknown source")
        require(type(self.kind) is str and self.kind in ACTIONS, "Unknown task kind")
        require(integer(self.seed, minimum=0), "Invalid seed")
        require(type(self.profile) is str and (self.profile == "auto" or self.profile in PROFILES),
                "Unknown field profile")

    @property
    def parent(self):
        return next(s for s in SOURCES if s.name == self.source)


def task_edit(brief, project, action):
    """Apply a permitted design edit. The task itself never comes from the action."""
    require(type(action) is dict and action.get("op") in brief["allowed_ops"], "Edit outside the brief")
    return edit(project, action)


def meets(brief, project, evidence):
    """Check local design goals using trusted Engine measurements of this Project."""
    require(digest(project) == evidence["project_sha256"], "Evidence belongs to another Project")
    goals = brief["goals"]
    if not available(project, evidence) or len(optical_order(project)) - 1 != goals["lens_count"]:
        return False
    if goals["L1_glass"] and lens_model(project, "L1")["media"] != [goals["L1_glass"]]:
        return False
    return all(s["rms_um"] <= goals["max_rms_um"] and len(s["rays_arrived"]) == 2
               and s["rays_arrived"][-1] >= goals["min_fine_rays"] for s in evidence["spots"])


def _offset(project, spec):
    # Address the first curved surface, including S2 on a plane-front lens.
    faces = lens_model(project, "L1")["surfaces"]
    face = next(f for f in faces if "radius_mm" in f)
    index = int(digest(asdict(spec))[:8], 16)
    percent = (-18, -12, -8, 8, 12, 18)[index % 6]
    radius = Decimal(face["radius_mm"])
    action = {"op": "radius", "element": "L1", "surface": face["surface_id"], "unit": "mm"}
    return action | {"value": float(radius * (100 + percent) / 100)}, action | {"value": float(radius)}


def _changes(spec, reference, rows):
    if spec.kind == "repair":
        remove = {"op": "remove", "element": rows[-1]["element"]}
        return [remove], list(insert_actions(rows[-1], rows[-2]["element"]))
    disturb, recover = _offset(reference, spec)
    if spec.kind == "redesign":
        glass = {"op": "glass", "element": "L1"}
        return [disturb, glass | {"value": "FUSED-SILICA"}], [glass | {"value": "N-BK7"}, recover]
    return [disturb], [recover]


def generate(spec):
    """Return the private generation record. Only the verified brief may reach the policy."""
    require(type(spec) is Spec, "Expected an imaging task specification")
    profile = ("green", "blue", "red")[spec.seed % 3] if spec.profile == "auto" else spec.profile
    angle, wave, stop, limit, rays = PROFILES[profile]
    field = {"angle_deg": angle, "wavelength_nm": wave, "stop_radius_mm": stop}
    reference, origin = adapt(spec.parent, field)
    rows = origin["transformations"][0]["prescription"]
    changes, recovery = _changes(spec, reference, rows)
    initial = reference
    for action in changes:
        initial = edit(initial, action)
    origin["transformations"].append({"op": "gym.variant.v1", "actions": changes,
                                      "result_sha256": digest(initial)})
    goals = {"lens_count": len(rows), "max_rms_um": limit, "min_fine_rays": rays,
             "L1_glass": "N-BK7" if spec.kind == "redesign" else None}
    brief = {"schema": "gym.imaging-brief.v1", "kind": spec.kind, "initial": initial,
             "field": field, "allowed_ops": list(ACTIONS[spec.kind]), "goals": goals}
    witness = initial
    for action in recovery:
        witness = task_edit(brief, witness, action)
    # Reintroducing a glass can reorder the material table. Preserve the edited bytes.
    require(digest(witness) != digest(initial), "Witness made no change")
    evidence = measure(witness)
    status = "verified" if meets(brief, witness, evidence) else "unresolved"
    return {"schema": "gym.imaging-task.v1", "spec": asdict(spec), "split": spec.parent.split,
            "origin": origin, "brief": brief, "status": status,
            "witness": {"actions": recovery, "project": witness, "evidence": evidence}}


def verify(record, spec):
    """Regenerate against a trusted selection, then release a detached policy brief."""
    require(type(record) is dict and type(record.get("witness")) is dict, "Missing witness")
    fresh = generate(spec)
    saved = deepcopy(record)
    actual = fresh["witness"]["evidence"]
    check_measurement(saved["witness"].get("evidence"), actual)
    saved["witness"]["evidence"] = actual
    require(canonical(saved) == canonical(fresh), "Task, lineage or witness changed")
    require(fresh["status"] == "verified", "Unresolved task")
    return fresh["brief"]
