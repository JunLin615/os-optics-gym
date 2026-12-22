"""Adapt selected OS Lens surface sequences to a common editable bench."""

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import json
import math

from ..records import digest, require, unique_fields
from .design import edit, named, singlet
from .sources import SOURCES, import_lens


@dataclass(frozen=True)
class Layout:
    radius_scales: tuple
    gaps_mm: tuple
    glass: tuple
    image_z_mm: float


# Each entry retains lens order, surface signs, planes and centre thickness.
LAYOUTS = {
    "ramsden": Layout((2, 2), (18,), ("N-BK7", "FUSED-SILICA"), 57.5),
    "huygens": Layout((3.4, 3.4), (14,), ("N-BK7", "N-BK7"), 59.1),
    "triplet": Layout((1, 1.8, 1), (5.585, 6.51), ("N-BK7", "FUSED-SILICA", "N-BK7"), 49.1),
    "four": Layout((0.8,) * 4, (3, 5.4, 9), ("N-BK7", "N-BK7", "FUSED-SILICA", "N-BK7"), 70.7),
}


def _bench(layout, field):
    project = singlet()
    project["observations"][0]["pose"]["position_mm"][2] = layout.image_z_mm
    stop = named(project["optical_models"], "model_id", "stop")
    stop["model"]["opening_radius_mm"] = str(field["stop_radius_mm"])
    axis = named(project["components"], "instance_id", "axis")
    axis["source_model"]["wavelength_nm"] = field["wavelength_nm"]
    # Both chief rays pass through the centre of the original physical stop.
    theta = math.radians(field["angle_deg"])
    edge = deepcopy(axis)
    edge["instance_id"] = "edge"
    edge["custom_part"] = {"custom_part_key": "edge", "description": "Off-axis field"}
    edge["nominal_pose"] = {"position_mm": [-5 * math.tan(theta), 0, -5],
                            "quaternion_wxyz": [math.cos(theta / 2), 0, math.sin(theta / 2), 0]}
    project["components"].append(edge)
    return project


def _radius(surface, scale):
    return float(Decimal(surface.get("radius_mm", "0")) * Decimal(str(scale)))


def _prescription(original, layout):
    models = original["optical_models"]
    compound, = [m["model"] for m in models if m["model"]["model_kind"] == "COMPOUND"]
    members = [named(models, "model_id", m["model_id"]) for m in compound["members"]]
    lenses = [m for m in members if m["model"]["model_kind"] == "SURFACE_SEQUENCE"]
    for i, (lens, scale, glass) in enumerate(zip(lenses, layout.radius_scales, layout.glass, strict=True)):
        a, b = lens["model"]["surfaces"]
        require(Decimal(a["vertex_z_mm"]) == 0, "Unexpected Lens front origin")
        yield {"model": lens["model_id"], "element": f"L{i + 1}", "glass": glass,
               "gap_mm": layout.gaps_mm[i - 1] if i else 4,
               "thickness_mm": float(b["vertex_z_mm"]),
               "front_mm": _radius(a, scale), "back_mm": _radius(b, scale)}


def _shape(element, side, radius):
    if radius:
        return {"op": "radius", "element": element, "surface": side, "unit": "mm", "value": radius}
    return {"op": "curvature", "element": element, "surface": side, "unit": "1/mm", "value": 0}


def insert_actions(row, after):
    """Use a shallow spherical face during insertion, then flatten any plane."""
    action = {"op": "insert", "element": row["element"], "after": after,
              "gap_mm": row["gap_mm"], "thickness_mm": row["thickness_mm"],
              "front_mm": row["front_mm"] or 500, "back_mm": row["back_mm"] or 500,
              "glass": row["glass"]}
    yield action
    for side, key in (("S1", "front_mm"), ("S2", "back_mm")):
        if not row[key]:
            yield _shape(row["element"], side, 0)


def adapt(source, field):
    """Derive a Gym prescription from the exact imported compound, retaining its lineage."""
    require(source in SOURCES, "Unregistered Lens source")
    data, origin = import_lens(source.split, source.record_id)
    layout = LAYOUTS[source.name]
    rows = list(_prescription(json.loads(data, object_pairs_hook=unique_fields), layout))
    project = _bench(layout, field)
    first = rows[0]
    actions = [_shape("L1", "S1", first["front_mm"]), _shape("L1", "S2", first["back_mm"]),
               {"op": "thickness", "element": "L1", "unit": "mm", "value": first["thickness_mm"]}]
    for prev, row in zip(rows, rows[1:]):
        actions.extend(insert_actions(row, prev["element"]))
    for action in actions:
        project = edit(project, action)
    transforms = [
        {"op": "gym.bench.v1", "template_sha256": digest(singlet()), "field": deepcopy(field),
         "image_z_mm": layout.image_z_mm, "radius_scales": list(layout.radius_scales),
         "prescription": rows, "actions": actions, "result_sha256": digest(project)},
    ]
    return project, {"import": origin, "transformations": transforms}
