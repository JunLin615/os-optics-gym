"""Copy-on-edit operations on Gym's native refracting lens fixtures."""

from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from ..records import identifier, require, unique_fields

SINGLET = Path(__file__).resolve().parents[2] / "fixtures" / "singlet"
INITIAL_SHA256 = "5c123e26e334b877c4f7970d72ec1b9ade9616b6e8a63421954598d6697253b6"


def singlet():
    data = (SINGLET / "initial.json").read_bytes()
    require(sha256(data).hexdigest() == INITIAL_SHA256, "Singlet fixture changed")
    return json.loads(data, object_pairs_hook=unique_fields)


def named(items, key, name):
    require(identifier(name), f"Invalid {key}")
    matches = [row for row in items if row[key] == name]
    require(len(matches) == 1, f"Expected one {key} named {name}")
    return matches[0]


def lens_model(project, element):
    components = project["components"]
    lens = named(components, "instance_id", element)
    require(lens["optical_role"] == "lens", "Expected a refracting lens")
    ref = lens["optical_model_id"]
    require(sum(c.get("optical_model_id") == ref for c in components) == 1, "Shared optical model")
    model = named(project["optical_models"], "model_id", ref)["model"]
    require(model["model_kind"] == "SURFACE_SEQUENCE", "Expected a surface prescription")
    return model


def edit(project, action):
    """Apply one signed radius in mm, preserving the caller's original document."""
    require(type(action) is dict and action.keys() == {"op", "element", "surface", "unit", "value"},
            "Expected a surface edit")
    require(action["op"] == "radius" and action["unit"] == "mm", "Expected radius in mm")
    value = action["value"]
    require(type(value) in (int, float) and 15 <= abs(value) <= 500, "Radius magnitude outside 15–500 mm")
    result = deepcopy(project)
    model = lens_model(result, action["element"])
    surface = named(model["surfaces"], "surface_id", action["surface"])
    surface["radius_mm"] = format(Decimal(str(value)).normalize(), "f")
    return result
