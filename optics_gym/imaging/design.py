"""Copy-on-edit operations on Gym's native refracting lens fixtures."""

from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from os_optics.local import EvaluationSession, load_project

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


SILICA_SHA256 = "b3d23ae359f2cd4825772aa4ebcc24df90eb6c3dc6a03a003d32b35dc786866b"
SURFACE_UNITS = {"radius": "mm", "curvature": "1/mm", "conic": "1", "a4": "mm^-3", "a6": "mm^-5"}


def glass(name):
    require(type(name) is str, "Expected a glass ID")
    if name == "N-BK7":
        return singlet()["model_materials"][0]
    require(name == "FUSED-SILICA", "Unknown glass ID")
    data = (SINGLET / "silica.json").read_bytes()
    require(sha256(data).hexdigest() == SILICA_SHA256, "Silica fixture changed")
    return json.loads(data, object_pairs_hook=unique_fields)


def _set_glass(project, model, name):
    material = glass(name)
    rows = project["model_materials"]
    if not any(m["material_id"] == name for m in rows):
        rows.append(material)
    require(named(rows, "material_id", name) == material, "Conflicting glass definition")
    model["media"] = [name]
    _prune_materials(project)


def _prune_materials(project):
    used = {m for row in project["optical_models"] for m in row["model"].get("media", ())}
    project["model_materials"] = [m for m in project["model_materials"] if m["material_id"] in used]


def _number(value, lower, upper):
    require(type(value) in (int, float) and lower <= value <= upper,
            f"Expected a number in [{lower}, {upper}]")
    return Decimal(str(value))


def _text(number):
    return format(number.normalize(), "f") if number else "0"


def _surface_edit(model, action):
    op, value = action["op"], action["value"]
    surface = named(model["surfaces"], "surface_id", action["surface"])
    if op in ("radius", "curvature"):
        if op == "curvature":
            curvature = _number(value, -1 / 15, 1 / 15)
            if not curvature:
                for key in ("radius_mm", "conic", "aspheric_coefficients"):
                    surface.pop(key, None)
                return
            require(abs(value) >= 1 / 500, "Nonzero curvature below 1/500 per mm")
            radius = Decimal(str(1 / value))
        else:
            radius = _number(value, -500, 500)
        require(15 <= abs(radius) <= 500, "Radius magnitude outside 15–500 mm")
        surface["radius_mm"] = _text(radius)
    elif op == "conic":
        surface["conic"] = _text(_number(value, -3, 3))
    else:
        index, bound = (0, 5e-5) if op == "a4" else (1, 5e-7)
        coefficients = surface.setdefault("aspheric_coefficients", [])
        while len(coefficients) <= index:
            coefficients.append("0")
        coefficients[index] = _text(_number(value, -bound, bound))


def _z(component):
    return Decimal(str(component["nominal_pose"]["position_mm"][2]))


def _rear(project, component):
    z = _z(component)
    if component["optical_role"] == "lens":
        model = lens_model(project, component["instance_id"])
        z += Decimal(model["surfaces"][1]["vertex_z_mm"])
    return z


def _placed_z(previous, gap):
    """Round an absolute float pose inward at a requested gap boundary."""
    z = float(previous + _number(gap, 2, 30))
    stored_gap = Decimal(str(z)) - previous
    if stored_gap < 2:
        return math.nextafter(z, math.inf)
    if stored_gap > 30:
        return math.nextafter(z, -math.inf)
    return z


def optical_order(project):
    """Axial order of the physical stop and refracting elements."""
    parts = [c for c in project["components"] if c["optical_role"] in ("aperture", "lens")]
    return [c["instance_id"] for c in sorted(parts, key=_z)]


def validate_geometry(project, order):
    """Check axial placement and delegate curved-body intersection tests to OS."""
    require(optical_order(project) == order and order[0] == "stop", "Optical elements crossed")
    previous = None
    for element in order:
        part = named(project["components"], "instance_id", element)
        if previous is not None:
            require(_z(part) - previous >= 2, "Axial gap below 2 mm")
        previous = _rear(project, part)
    image = named(project["observations"], "observation_id", "image")
    require(Decimal(str(image["pose"]["position_mm"][2])) - previous >= 2, "Insufficient image clearance")
    result = EvaluationSession().evaluate(load_project(project), outputs=["solid_check"])
    require(result.optical_solids.valid, "OS rejected lens geometry")


def _apply(project, action, order):
    op, element, value = action["op"], action["element"], action["value"]
    component = named(project["components"], "instance_id", element)
    if op == "stop":
        require(element == "stop" and component["optical_role"] == "aperture", "Expected the physical stop")
        component["nominal_pose"]["position_mm"][2] = float(_number(value, -2, 2))
        return
    model = lens_model(project, element)
    require(len(model["surfaces"]) == 2 and model["surfaces"][0]["vertex_z_mm"] == "0",
            "Expected a two-surface element with a local front origin")
    if op in SURFACE_UNITS:
        _surface_edit(model, action)
    elif op == "thickness":
        model["surfaces"][1]["vertex_z_mm"] = _text(_number(value, 0.5, 10))
    elif op == "gap":
        previous = named(project["components"], "instance_id", action["after"])
        require(order.index(element) > 0 and order[order.index(element) - 1] == action["after"],
                "Gap must follow the preceding element")
        component["nominal_pose"]["position_mm"][2] = _placed_z(_rear(project, previous), value)
    elif op == "glass":
        _set_glass(project, model, value)


def _insert(project, action, order):
    keys = {"op", "element", "after", "gap_mm", "thickness_mm", "front_mm", "back_mm", "glass"}
    require(action.keys() == keys, "Unexpected or missing insert fields")
    name = action["element"]
    require(type(name) is str and re.fullmatch(r"L[1-9][0-9]?", name), "Expected lens ID L1 to L99")
    require(not any(c["instance_id"] == name for c in project["components"])
            and not any(m["model_id"] == name for m in project["optical_models"]), "ID already in use")
    previous = named(project["components"], "instance_id", action["after"])
    require(action["after"] in order, "Expected a lens or stop predecessor")
    z = _placed_z(_rear(project, previous), action["gap_mm"])
    template = singlet()
    lens = named(template["components"], "instance_id", "L1")
    model = lens_model(template, "L1")
    lens.update(instance_id=name, optical_model_id=name,
                custom_part={"custom_part_key": name, "description": "Gym inserted lens"})
    lens["nominal_pose"]["position_mm"][2] = z
    for key, surface in (("front_mm", "S1"), ("back_mm", "S2")):
        _surface_edit(model, {"op": "radius", "surface": surface, "value": action[key]})
    model["surfaces"][1]["vertex_z_mm"] = _text(_number(action["thickness_mm"], 0.5, 10))
    project["components"].append(lens)
    project["optical_models"].append({"model_id": name, "model": model})
    _set_glass(project, model, action["glass"])
    order.insert(order.index(action["after"]) + 1, name)


def _remove(project, action, order):
    require(action.keys() == {"op", "element"}, "Expected a lens ID to remove")
    name = action["element"]
    lens_model(project, name)
    require(len(order) > 2, "Keep at least one lens")
    part = named(project["components"], "instance_id", name)
    project["components"].remove(part)
    model = named(project["optical_models"], "model_id", part["optical_model_id"])
    project["optical_models"].remove(model)
    _prune_materials(project)
    order.remove(name)


def _adjust(result, action, order):
    op = action["op"]
    keys = {"op", "element", "value"}
    if op in SURFACE_UNITS:
        keys.add("surface")
    elif op == "gap":
        keys.add("after")
    else:
        require(op in ("stop", "glass", "thickness"), "Unknown edit")
    if op != "glass":
        keys.add("unit")
        require(type(action.get("unit")) is str and action["unit"] == SURFACE_UNITS.get(op, "mm"),
                "Incorrect edit unit")
    require(action.keys() == keys, "Unexpected or missing edit fields")
    _apply(result, action, order)


def edit(project, action):
    """Return a detached, geometry-checked Project or raise without changing the input."""
    require(type(action) is dict and type(action.get("op")) is str, "Expected a prescription action")
    result = deepcopy(project)
    order = optical_order(project)
    handler = {"insert": _insert, "remove": _remove}.get(action["op"], _adjust)
    handler(result, action, order)
    validate_geometry(result, order)
    return result
