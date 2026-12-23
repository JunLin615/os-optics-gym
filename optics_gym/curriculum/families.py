"""Original, split-before-generation lens families on the MIT Gym imaging bench."""

from contextvars import ContextVar
from dataclasses import asdict, dataclass
from decimal import localcontext
import math

from os_optics.local import load_project, paraxial_analysis

from ..checkpoint import ROOT, prescription_context
from ..imaging.benches import Layout, _bench, insert_actions
from ..imaging.design import edit, optical_order, singlet, validate_geometry
from ..records import digest, require


@dataclass(frozen=True)
class Element:
    front_mm: int
    back_mm: int
    thickness_mm: int
    gap_mm: int  # before this element
    glass: str = "N-BK7"


@dataclass(frozen=True)
class Family:
    name: str
    split: str
    object_z_mm: int | None  # None denotes a field at infinity
    elements: tuple[Element, ...]


# Each is an original design. No G3 publication or G6 evaluation source is reused.
SILICA = "FUSED-SILICA"
FAMILIES = (
    Family("relay", "train", -170, (Element(88, -64, 4, 4), Element(64, -88, 4, 8))),
    Family("objective", "train", None, (Element(48, -80, 4, 4),
                                         Element(-54, 75, 3, 5, SILICA), Element(42, -90, 4, 6))),
    Family("telephoto", "validation", None, (Element(42, -52, 5, 4),
                                             Element(-80, 120, 3, 19, SILICA))),
    Family("retrofocus", "final", None, (Element(-85, 120, 3, 4, SILICA), Element(40, -60, 5, 12))),
    Family("symmetric", "final", -240, (Element(60, -90, 4, 4), Element(-110, 160, 3, 4, SILICA),
                                         Element(-160, 110, 3, 10, SILICA), Element(90, -60, 4, 4))),
)


def check_partition(families):
    require(len({f.name for f in families}) == len(families), "Duplicate family")
    owners = {}
    for family in families:
        require(family.split in ("train", "validation", "final"), "Unknown split")
        require(owners.setdefault(family.elements, family.split) == family.split,
                "Same prescription assigned across splits")


# Scoped to a single family by the frozen G13 runner. Ordinary lesson
# construction, curriculum progression and training keep the split closed.
_final_source = ContextVar("gym_final_source", default=None)


def select(name, split):
    """Resolve a trusted root before constructing any Project."""
    check_partition(FAMILIES)
    require(type(name) is str and type(split) is str, "Invalid selection")
    require(split in ("train", "validation") or (split == "final" and _final_source.get() == name),
            "Final families reserved for the frozen G13 comparison")
    roots = [f for f in FAMILIES if f.name == name and f.split == split]
    require(len(roots) == 1, "Source outside the selected split")
    return roots[0]


def _finite(project, object_z, field):
    # The imaging trace samples the local Gaussian wavefront. A pupil ray
    # launched from a transverse offset x has slope x * Re(1/q).
    # In vacuum set Re(1/q) to the reciprocal distance to the object point.
    points = {}
    wavelength_mm = field["wavelength_nm"] * 1e-6
    for source in project["components"]:
        if source["optical_role"] != "source":
            continue
        key = source["instance_id"]
        theta = math.radians(field["angle_deg"]) if key == "edge" else 0
        z = source["nominal_pose"]["position_mm"][2]
        distance = (z - object_z) / math.cos(theta)
        # Project the nominal 1 mm launch scale at the stop back to the source.
        w = (z - object_z) / -object_z
        q = 1 / complex(1 / distance, -wavelength_mm / (math.pi * w**2))
        source["source_model"].update(waist_position_mm=-q.real,
                                      waist_radius_mm=math.sqrt(wavelength_mm * q.imag / math.pi))
        points[key] = [object_z * math.tan(theta) if theta else 0, 0, object_z]
    return {"conjugate": "finite", "points_mm": points}


def _image_plane(project, object_z, wavelength):
    """Use the unperturbed first-order image once, then fix the detector."""
    names = optical_order(project)[1:]
    system = paraxial_analysis(load_project(project), {"components": names, "wavelength_nm": wavelength})["system"]
    (a, b), (c, d) = system["abcd"]
    if object_z is None:
        distance = system["bfl_mm"]
    else:
        s = system["input_plane_mm"][2] - object_z
        distance = -(a * s + b) / (c * s + d)
    return round(system["output_plane_mm"][2] + distance, 6)


def reference(name, split, *, wavelength_nm=550):
    """Build the private nominal design and the immutable conjugate data."""
    family = select(name, split)
    require(type(wavelength_nm) is int and wavelength_nm in (500, 550, 620), "Unknown wavelength")
    field = {"angle_deg": 1.5, "wavelength_nm": wavelength_nm, "stop_radius_mm": 3}
    with localcontext(prescription_context()):
        # A temporary plane beyond the stack allows solid checks during assembly.
        project = _bench(Layout((), (), (), 500), field)
        project["environment"] = {"pressure_pa": "0"}
        obj = {"conjugate": "infinite"} if family.object_z_mm is None else _finite(
            project, family.object_z_mm, field)
        first, *others = family.elements
        actions = [{"op": "radius", "element": "L1", "surface": side, "unit": "mm", "value": radius}
                   for side, radius in (("S1", first.front_mm), ("S2", first.back_mm))]
        actions.extend([{"op": "gap", "element": "L1", "after": "stop", "unit": "mm", "value": first.gap_mm},
                        {"op": "thickness", "element": "L1", "unit": "mm", "value": first.thickness_mm},
                        {"op": "glass", "element": "L1", "value": first.glass}])
        for index, lens in enumerate(others, 2):
            actions.extend(insert_actions(asdict(lens) | {"element": f"L{index}"}, f"L{index - 1}"))
        for action in actions:
            project = edit(project, action)
        z = _image_plane(project, family.object_z_mm, wavelength_nm)
        project["observations"][0]["pose"]["position_mm"][2] = z
        validate_geometry(project, optical_order(project))
    bench = {"object": obj, "image_z_mm": z, "field": field, "pressure_pa": 0}
    root = asdict(family)
    root["elements"] = list(root["elements"])
    return project, {"family": root, "root_sha256": digest(root),
                     "template_sha256": digest(singlet()), "actions": actions, "bench": bench,
                     "reference_sha256": digest(project), "license": (ROOT / "LICENSE").read_text(encoding="utf-8")}
