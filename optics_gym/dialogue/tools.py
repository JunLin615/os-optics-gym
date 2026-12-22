"""Public function descriptions for the lesson's actual selectors and G4 limits."""


def _object(properties, *, optional=False):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": [] if optional else list(properties)}


def _range(lower, upper, kind="number"):
    return {"type": kind, "minimum": lower, "maximum": upper}


def _signed(lower, upper):
    return {"anyOf": [_range(-upper, -lower), _range(lower, upper)]}


def _action(selector):
    fields = {k: {"const": v} for k, v in selector.items()}
    radius = _signed(15, 500)
    if selector["op"] == "insert":
        return _object(fields | {"front_mm": radius, "back_mm": radius,
                                "gap_mm": _range(2, 30), "thickness_mm": _range(0.5, 10),
                                "glass": {"enum": ["N-BK7", "FUSED-SILICA"]}})
    curvature = _signed(1 / 500, 1 / 15)
    curvature["anyOf"].append({"const": 0})
    unit, value = {"radius": ("mm", radius), "curvature": ("1/mm", curvature),
                   "gap": ("mm", _range(2, 30))}[selector["op"]]
    return _object(fields | {"unit": {"const": unit}, "value": value})


def tools(brief, *, first_order=False):
    """Describe argument shapes. Native geometry and live budget checks still apply."""
    catalog = []

    def add(name, description, args=None, *, optional=False):
        catalog.append({"name": name, "description": description,
                        "parameters": _object(args or {}, optional=optional)})

    string = {"type": "string"}
    surface = next(v for v in brief["variables"] if v["op"] == "radius")
    target = {k: {"const": surface[k]} for k in ("element", "surface")}
    add("inspect", "Read current Project and stored reading. Zero work.")
    add("retrieve", "Search training references by EFL interval in mm, or import one as a reference. "
        "Zero work to search, one to import.",
        {"focal_mm": {"type": "array", "minItems": 2, "maxItems": 2,
                      "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 1000}},
         "record_id": string}, optional=True)
    add("edit", "Apply one allowed lens change. One work unit per attempt.",
        {"action": {"oneOf": [_action(v) for v in brief["variables"]]}})
    add("measure", "Trace both fields at the physical stop. One work.")
    if first_order:
        add("paraxial", "Reduced ABCD on height (mm) and reduced angle (rad) between the outer "
            "lens vertices at the field wavelength. One work.")
    add("fork", "Create and enter a branch at the current node. Zero work.")
    add("switch", "Select an existing branch tip. Zero work.", {"branch": string})
    add("compare", "Compare two measured tips without switching. Zero work.", {"branch": string})
    add("rollback", "Restore a Kit ancestor on the current branch. Zero work.", {"kit_node": string})
    add("optimize", "Fit the signed radius with Kit. Bounds must enclose the current radius, "
        "keep its sign and span at least 0.000001 mm. Reserve evaluations + 3 work.",
        target | {"lower_mm": _signed(15, 500), "upper_mm": _signed(15, 500),
                  "evaluations": _range(1, 16, "integer")})
    add("tolerance", "Sample uniform radius errors with no compensation. Reserve 3 × samples + 2 work.",
        target | {"half_range_mm": _range(1e-6, 0.5), "samples": _range(1, 6, "integer"),
                  "seed": _range(0, 2**63 - 1, "integer")})
    add("submit", "Retrace the current design and end the episode. One work.")
    return catalog
