"""Small, single-worker OS Kit studies with independent aperture retraces."""

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from os_optics.local import load_project
from os_optics_kit import optimize, tolerance_study

from ..records import digest, integer, require
from .design import lens_model, named
from .engine import measure
from .tasks import meets, task_edit


def _radius_interval(lo, hi):
    return (type(lo) in (float, int) and type(hi) in (float, int)
            and (-500 <= lo < hi <= -15 or 15 <= lo < hi <= 500))


def _proxy(brief):
    # These target readings use the source beams. Only measure() evaluates
    # the brief on the physical aperture with its convergence checks.
    return {
        "compute_budget": {"max_interactions_per_path": 96, "max_paths": 8192,
                           "max_trace_steps": 200000, "pupil_points_per_ring": 12,
                           "pupil_ring_count": 4},
        "targets": [{"target_id": "spot_" + source, "metric": "spot_rms_mm",
                     "observation_id": "image", "source_id": source,
                     "wavelength_nm": brief["field"]["wavelength_nm"],
                     "maximum": brief["goals"]["max_rms_um"] / 1000, "unit": "mm"}
                    for source in ("axis", "edge")],
    }


def plan(tool, args, brief, project):
    """Validate the entire request and compute a conservative reservation before Kit runs."""
    search = tool == "optimize"
    keys = {"lower_mm", "upper_mm", "evaluations"} if search else {"half_range_mm", "samples", "seed"}
    require(args.keys() == keys | {"element", "surface"} and "radius" in brief["allowed_ops"],
            "Expected one permitted radius")
    element, surface = args["element"], args["surface"]
    faces = lens_model(project, element)["surfaces"]
    face = named(faces, "surface_id", surface)
    require("radius_mm" in face, "Choose a curved surface")
    radius = float(face["radius_mm"])
    component = named(project["components"], "instance_id", element)
    op = {"op": "set_optical_model_value", "model_id": component["optical_model_id"],
          "path": f"/surfaces/{faces.index(face)}/radius_mm", "value": "$value"}
    proxy = _proxy(brief)
    targets = [t["target_id"] for t in proxy["targets"]]
    if search:
        lo, hi, limit = args["lower_mm"], args["upper_mm"], args["evaluations"]
        require(_radius_interval(lo, hi) and lo <= radius <= hi
                and integer(limit, minimum=1) and limit <= 16, "Invalid search limits")
        # Compare the stated decimal millimetres before subtracting close endpoints.
        width = Decimal(str(hi)) - Decimal(str(lo))
        require(width >= Decimal("0.000001"), "Search interval too narrow")
        spec = {
            "schema": "os-optics-kit.optimize-spec", "schema_version": 1,
            "variables": [{"name": "R", "unit": "mm", "bounds": [lo, hi],
                           "scale": min(4, float(width) / 2), "ops": [op]}],
            "objectives": [{"name": t, "source": {"target": t}, "scale": 0.01} for t in targets],
            "solver": {"method": "trf", "max_evaluations": limit, "diff_step": 0.001,
                       "difference": "forward", "workers": 1},
        }
        ceiling = limit + 3  # Kit verification, geometry and imaging
    else:
        half, count, seed = args["half_range_mm"], args["samples"], args["seed"]
        require(type(half) in (float, int) and 1e-6 <= half <= 0.5
                and _radius_interval(radius - half, radius + half)
                and integer(count, minimum=1) and count <= 6 and integer(seed, minimum=0),
                "Invalid tolerance limits")
        spec = {"seed": seed, "samples": count, "max_evaluations": count + 1, "targets": targets,
                "parameters": [{"name": "radius", "unit": "mm", "ops": [op],
                                "distribution": {"kind": "uniform", "low": -half, "high": half}}]}
        ceiling = 3 * count + 2  # Kit and imaging on nominal, plus geometry per sample
    return {"schema": "gym.kit-study.v1", "tool": tool, "project_sha256": digest(project),
            "work_ceiling": ceiling, "nominal_mm": radius, "compensators": [],
            "action": {"op": "radius", "element": element, "surface": surface, "unit": "mm"},
            "overlay": proxy, "spec": spec}


def _select(record, *keys):
    return {k: record[k] for k in keys}


def _search(brief, project, study, work, out):
    result = optimize.run(study["spec"] | {"project": work}, out)
    counts = _select(result["counts"], "evaluations", "by_role", "cache_hits", "verification_evaluations")
    lines = (out / "history.jsonl").read_text(encoding="utf-8").splitlines()
    trials = [_select(json.loads(line), "index", "role", "candidate", "valid", "feasible",
                      "objectives", "rays_lost", "reason", "engine_input_hash", "result_hash")
              for line in lines]
    require(len(trials) == counts["evaluations"] <= study["spec"]["solver"]["max_evaluations"],
            "Unaccounted search")
    costs = {"kit": len(trials) + counts["verification_evaluations"], "geometry": 0, "imaging": 0}
    study.update(work=costs, proxy={"status": result["status"], "identity": result["identity"],
                 "termination": result["termination"]["reason"], "counts": counts, "trials": trials})
    require(result["status"] != "INTERRUPTED", "Incomplete search")
    best, verification = result["best"], result["verification"]
    if best is None or verification is None:
        return None, None
    reproduction = verification["reproduction"]
    study["proxy"].update(best=_select(best, "index", "candidate", "objectives", "identity"),
                          verification=_select(reproduction, "status", "valid", "feasible",
                                               "within_tolerance", "tolerances", "identity_equal"))
    if (reproduction["status"] != "REPRODUCED" or not reproduction["valid"]
            or not reproduction["feasible"] or not reproduction["within_tolerance"]):
        return None, None
    costs["geometry"] = 1
    radius = best["candidate"]["R"]
    lo, hi = study["spec"]["variables"][0]["bounds"]
    require(lo <= radius <= hi, "Best candidate outside bounds")
    candidate = task_edit(brief, project, study["action"] | {"value": radius})
    saved = json.loads((out / "best-project.json").read_bytes())
    require(load_project(saved).content_hash() == best["identity"]["project_hash"]
            == load_project(candidate | study["overlay"]).content_hash(), "Unexpected Kit edit")
    costs["imaging"] = 1
    return candidate, measure(candidate)


def _tolerances(brief, project, study, work, out):
    result = tolerance_study.run_tolerance(study["spec"], out, base=work, workers=1, evaluator="session",
                                           compensation=False, plots=False, report=False)
    redraw = tolerance_study.verify_samples(out)
    n = study["spec"]["samples"]
    require(redraw["status"] == "REPRODUCED" and len(result["rows"]) == n,
            "Missing or changed tolerance samples")
    costs = {"kit": n + 1, "geometry": n, "imaging": 1}
    study.update(work=costs, samples=[],
                 proxy={**_select(result, "identity", "status", "counts", "sampling"),
                        "evaluator": "session", "nominal": result["nominal"]["targets"],
                        "redrawn_sha256": redraw["redrawn_sha256"]})
    for row in result["rows"]:
        radius = row["param:radius:value"]
        sample = {"id": row["sample_id"], "offset_mm": row["param:radius"], "radius_mm": radius,
                  "proxy": {**_select(row, "outcome", "error_code", "project_hash", "input_hash",
                                      "result_hash"),
                            "target:spot_axis": row.get("target:spot_axis"),
                            "target:spot_edge": row.get("target:spot_edge")},
                  "evidence": None, "meets": False}
        study["samples"].append(sample)
        try:
            candidate = task_edit(brief, project, study["action"] | {"value": radius})
        except ValueError:
            # Keep unbuildable samples in the denominator without inventing a spot.
            continue
        if row["project_hash"] is not None:
            require(load_project(candidate | study["overlay"]).content_hash() == row["project_hash"],
                    "Unexpected tolerance edit")
        costs["imaging"] += 1
        sample["evidence"] = measure(candidate)
        sample["meets"] = meets(brief, candidate, sample["evidence"])
    study["met"] = sum(s["meets"] for s in study["samples"])
    return project, measure(project)


def run(study, brief, project):
    """Attach Kit evidence and work to the plan. Never pass the proxy Project to the design tree."""
    execute = _search if study["tool"] == "optimize" else _tolerances
    with TemporaryDirectory(prefix="gym-study-") as directory:
        work = deepcopy(project | study["overlay"])
        return execute(brief, project, study, work, Path(directory) / "results")
