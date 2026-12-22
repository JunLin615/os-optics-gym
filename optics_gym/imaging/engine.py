"""Local OS imaging analysis on a deterministic, uniformly sampled pupil."""

from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from os_optics import __version__
from os_optics.local import EvaluationSession, load_project

from ..records import canonical, digest, require

PINS = Path(__file__).resolve().parents[2] / "tools" / "native-requirements.txt"
ABS_TOL_UM = 1e-5


def measure(project, *, session=None):
    """Measure geometric RMS spot radii at the native image observation."""
    require(__version__ == "0.18.0", "Use the pinned OS Engine")
    request = {"launch_grid": 40, "launch_radius_beam_radii": 3.1,
               "diffraction": False, "convergence": True, "reference": "CENTROID"}
    if session is None:
        session = EvaluationSession()
    ev = session.evaluate(load_project(project), outputs=["readings"])
    analysis = ev.results().imaging("image", request)
    complete = ev.result.outcome.execution.complete and analysis.execution.complete
    spots = []
    for q in analysis.quantities:
        path, _, metric = q.quantity_id.rpartition(".")
        if metric != "geometric_spot_rms_radius":
            continue
        rays = analysis.arrays.get(path + ".rays", {})
        converged = q.convergence is not None and q.convergence.converged is True
        valid = (complete and q.state == "KNOWN" and q.unit == "um" and converged
                 and rays.get("pupil") == "APERTURE" and q.value is not None
                 and math.isfinite(q.value) and q.value >= 0)
        spots.append({
            "source": q.scope.source_id, "wavelength_nm": q.scope.wavelength_nm,
            "state": str(q.state), "pupil": rays.get("pupil"),
            "rays_arrived": list(rays.get("rays_arrived", ())), "converged": converged,
            "rms_um": q.value if valid else None,
        })
    return {
        "schema": "gym.imaging.v1", "project_sha256": digest(project),
        "os_project_hash": ev.identity["project_hash"], "engine_input_hash": ev.engine_input_hash,
        "engine_build": ev.identity["engine_build_id"], "analysis_version": analysis.analysis_version,
        "requirements_sha256": sha256(PINS.read_bytes()).hexdigest(),
        "observation": "image", "request": request, "complete": complete,
        "issues": sorted({str(issue.code) for issue in ev.result.issues}), "spots": spots,
    }


def check_measurement(saved, fresh):
    """Require identical provenance and availability, allowing only stated spot drift."""
    require(type(saved) is dict and type(saved.get("spots")) is list, "Invalid imaging record")
    copy = deepcopy(saved)
    for prior, actual in zip(copy["spots"], fresh["spots"], strict=True):
        require(type(prior) is dict and "rms_um" in prior, "Missing spot radius")
        value = prior["rms_um"]
        if actual["rms_um"] is not None:
            require(type(value) in (int, float) and 0 <= value < 1e100 and
                    math.isclose(value, actual["rms_um"], rel_tol=0, abs_tol=ABS_TOL_UM),
                    "Measured spot changed")
            prior["rms_um"] = actual["rms_um"]
    require(canonical(copy) == canonical(fresh), "Imaging setup or provenance changed")
