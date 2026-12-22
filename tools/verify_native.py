"""Reproduce a rail task's simulations with the optional pinned local OS Engine."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from os_optics import __version__
from os_optics.local import load_project as native_load, run_optical_project

from optics_gym.project import FAMILIES, FOCUS, family_by_name, lens_position, load_project
from optics_gym.records import digest
from optics_gym.variants import MAX_Z_MM, MIN_Z_MM


def simulate(family):
    if __version__ != "0.18.0":
        raise ValueError("Use the pinned os-optics 0.18.0 wheel")
    project = load_project(family.name)
    maximum = project["targets"][0]["maximum"]
    samples = []
    for position in range(MIN_Z_MM, MAX_Z_MM + 1):
        lens_position(project)[2] = position
        run = run_optical_project(native_load(project))
        target, = run.result.targets
        summary = run.summary()
        if (not summary["execution"]["complete"] or target.validity
                or (target.target_id, target.observation_id, target.metric, target.unit)
                != ("spot", "screen", "beam_radius_mm", "mm")
                or target.maximum != maximum
                or (target.assessment, target.status) not in {("MET", "PASS"), ("UNMET", "FAIL")}
                or not math.isfinite(target.value) or target.value < 0):
            raise ValueError(f"Unexpected local result at {position} mm: {target}")
        samples.append({
            "lens_z_mm": position,
            "project_sha256": digest(project),
            "os_project_hash": summary["project_hash"],
            "engine_input_hash": run.engine_input_hash,
            "beam_radius_mm": target.value,
            "assessment": target.assessment.value,
        })
    runtime = run.local_validation.runtime
    return {
        "schema": "gym.local-os.v1",
        "fixture_sha256": family.fixture_sha256,
        "requirements_sha256": sha256(Path(__file__).with_name("native-requirements.txt").read_bytes()).hexdigest(),
        "engine_build_id": runtime.engine_build_id,
        "engine_schema_version": runtime.engine_schema_version,
        "numerical_config_version": runtime.numerical_config_version,
        "target_id": "spot",
        "observation_id": "screen",
        "screen_z_mm": project["observations"][0]["pose"]["position_mm"][2],
        "max_beam_radius_mm": maximum,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=[f.name for f in FAMILIES], default=FOCUS.name)
    parser.add_argument("--dump", action="store_true", help="Print current OS readings as JSON")
    args = parser.parse_args()
    family = family_by_name(args.family)
    current = simulate(family)
    if args.dump:
        print(json.dumps(current, indent=2, allow_nan=False))
        return
    data = family.readings.read_bytes()
    if sha256(data).hexdigest() != family.recording_sha256:
        raise ValueError("Local OS recording changed")
    saved = json.loads(data)
    for sample, reference in zip(current["samples"], saved["samples"], strict=True):
        value = sample.pop("beam_radius_mm")
        if not math.isclose(value, reference.pop("beam_radius_mm"), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Changed beam radius at {sample['lens_z_mm']} mm")
        print(f"Lens at {sample['lens_z_mm']} mm. Simulated radius {value:.8f} mm ({sample['assessment']}).")
    if current != saved:
        raise ValueError("Local OS provenance or assessment changed")


if __name__ == "__main__":
    main()
