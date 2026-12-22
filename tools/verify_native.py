"""Reproduce the focus simulations with the optional pinned local OS Engine."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from os_optics import __version__
from os_optics.local import load_project, run_optical_project

from optics_gym import Episode
from optics_gym.project import FIXTURE, FIXTURE_SHA256


def simulate():
    if __version__ != "0.18.0":
        raise ValueError("Use the pinned os-optics 0.18.0 wheel")
    start = Episode().observe()
    samples = []
    for position in range(start.task.min_z_mm, start.task.max_z_mm + 1):
        env = Episode()
        observation = env.move_lens(position).observation
        run = run_optical_project(load_project(env.project))
        target, = run.result.targets
        summary = run.summary()
        if (not summary["execution"]["complete"] or target.validity
                or (target.target_id, target.observation_id, target.metric, target.unit)
                != ("spot", "screen", "beam_radius_mm", "mm")
                or target.maximum != observation.max_beam_radius_mm
                or (target.assessment, target.status) not in {("MET", "PASS"), ("UNMET", "FAIL")}
                or not math.isfinite(target.value) or target.value < 0):
            raise ValueError(f"Unexpected local result at {position} mm: {target}")
        samples.append({
            "lens_z_mm": position,
            "project_sha256": observation.project_sha256,
            "os_project_hash": summary["project_hash"],
            "engine_input_hash": run.engine_input_hash,
            "beam_radius_mm": target.value,
            "assessment": target.assessment.value,
        })
    runtime = run.local_validation.runtime
    return {
        "schema": "gym.local-os.v1",
        "fixture_sha256": FIXTURE_SHA256,
        "requirements_sha256": sha256(Path(__file__).with_name("native-requirements.txt").read_bytes()).hexdigest(),
        "engine_build_id": runtime.engine_build_id,
        "engine_schema_version": runtime.engine_schema_version,
        "numerical_config_version": runtime.numerical_config_version,
        "target_id": "spot",
        "observation_id": "screen",
        "screen_z_mm": start.screen_z_mm,
        "max_beam_radius_mm": start.max_beam_radius_mm,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", action="store_true", help="Print current OS readings as JSON")
    args = parser.parse_args()
    current = simulate()
    if args.dump:
        print(json.dumps(current, indent=2, allow_nan=False))
        return
    saved = json.loads(FIXTURE.with_name("readings.json").read_bytes())
    for sample, reference in zip(current["samples"], saved["samples"], strict=True):
        value = sample.pop("beam_radius_mm")
        if not math.isclose(value, reference.pop("beam_radius_mm"), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Changed beam radius at {sample['lens_z_mm']} mm")
        print(f"Lens at {sample['lens_z_mm']} mm. Simulated radius {value:.8f} mm ({sample['assessment']}).")
    if current != saved:
        raise ValueError("Local OS provenance or assessment changed")


if __name__ == "__main__":
    main()
