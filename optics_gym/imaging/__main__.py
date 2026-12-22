"""Verify the original and edited N-BK7 prescriptions with the pinned OS Engine."""

import argparse
import json
from pathlib import Path

from ..records import canonical, require, unique_fields
from .design import SINGLET, edit, lens_model, named, singlet
from .engine import check_measurement, measure


def replay_radius():
    record = json.loads((SINGLET / "radius.json").read_bytes(), object_pairs_hook=unique_fields)
    before = singlet()
    edited = edit(before, record["action"])
    after = json.loads((SINGLET / "edited.json").read_bytes(), object_pairs_hook=unique_fields)
    require(canonical(edited) == canonical(after), "Saved prescription differs from the radius edit")
    values = []
    for label, project in (("before", before), ("after", after)):
        actual = measure(project)
        check_measurement(record[label], actual)
        spot, = actual["spots"]
        require(spot["rms_um"] is not None, "No converged geometric spot")
        values.append(spot["rms_um"])
    require(values[1] < values[0], "The edited lens did not improve the spot")
    action = record["action"]
    radii = []
    for project in (before, after):
        lens = lens_model(project, action["element"])
        radii.append(named(lens["surfaces"], "surface_id", action["surface"])["radius_mm"])
    return after, values, f"{action['element']}/{action['surface']} radius {radii[0]} -> {radii[1]} mm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New file for the verified native Project")
    args = parser.parse_args()
    try:
        project, values, change = replay_radius()
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(project, indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"N-BK7, 550 nm. {change}. Image plane fixed at z = 56 mm.")
    print(f"Local OS geometric RMS spot radius {values[0]:.6f} -> {values[1]:.6f} um.")


if __name__ == "__main__":
    main()
