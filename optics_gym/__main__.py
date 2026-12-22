"""Run the same deterministic recovery episode without a model or service."""

import argparse
import json
from pathlib import Path

from .episode import MAX_Z_MM, MIN_Z_MM, Episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Save the submitted native Project as a new JSON file")
    args = parser.parse_args()
    episode = Episode()
    start = episode.observe()
    print(f"Screen at {start.screen_z_mm} mm. Target beam radius <= {start.max_beam_radius_mm} mm.")
    print(f"Reset lens to {start.lens_z_mm} mm. Rail {MIN_Z_MM} to {MAX_Z_MM} mm.")
    for position in (120, 105):
        step = episode.move_lens(position)
        print(f"Move to {position} mm: {step.diagnostic}. Lens at {step.observation.lens_z_mm} mm.")
    print(f"Terminal reason: {episode.submit().terminal_reason}. No Arena evaluation.")
    if args.project:
        try:
            with args.project.open("x", encoding="utf-8") as output:
                json.dump(episode.project, output, indent=2, allow_nan=False)
                output.write("\n")
        except OSError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
