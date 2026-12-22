"""Run the same deterministic recovery episode without a model or service."""

import argparse
from pathlib import Path

from .episode import MAX_Z_MM, MIN_Z_MM, Episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Save the submitted native Project as a new JSON file")
    parser.add_argument("--attempts", type=int, default=4, help="Budget including rejected moves and submission")
    args = parser.parse_args()
    try:
        episode = Episode(attempt_limit=args.attempts)
    except ValueError as error:
        parser.error(str(error))
    start = episode.observe()
    print(f"Screen at {start.screen_z_mm} mm. Target beam radius <= {start.max_beam_radius_mm} mm.")
    print(f"Reset lens to {start.lens_z_mm} mm. Rail {MIN_Z_MM} to {MAX_Z_MM} mm.")
    for position in (120, 105):
        step = episode.move_lens(position)
        print(f"Move to {position} mm: {step.diagnostic}. Lens at {step.observation.lens_z_mm} mm."
              f" Attempts left: {step.observation.remaining_attempts}.")
        if step.terminal_reason:
            break
    else:
        step = episode.submit(project_path=args.project)
    print(f"Terminal reason: {episode.terminal_reason}. No Arena evaluation.")
    if episode.terminal_reason == "unrecoverable_error":
        parser.error("Could not write a new Project. Check that the destination is writable and unused.")
    if args.project and episode.terminal_reason == "exhaustion":
        parser.error("No Project submitted. The attempt budget was exhausted.")


if __name__ == "__main__":
    main()
