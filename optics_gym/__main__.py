"""Run a deterministic focus episode or verify its saved trajectory offline."""

import argparse
from pathlib import Path

from .episode import Episode
from .evidence import recorded
from .feedback import training_feedback
from .trajectory import Trajectory


def show_reading(observation):
    evidence = recorded(observation)
    if evidence.beam_radius_mm is None:
        print("No local OS measurement available.")
    else:
        print(f"Recorded local OS simulation at {observation.lens_z_mm} mm. "
              f"Beam radius {evidence.beam_radius_mm:.6f} mm ({evidence.assessment}).")
    return evidence


def example(args) -> Episode:
    episode = Episode(attempt_limit=4 if args.attempts is None else args.attempts)
    start = episode.observe()
    print(f"Screen at {start.screen_z_mm} mm. Target beam radius <= {start.max_beam_radius_mm} mm.")
    print(f"Reset lens to {start.lens_z_mm} mm. Rail {start.task.min_z_mm} to {start.task.max_z_mm} mm.")
    for position in ((105,) if args.direct else (120, 105)):
        step = episode.move_lens(position)
        print(f"Move to {position} mm: {step.diagnostic}. Lens at {step.observation.lens_z_mm} mm."
              f" Attempts left: {step.observation.remaining_attempts}.")
        if step.terminal_reason:
            break
    else:
        episode.submit(project_path=args.project)
    if args.trajectory:
        with args.trajectory.open("x", encoding="utf-8") as output:
            output.write(Trajectory(episode.history).to_json() + "\n")
    return episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Save the submitted native Project as a new JSON file")
    parser.add_argument("--attempts", type=int, help="Attempt budget including submission (default 4)")
    parser.add_argument("--direct", action="store_true", help="Skip the first rejected move")
    parser.add_argument("--trajectory", type=Path, help="Write a new trajectory file")
    parser.add_argument("--replay", type=Path, help="Verify a completed trajectory without any writes")
    parser.add_argument("--expected-sha256", help="Require this trusted trajectory identity during replay")
    args = parser.parse_args()
    if args.replay and (args.project or args.direct or args.trajectory or args.attempts is not None):
        parser.error("Replay does not accept episode or export options")
    if not args.replay and args.expected_sha256 is not None:
        parser.error("--expected-sha256 requires --replay")
    if args.project and args.trajectory and args.project.resolve() == args.trajectory.resolve():
        parser.error("Use separate Project and trajectory files")
    try:
        if args.replay:
            trajectory = Trajectory.from_json(args.replay.read_text(encoding="utf-8"))
            episode = trajectory.replay(expected_sha256=args.expected_sha256)
        else:
            episode = example(args)
            trajectory = Trajectory(episode.history)
        show_reading(trajectory.steps[0].before)
        evidence = show_reading(episode.observe())
        feedback = training_feedback(trajectory, evidence)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.replay:
        print(f"Verified {len(trajectory.steps)} decisions.")
    print(f"Project: {episode.observe().project_sha256}")
    print(f"Trajectory: {trajectory.identity}")
    print(f"Training reward: {feedback.reward} (attempt cost {feedback.attempt_cost}).")
    print(f"Terminal reason: {episode.terminal_reason}. No Arena evaluation.")
    if not args.replay and episode.terminal_reason == "unrecoverable_error":
        parser.error("Could not write a new Project. Check that the destination is writable and unused.")
    if args.project and episode.terminal_reason == "exhaustion":
        parser.error("No Project submitted. The attempt budget was exhausted.")


if __name__ == "__main__":
    main()
