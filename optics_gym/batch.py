"""Run or replay a deterministic batch of local beam-radius searches."""

import argparse
from pathlib import Path

from .evidence import recorded
from .project import FAMILIES
from .rollouts import Batch, Rollout, run_batch
from .variants import Variant


def example_requests(seed=0, split=None):
    return [
        Rollout(Variant.create(family.name, variant_seed), seed, budget)
        for family in FAMILIES if split is None or family.split == split
        for variant_seed, budget in ((0, 3), (0, 8), (1, 6))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "evaluation"), help="Run just one split")
    parser.add_argument("--seed", type=int, help="Policy seed (default 0)")
    parser.add_argument("--reverse", action="store_true", help="Execute requests in reverse order")
    parser.add_argument("--save", type=Path, help="Save the batch to a new JSON file")
    parser.add_argument("--replay", type=Path, help="Verify a batch against the scripted policy")
    parser.add_argument("--expected-sha256", help="Trusted batch hash for replay")
    args = parser.parse_args()
    if args.replay and (args.save or args.reverse or args.seed is not None or args.split):
        parser.error("Replay takes no generation options")
    if args.expected_sha256 is not None and not args.replay:
        parser.error("--expected-sha256 requires --replay")
    try:
        if args.replay:
            batch = Batch.from_json(args.replay.read_text(encoding="utf-8"))
            batch.replay(expected_sha256=args.expected_sha256)
            print(f"Verified {len(batch.traces)} episodes and scripted actions.")
        else:
            requests = example_requests(0 if args.seed is None else args.seed, args.split)
            batch = run_batch(reversed(requests) if args.reverse else requests)
            if args.save:
                with args.save.open("x", encoding="utf-8") as output:
                    output.write(batch.to_json() + "\n")
        for trace in batch.traces:
            start, end = trace.steps[0].before, trace.steps[-1].observation
            reading = recorded(end)
            print(f"{start.task.name} | seed {start.run.seed} | {end.index}/{start.remaining_attempts} attempts"
                  f" | {start.lens_z_mm} -> {end.lens_z_mm} mm | {reading.beam_radius_mm:.6f} mm"
                  f" ({reading.assessment})")
        print(f"Batch: {batch.identity}")
        print("Recorded local OS simulations. No Arena evaluation.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
