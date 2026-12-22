"""Export or verify scripted training decisions offline without a model."""

import argparse
from pathlib import Path

from .dataset import TrainingSet
from .feedback import DEFAULT_COST_PER_ATTEMPT, DEFAULT_TARGET_BONUS
from .rollouts import Batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--export", type=Path, metavar="BATCH", help="Read a training-only batch")
    operation.add_argument("--verify", type=Path, metavar="DATA", help="Re-import and verify a training set")
    parser.add_argument("--output", type=Path, help="New training JSON file for export")
    parser.add_argument("--target-bonus", type=int,
                        help=f"Bonus for a submitted MET target (default {DEFAULT_TARGET_BONUS})")
    parser.add_argument("--cost-per-attempt", type=int,
                        help=f"Penalty per attempt (default {DEFAULT_COST_PER_ATTEMPT})")
    parser.add_argument("--expected-sha256", help="Trusted identity of the input batch or training set")
    args = parser.parse_args()
    if args.verify and (args.output or args.target_bonus is not None or args.cost_per_attempt is not None):
        parser.error("Verification takes no export options")
    if args.export and not args.output:
        parser.error("--export requires --output")
    try:
        if args.verify:
            dataset = TrainingSet.from_json(args.verify.read_text(encoding="utf-8"),
                                            expected_sha256=args.expected_sha256)
        else:
            batch = Batch.from_json(args.export.read_text(encoding="utf-8"))
            if args.expected_sha256 is not None and args.expected_sha256 != batch.identity:
                parser.error("Unexpected batch identity")
            dataset = TrainingSet(
                batch,
                DEFAULT_TARGET_BONUS if args.target_bonus is None else args.target_bonus,
                DEFAULT_COST_PER_ATTEMPT if args.cost_per_attempt is None else args.cost_per_attempt,
            )
            with args.output.open("x", encoding="utf-8") as output:
                output.write(dataset.to_json() + "\n")
        count = sum(len(trace.steps) for trace in dataset.batch.traces)
        print(f"Verified {count} training decisions from {len(dataset.batch.traces)} episodes.")
        print(f"Batch: {dataset.batch.identity}")
        print(f"Training set: {dataset.identity}")
        print("Recorded local OS observations. No Arena evaluation or model training.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
