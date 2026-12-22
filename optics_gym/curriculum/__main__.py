"""Measure the curvature baseline or run the training-only progression rule."""

import argparse
from pathlib import Path

from ..checkpoint import read, save
from ..records import canonical, digest
from .study import replay, study, summary, worst
from .tasks import LEVELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "validation"))
    parser.add_argument("--train-from", choices=LEVELS, help="Stop at the first repeat in training")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path, help="Write a new private record including witnesses")
    output.add_argument("--replay", type=Path, help="Rebuild the selected workload and check a private record")
    args = parser.parse_args()
    try:
        if args.replay:
            report = replay(read(args.replay), args.split, train_from=args.train_from)
        else:
            report = study(args.split, train_from=args.train_from)
        if args.save:
            save(args.save, report)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for section in report["sections"]:
        for case in section["cases"]:
            lesson, result = case["lesson"], case["result"]
            spec = lesson["spec"]
            label = f'{spec["level"]} {spec["source"]} seed {spec["seed"]}'
            if result is None:
                print(label, "unresolved")
            else:
                print(label, "worst RMS (µm)", worst(result), "met", result["met"], canonical(result["work"]))
        print(canonical(summary(section)))
        if section["progression"]:
            print(canonical(section["progression"]))
    print("Private study", digest(report))


if __name__ == "__main__":
    main()
