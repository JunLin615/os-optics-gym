"""Compare all five fixed policies, or replay and verify an existing final panel."""

import argparse
from pathlib import Path

from ..records import canonical, digest
from .runner import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "replay"))
    parser.add_argument("experiment", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    result = evaluate(args.experiment, args.training, args.output,
                      workers=args.workers, replay=args.mode == "replay")
    print("comparison", digest(result))
    print("admission", canonical(result["admission"]))
    for name, section in result["summary"]["families"].items():
        print(name, "briefs", section["briefs"], "attempts per policy", section["streams"])
    for name, row in result["summary"]["all"]["policies"].items():
        print(name, canonical(row))
    for pair in result["summary"]["all"]["paired"]:
        print("paired", canonical(pair))


if __name__ == "__main__":
    main()
