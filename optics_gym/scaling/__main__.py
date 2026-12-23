"""Collect complete groups, update once per group and resume interrupted work."""

import argparse
from pathlib import Path

from ..records import canonical
from . import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="trusted tiny supervised experiment")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", choices=(1, 2), type=int, default=1)
    parser.add_argument("--stop-after", type=int, help="limit newly admitted attempts")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    status = run(args.experiment, args.output, workers=args.workers,
                 resume=args.resume, stop_after=args.stop_after)
    print(canonical(status))


if __name__ == "__main__":
    main()
