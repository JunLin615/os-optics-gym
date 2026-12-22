"""Compare bounded controllers or reproduce a private search study."""

import argparse
from pathlib import Path

from ..checkpoint import read, save
from ..curriculum.study import SEEDS
from ..records import digest
from .benchmark import study, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--seed", type=int, choices=SEEDS, default=0)
    panel.add_argument("--all", action="store_true", help="All four seeds in the chosen split")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path)
    output.add_argument("--verify", type=Path)
    args = parser.parse_args()
    seed = None if args.all else args.seed
    try:
        if args.verify:
            data = verify(read(args.verify), args.split, seed=seed)
        else:
            data = study(args.split, seed=seed)
        if args.save:
            save(args.save, data)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    for case in data["cases"]:
        spec = case["spec"]
        print(spec["source"], spec["level"], spec["seed"], case["status"])
        for name, run in case["runs"].items():
            trace, cost = run["outcome"], run["usage"]
            print(" ", name, "misses", trace["failed"], "worst µm", trace["worst_um"],
                  "calls", cost["calls"], "work", cost["work"])
    for family, rows in data["families"].items():
        for name, report in rows.items():
            print(family, name, report)
    print("Private search study", digest(data))


if __name__ == "__main__":
    main()
