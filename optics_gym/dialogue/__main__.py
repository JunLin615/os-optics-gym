"""Run or replay the training or validation curvature client on one native lesson."""

import argparse
from pathlib import Path

from ..checkpoint import read, save
from ..curriculum.tasks import LEVELS, Lesson
from ..imaging.baseline import peak
from ..records import digest
from . import replay
from .client import check_decisions, retrace
from .scripted import OPTIONS, choose, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--source", default="relay")
    parser.add_argument("--level", choices=LEVELS, default="focus")
    parser.add_argument("--seed", type=int, default=0)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path, help="New private dialogue file")
    output.add_argument("--replay", type=Path, help="Reissue calls from this private dialogue")
    args = parser.parse_args()
    try:
        spec = Lesson(args.source, args.level, args.seed)
        if args.replay:
            record = replay(read(args.replay), spec, args.split, **OPTIONS)
            check_decisions(record, choose)
        else:
            record = example(spec, args.split)
        trace = retrace(record)
        if args.save:
            save(args.save, record)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    conversation = record["conversation"]
    for tool in conversation["messages"][2::2]:
        response = tool["content"]
        result = response["result"]
        reading = (f' worst RMS (µm) {peak(result["evidence"])} met {result["meets"]}'
                   if response["ok"] and tool["name"] in ("measure", "submit") else "")
        print(tool["call_id"], tool["name"], response["observation"]["branch"],
              response["error"] or "ok", f'work {response["cost"]["work"]}{reading}')
    print("Remaining", conversation["state"]["remaining"])
    print("Retraced Project", trace["project_sha256"])
    print("Private conversation", digest(record))


if __name__ == "__main__":
    main()
