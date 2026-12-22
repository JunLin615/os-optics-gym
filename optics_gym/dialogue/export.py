"""Export verified, causal decisions from a scripted training conversation."""

import argparse
from pathlib import Path

from ..checkpoint import read, save
from ..curriculum.tasks import LEVELS, Lesson
from ..records import canonical, digest, require
from .client import prefix
from .scripted import example

_MISSING = object()


def _pack(record):
    """Operate only on a freshly generated, trusted controller run."""
    session = record["session"]
    conversation = record["conversation"]
    messages = conversation["messages"]
    require(session["split"] == "train" and session["terminal"] == "submission"
            and messages[-1]["content"]["result"]["meets"], "Keep failed designs for analysis")
    decisions = []
    for i, reply in enumerate(messages[2::2]):
        if reply["content"]["ok"]:
            decisions.append({"context": prefix(conversation, i), "target": messages[2 * i + 1]})
    return {"schema": "gym.training-dialogue.v1", "split": "train", "policy": session["policy"],
            "source": session["source"], "brief_sha256": session["brief_sha256"],
            "record_sha256": digest(record), "decisions": decisions}


def export(spec, *, recorded=_MISSING):
    """Recreate the declared training run. Never take a split or policy from a log."""
    fresh = example(spec, "train")
    if recorded is not _MISSING:
        require(canonical(recorded) == canonical(fresh), "Unexpected source dialogue")
    return _pack(fresh)


def verify(data, spec):
    """Only the independently rebuilt decisions may enter training."""
    require(type(data) is dict and data.get("split") == "train", "Training data required")
    fresh = export(spec)
    require(canonical(data) == canonical(fresh), "Changed training data")
    return fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="relay")
    parser.add_argument("--level", choices=LEVELS, default="focus")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", type=Path, help="Check a private G9 script run before export")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--save", type=Path, help="Create a new training file")
    output.add_argument("--verify", type=Path, help="Verify a previously exported training file")
    args = parser.parse_args()
    try:
        spec = Lesson(args.source, args.level, args.seed)
        if args.verify:
            require(not args.record, "Use --record with --save")
            data = verify(read(args.verify), spec)
        else:
            data = export(spec, recorded=read(args.record) if args.record else _MISSING)
            save(args.save, data)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(len(data["decisions"]), "training decisions", digest(data))


if __name__ == "__main__":
    main()
