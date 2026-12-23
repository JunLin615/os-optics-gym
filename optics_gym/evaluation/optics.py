"""Reissue a recorded G13 optical conversation with Engine and Kit alone."""

import argparse
from decimal import localcontext
from pathlib import Path

from .. import dialogue
from ..checkpoint import prescription_context, read
from ..curriculum import families
from ..curriculum.tasks import Lesson
from ..dialogue.client import retrace
from ..hybrid import LIMITS
from ..records import digest, require

# This receipt binds the already verified run. Only archived actions can
# be reissued here. New runs require the full frozen-checkpoint preflight.
COMPARISON = "25f3b631aa880f22aaf3e9a74e438d62e74b78180adb6fc73e6298c145dfee13"


def replay(path, policy):
    """Replay the optical decisions of a specific, previously verified attempt."""
    path = Path(path)
    report = read(path.parent / "comparison.json")
    require(digest(report) == COMPARISON, "Expected the published G13 comparison identity")
    case = read(path)
    identity = digest(case)
    row = next((r for r in report["cases"] if r["case_sha256"] == identity), None)
    require(row and policy in row["runs"], "Unrecognized stream or policy")
    spec = Lesson(**row["spec"])
    record = case["runs"][policy]["record"]
    expected = row["runs"][policy]["record_sha256"]
    token = families._final_source.set(spec.source)
    try:
        with localcontext(prescription_context()):
            fresh = dialogue.replay(record, spec, row["split"], expected_sha256=expected,
                                    policy=record["session"]["policy"], seed=row["seed"], **LIMITS)
            if fresh["session"]["terminal"] == "submission":
                retrace(fresh)
            return fresh
    finally:
        families._final_source.reset(token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream", type=Path)
    parser.add_argument("policy")
    args = parser.parse_args()
    record = replay(args.stream, args.policy)
    for tool in record["conversation"]["messages"][2::2]:
        reply = tool["content"]
        result = reply["result"]
        if tool["name"] == "optimize" and reply["ok"]:
            result = result["reading"]
        fields = [tool["call_id"], tool["name"], reply["error"] or "ok",
                  "work", reply["cost"]["work"]]
        if result and "evidence" in result:
            fields.extend(["RMS (µm)", [s["rms_um"] for s in result["evidence"]["spots"]],
                           "meets", result["meets"]])
        print(*fields)
    print(record["session"]["terminal"], record["conversation"]["state"]["project_sha256"])


if __name__ == "__main__":
    main()
