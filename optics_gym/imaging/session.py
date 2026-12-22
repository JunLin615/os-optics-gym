"""Record and replay a bounded native lens design session."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from ..records import canonical, digest, integer, require, unique_fields
from .design import edit, singlet
from .engine import check_measurement, measure


def available(project, result):
    """Require a converged aperture spot for every monochromatic beam."""
    expected = sorted((c["instance_id"], c["source_model"]["wavelength_nm"])
                      for c in project["components"] if c["optical_role"] == "source")
    actual = sorted((s["source"], s["wavelength_nm"]) for s in result["spots"])
    return bool(expected) and expected == actual and all(s["rms_um"] is not None for s in result["spots"])


class ImagingSession:
    """Start from a trusted Gym prescription. Each JSON request costs one attempt."""

    def __init__(self, attempts, *, initial=None):
        require(integer(attempts, minimum=1) and attempts <= 100, "Expected 1 to 100 attempts")
        self._project = singlet() if initial is None else deepcopy(initial)
        self._start = digest(self._project)
        self._limit = attempts
        self._retired = set()
        self._steps = []

    @property
    def project(self):
        return deepcopy(self._project)

    @property
    def terminal(self):
        return self._steps[-1]["terminal"] if self._steps else None

    def step(self, action):
        require(self.terminal is None, "Session ended")
        action = json.loads(canonical(action), object_pairs_hook=unique_fields)
        before = digest(self._project)
        remaining = self._limit - len(self._steps) - 1
        terminal = "exhaustion" if remaining == 0 else None
        evidence = None
        reason = None
        if action in ({"op": "measure"}, {"op": "submit"}):
            evidence = measure(self._project)
            outcome = "measured" if available(self._project, evidence) else "unavailable"
            if action["op"] == "submit":
                terminal = "submission"
        else:
            try:
                if isinstance(action, dict) and action.get("op") == "insert":
                    name = action.get("element")
                    require(type(name) is str and name not in self._retired, "Invalid or retired lens ID")
                self._project = edit(self._project, action)
            except ValueError as error:
                outcome, reason = "invalid_edit", str(error)
            else:
                if action["op"] == "remove":
                    self._retired.add(action["element"])
                outcome = "edited"
        step = {"before": before, "action": action, "outcome": outcome, "reason": reason,
                "after": digest(self._project), "evidence": evidence, "remaining": remaining,
                "terminal": terminal}
        self._steps.append(step)
        return deepcopy(step)

    def finish(self):
        require(self.terminal is not None, "Session still open")
        body = {"schema": "gym.prescription-session.v1", "initial_sha256": self._start,
                "attempts": self._limit, "steps": deepcopy(self._steps),
                "submitted": self.project if self.terminal == "submission" else None}
        return {"session": body, "sha256": digest(body)}


def replay(record, *, initial=None, expected_sha256=None):
    """Rerun every action and compare all fields, with spot tolerance only."""
    require(type(record) is dict and record.keys() == {"session", "sha256"}, "Invalid envelope")
    saved = deepcopy(record["session"])
    require(type(saved) is dict and digest(saved) == record["sha256"], "Session digest mismatch")
    require(expected_sha256 is None or expected_sha256 == record["sha256"], "Unexpected session")
    session = ImagingSession(saved.get("attempts"), initial=initial)
    require(saved.get("initial_sha256") == digest(session.project), "Wrong initial Project")
    require(type(saved.get("steps")) is list, "Missing steps")
    for step in saved["steps"]:
        require(type(step) is dict and "action" in step, "Missing action")
        fresh = session.step(step["action"])
        if fresh["evidence"] is not None:
            check_measurement(step.get("evidence"), fresh["evidence"])
            step["evidence"] = fresh["evidence"]
        require(canonical(step) == canonical(fresh), "Session step changed")
    require(canonical(saved) == canonical(session.finish()["session"]), "Session changed")
    return session


def example():
    """Replace the glass, add a meniscus and refocus on the original detector."""
    actions = [
        {"op": "measure"},
        {"op": "thickness", "element": "L1", "value": 0.5, "unit": "mm"},
        {"op": "glass", "element": "L1", "value": "FUSED-SILICA"},
        {"op": "insert", "element": "L2", "after": "L1", "gap_mm": 6,
         "thickness_mm": 3, "front_mm": 100, "back_mm": 150, "glass": "N-BK7"},
        {"op": "measure"},
        {"op": "radius", "element": "L1", "surface": "S1", "value": 45, "unit": "mm"},
        {"op": "submit"},
    ]
    session = ImagingSession(len(actions))
    for action in actions:
        session.step(action)
    return session.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="New file for the example session")
    mode.add_argument("--replay", type=Path, help="Verify a session from the original singlet")
    parser.add_argument("--expected-sha256", help="Trusted session digest for replay")
    parser.add_argument("--output", type=Path, help="New file for the submitted native Project")
    args = parser.parse_args()
    if args.expected_sha256 is not None and not args.replay:
        parser.error("Use --expected-sha256 with --replay")
    try:
        if args.replay:
            record = json.loads(args.replay.read_bytes(), object_pairs_hook=unique_fields)
            replay(record, expected_sha256=args.expected_sha256)
        else:
            record = example()
        body = record["session"]
        if args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                stream.write(canonical(record) + "\n")
        if args.output:
            require(body["submitted"] is not None, "No submitted Project")
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(body["submitted"], indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for step in body["steps"]:
        info = step["reason"] or ""
        if step["evidence"]:
            info = f'{[s["rms_um"] for s in step["evidence"]["spots"]]} um'
        print(step["remaining"], "left", step["action"], step["outcome"], info)
    print(body["steps"][-1]["terminal"], record["sha256"])


if __name__ == "__main__":
    main()
