"""Bounded local Python and JSON calls over a private Kit design tree."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json

import os_optics_kit as kit
from os_optics_kit.workflow_common import WorkflowError

from ..records import canonical, digest, identifier, integer, require, unique_fields
from . import studies
from .design import optical_order
from .engine import measure
from .history import History
from .session import available
from .sources import ROOT, import_lens, search
from .tasks import generate, meets, task_edit

CALL = "gym.tool-call.v1"


class Refused(Exception):
    """A tool-level refusal with a stable machine-readable code."""

    def __init__(self, code, result=None):
        super().__init__(code)
        self.result = result


def expect(condition, code):
    if not condition:
        raise Refused(code)


def _bounded_depth(value, depth=0):
    if not isinstance(value, (list, dict)):
        return True
    children = value.values() if isinstance(value, dict) else value
    return depth < 16 and all(_bounded_depth(v, depth + 1) for v in children)


def request(observation, tool, **arguments):
    return {"schema": CALL, "cursor": observation["cursor"], "tool": tool, "args": arguments}


class Agent:
    """The caller owns the selection and limits. Policies receive observations and tool results."""

    def __init__(self, spec, *, calls=16, work=32, policy="python-v1", seed=0):
        require(integer(calls, minimum=1) and calls <= 64, "Expected 1–64 calls")
        require(integer(work, minimum=1) and work <= 256, "Expected 1–256 work units")
        require(identifier(policy) and integer(seed, minimum=0), "Invalid policy or seed")
        require(kit.__version__ == "0.9.0", "Use the pinned Kit wheel")
        task = generate(spec)
        require(task["status"] == "verified", "Unresolved task")
        self._brief = deepcopy(task["brief"])
        self._brief_id = digest(self._brief)
        self._remaining = {"calls": calls, "work": work}
        self._header = {
            "schema": "gym.tool-session.v1", "spec": asdict(spec), "split": task["split"],
            "policy": policy, "seed": seed, "brief_sha256": self._brief_id,
            "limits": dict(self._remaining), "kit_version": kit.__version__,
            "engine_build": task["witness"]["evidence"]["engine_build"],
            "pins_sha256": {name: sha256((ROOT / f"tools/{name}-requirements.txt").read_bytes()).hexdigest()
                            for name in ("native", "imaging", "agent")},
        }
        self._tree = History(self._brief["initial"])
        self._used_ids = set(optical_order(self._brief["initial"]))
        self._readings = {}
        self._steps = []
        self._terminal = None
        self._cursor = digest({"brief": self._brief_id, "limits": self._remaining,
                               "root": self._tree.current, "policy": policy, "seed": seed})
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._tree.close()
        self._closed = True

    def observe(self):
        return {"schema": "gym.tool-observation.v1", "cursor": self._cursor,
                "brief_sha256": self._brief_id, "branch": self._tree.active,
                "branches": dict(self._tree.branches), **self._tree.identity(self._tree.current),
                "remaining": dict(self._remaining), "terminal": self._terminal}

    def call(self, tool, **arguments):
        return self.dispatch(request(self.observe(), tool, **arguments))

    def dispatch_json(self, text):
        try:
            command = json.loads(text, object_pairs_hook=unique_fields)
        except (TypeError, ValueError, RecursionError):
            return canonical(self._error("invalid_json"))
        return canonical(self.dispatch(command))

    def _error(self, code):
        return {"schema": "gym.tool-response.v1", "ok": False, "error": code, "result": None,
                "cost": {"calls": 0, "work": 0}, "observation": self.observe()}

    def dispatch(self, command):
        """Reject malformed or stale envelopes before spending the current decision."""
        if self._closed or self._terminal:
            return self._error("closed")
        try:
            command = json.loads(canonical(command), object_pairs_hook=unique_fields)
        except (TypeError, ValueError, RecursionError):
            return self._error("invalid_json")
        if not _bounded_depth(command):
            return self._error("invalid_json")
        if (type(command) is not dict or command.keys() != {"schema", "cursor", "tool", "args"}
                or command["schema"] != CALL or type(command["tool"]) is not str
                or type(command["args"]) is not dict):
            return self._error("invalid_envelope")
        if command["cursor"] != self._cursor:
            return self._error("stale_parent")

        before = self.observe()
        self._remaining["calls"] -= 1
        result = error = None
        try:
            self._tree.verify()
            result = self._invoke(command["tool"], command["args"])
        except Refused as exc:
            error, result = str(exc), exc.result
        except (WorkflowError, OSError, ValueError):
            error = "tool_failure"
            self._terminal = "unrecoverable_error"
        if not self._terminal and not all(self._remaining.values()):
            self._terminal = "exhaustion"
        cost = {key: before["remaining"][key] - n for key, n in self._remaining.items()}
        self._cursor = digest({"command": command, "error": error, "cost": cost,
                               "branch": self._tree.active, "node": self._tree.current})
        response = {"schema": "gym.tool-response.v1", "ok": error is None, "error": error,
                    "result": result, "cost": cost, "observation": self.observe()}
        self._steps.append({"before": before, "command": command, "response": response})
        return deepcopy(response)

    def _spend(self, work):
        expect(work <= self._remaining["work"], "insufficient_work")
        self._remaining["work"] -= work

    def _invoke(self, tool, args):
        history = self._tree
        node = history.current
        if tool == "inspect":
            expect(not args, "invalid_args")
            return {"brief": deepcopy(self._brief), "project": history.project(),
                    "reading": self._readings.get(node)}
        if tool == "retrieve":
            expect(args.keys() <= {"focal_mm", "record_id"}, "invalid_args")
            try:
                if "record_id" not in args:
                    return search("train", focal_mm=args.get("focal_mm"))
                self._spend(1)
                data, provenance = import_lens("train", args["record_id"], focal_mm=args.get("focal_mm"))
            except ValueError:
                raise Refused("invalid_retrieval") from None
            return {"project": json.loads(data), "provenance": provenance,
                    "license": (ROOT / "LICENSE").read_text(encoding="utf-8")}
        if tool == "fork":
            expect(not args, "invalid_args")
            history.fork()
            return {"branch": history.active, "parent": node}
        if tool in ("switch", "compare"):
            expect(args.keys() == {"branch"}, "invalid_args")
            branch = args["branch"]
            expect(type(branch) is str and branch in history.branches, "unknown_branch")
            if tool == "switch":
                history.switch(branch)
                return history.identity(history.current)
            other = history.tip(branch)
            expect(node in self._readings and other in self._readings, "unmeasured")
            return {"current": self._readings[node], "other": self._readings[other]}
        if tool == "rollback":
            expect(args.keys() == {"kit_node"}, "invalid_args")
            expect(history.rollback(args["kit_node"]), "not_ancestor")
            return history.identity(history.current)
        if tool == "edit":
            expect(args.keys() == {"action"}, "invalid_args")
            self._spend(1)
            action = args["action"]
            if type(action) is dict and action.get("op") == "insert":
                name = action.get("element")
                expect(type(name) is str and name not in self._used_ids, "unavailable_id")
            try:
                changed = task_edit(self._brief, history.project(), action)
            except ValueError:
                raise Refused("invalid_edit") from None
            result = history.commit(changed)
            self._used_ids.update(optical_order(changed))
            return result
        if tool in ("optimize", "tolerance"):
            return self._study(tool, args)
        if tool in ("measure", "submit"):
            expect(not args, "invalid_args")
            self._spend(1)
            project = history.project()
            reading = self._record(project, measure(project))
            if tool == "submit":
                self._terminal = "submission"
            return reading
        raise Refused("unknown_tool")

    def _record(self, project, evidence):
        node = self._tree.current
        reading = {**self._tree.identity(node), "evidence": evidence,
                   "available": available(project, evidence),
                   "meets": meets(self._brief, project, evidence)}
        self._readings[node] = reading
        return reading

    def _study(self, tool, args):
        project = self._tree.project()
        try:
            study = studies.plan(tool, args, self._brief, project)
        except ValueError:
            raise Refused("invalid_args") from None
        ceiling = study["work_ceiling"]
        self._spend(ceiling)
        try:
            candidate, evidence = studies.run(study, self._brief, project)
            charged = sum(study["work"].values())
            require(0 < charged <= ceiling, "Invalid study work")
        except (WorkflowError, ValueError, ArithmeticError, OSError):
            # A partial or unreadable study cannot establish the actual work.
            study["charged_ceiling"] = True
            raise Refused("study_failed", {"study": study}) from None
        self._remaining["work"] += ceiling - charged
        if candidate is None:
            raise Refused("no_verified_candidate", {"study": study})
        result = {"study": study, "edit": None}
        if candidate != project:
            result["edit"] = self._tree.commit(candidate)
        result["reading"] = self._record(candidate, evidence)
        return result

    def finish(self):
        require(self._terminal is not None, "Session still open")
        return deepcopy({**self._header, "steps": self._steps, "terminal": self._terminal,
                         "submitted": self._tree.project() if self._terminal == "submission" else None})
