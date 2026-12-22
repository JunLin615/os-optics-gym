"""Strict, versioned Gym records. Project hashes here identify JSON content."""

from dataclasses import dataclass, fields
import hashlib
import json
import math
import re


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate field {key}")
        result[key] = value
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,127}", value)


def sha256(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value)


def integer(value, *, minimum=-(2**63)):
    return type(value) is int and minimum <= value < 2**63


class Record:
    """A closed JSON object. The caller chooses the expected record type."""

    def to_dict(self) -> dict:
        result = {"schema": self.schema}
        for field in fields(self):
            value = getattr(self, field.name)
            result[field.name] = value.to_dict() if isinstance(value, Record) else value
        return result

    @classmethod
    def from_dict(cls, obj):
        require(type(obj) is dict and all(type(key) is str for key in obj)
                and type(obj.get("schema")) is str and obj["schema"] == cls.schema,
                f"Expected {cls.schema}")
        names = {field.name for field in fields(cls)}
        require(obj.keys() == names | {"schema"}, f"Unexpected or missing fields in {cls.schema}")
        values = {name: obj[name] for name in names}
        for field in fields(cls):
            if isinstance(field.type, type) and issubclass(field.type, Record):
                values[field.name] = field.type.from_dict(values[field.name])
        return cls(**values)

    def to_json(self) -> str:
        return canonical(self.to_dict())

    @classmethod
    def from_json(cls, text: str):
        require(type(text) is str, "Expected JSON text")
        return cls.from_dict(json.loads(text, object_pairs_hook=unique_fields))

    @property
    def identity(self) -> str:
        return digest(self.to_dict())


@dataclass(frozen=True)
class Task(Record):
    schema = "gym.task.v1"
    name: str
    initial_project_sha256: str
    min_z_mm: int
    max_z_mm: int
    unit: str = "mm"

    def __post_init__(self):
        require(identifier(self.name), "Invalid task name")
        require(sha256(self.initial_project_sha256), "Invalid initial Project identity")
        require(integer(self.min_z_mm) and integer(self.max_z_mm)
                and self.min_z_mm < self.max_z_mm, "Invalid rail limits")
        require(type(self.unit) is str and self.unit == "mm", "Expected mm")


@dataclass(frozen=True)
class Run(Record):
    schema = "gym.run.v1"
    agent_version: str
    model_version: str | None
    tool_version: str
    seed: int
    reset_index: int

    def __post_init__(self):
        require(identifier(self.agent_version) and identifier(self.tool_version), "Invalid version")
        require(self.model_version is None or identifier(self.model_version), "Invalid model version")
        require(integer(self.seed, minimum=0), "Invalid seed")
        require(integer(self.reset_index, minimum=0), "Invalid reset index")


@dataclass(frozen=True)
class Observation(Record):
    schema = "gym.observation.v2"
    task: Task
    run: Run
    index: int
    remaining_attempts: int
    project_sha256: str
    lens_z_mm: int
    screen_z_mm: int
    max_beam_radius_mm: float
    kit_node: str | None

    def __post_init__(self):
        require(type(self.task) is Task and type(self.run) is Run, "Invalid context")
        require(integer(self.index, minimum=0), "Invalid decision index")
        require(integer(self.remaining_attempts, minimum=0)
                and integer(self.index + self.remaining_attempts, minimum=1), "Invalid attempt budget")
        require(sha256(self.project_sha256), "Invalid Project identity")
        if self.index == 0:
            require(self.project_sha256 == self.task.initial_project_sha256, "Wrong starting Project")
        require(integer(self.lens_z_mm) and self.task.min_z_mm <= self.lens_z_mm <= self.task.max_z_mm,
                "Lens outside rail")
        require(integer(self.screen_z_mm) and self.task.max_z_mm < self.screen_z_mm, "Invalid screen")
        radius = self.max_beam_radius_mm
        require(type(radius) is float and math.isfinite(radius) and radius > 0, "Invalid target radius")
        require(self.kit_node is None or identifier(self.kit_node), "Invalid Kit node")


@dataclass(frozen=True)
class Action(Record):
    schema = "gym.action.v1"
    kind: str
    expected_observation: str
    z_mm: int | None = None
    result_kit_node: str | None = None

    def __post_init__(self):
        require(sha256(self.expected_observation), "Invalid observation identity")
        require(type(self.kind) is str, "Expected a string action kind")
        if self.kind == "move_lens":
            require(integer(self.z_mm), "Lens position must be a signed 64-bit integer in mm")
            require(self.result_kit_node is None or identifier(self.result_kit_node), "Invalid Kit node")
        elif self.kind == "submit":
            require(self.z_mm is None and self.result_kit_node is None, "Submission cannot edit")
        else:
            raise ValueError("Unknown action")

    def check_parent(self, before: Observation):
        require(self.expected_observation == before.identity, "Stale action")


@dataclass(frozen=True)
class Transition(Record):
    schema = "gym.transition.v2"
    before: Observation
    action: Action
    observation: Observation
    accepted: bool
    diagnostic: str
    terminal_reason: str | None

    def __post_init__(self):
        before, after = self.before, self.observation
        require(type(before) is Observation and type(after) is Observation and type(self.action) is Action,
                "Invalid transition records")
        self.action.check_parent(before)
        require(after.index == before.index + 1 and after.task == before.task and after.run == before.run,
                "Discontinuous transition")
        require(after.remaining_attempts == before.remaining_attempts - 1, "Incorrect attempt charge")
        require((before.screen_z_mm, before.max_beam_radius_mm)
                == (after.screen_z_mm, after.max_beam_radius_mm), "Observation target changed")
        require(type(self.accepted) is bool, "Expected boolean acceptance")
        require(type(self.diagnostic) is str, "Expected a string diagnostic")
        require(self.terminal_reason is None or type(self.terminal_reason) is str, "Invalid terminal reason")
        if self.action.kind == "submit":
            expected = ("submitted", "submission") if self.accepted else (
                "project_write_failed", "unrecoverable_error"
            )
            require((self.diagnostic, self.terminal_reason) == expected, "Invalid submission")
        else:
            require(self.accepted == (before.task.min_z_mm <= self.action.z_mm <= before.task.max_z_mm),
                    "Outcome contradicts the rail limits")
            require(self.terminal_reason == ("exhaustion" if after.remaining_attempts == 0 else None) and
                    self.diagnostic == ("lens_position_set" if self.accepted else "outside_rail"),
                    "Invalid edit outcome")
        if self.accepted and self.action.kind == "move_lens":
            require(after.lens_z_mm == self.action.z_mm and after.kit_node == self.action.result_kit_node,
                    "Edit does not match result")
            require((before.lens_z_mm == after.lens_z_mm)
                    == (before.project_sha256 == after.project_sha256), "Inconsistent Project identity")
        else:
            require((before.project_sha256, before.lens_z_mm, before.kit_node)
                    == (after.project_sha256, after.lens_z_mm, after.kit_node), "Unexpected design change")
