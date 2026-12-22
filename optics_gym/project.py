"""Pinned native Project families for Gym's offline rail tasks."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@dataclass(frozen=True)
class Family:
    name: str
    split: str
    fixture: Path
    fixture_sha256: str
    recording_sha256: str

    @property
    def readings(self):
        return self.fixture.with_name("readings.json")


FOCUS = Family(
    "green-focus", "train", FIXTURES / "focus" / "project.json",
    "4c8b1ce7a5bc79d78a3001318ac7da7adf644278517b9c706935c747157f014c",
    "c9f1a19d69c934b1a3967faebafac8d07f53ff8a342eda8e435d02566191859b",
)
RELAY = Family(
    "red-relay", "evaluation", FIXTURES / "relay" / "project.json",
    "45bec01d5b0a5c3fe35c8d763c47ac7a1701d5647ff7d211163995b328133f56",
    "35b16304fc5d231b805feefdcd1860469f79428a246933267635fc36f05488b9",
)
FAMILIES = (FOCUS, RELAY)


def family_by_name(name: str) -> Family:
    for family in FAMILIES:
        if type(name) is str and name == family.name:
            return family
    raise ValueError("Unknown Project family")


def load_project(family_name: str = FOCUS.name) -> dict:
    family = family_by_name(family_name)
    data = family.fixture.read_bytes()
    if hashlib.sha256(data).hexdigest() != family.fixture_sha256:
        raise ValueError("Project does not match the pinned fixture")
    return json.loads(data)


def lens_position(project: dict) -> list:
    """Mutable XYZ coordinate, in mm. Locate by component identity."""
    lens, = (c for c in project["components"] if c["instance_id"] == "lens")
    return lens["nominal_pose"]["position_mm"]
