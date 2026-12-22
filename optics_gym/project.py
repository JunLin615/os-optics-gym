"""Edit the single movable component in Gym's original focus fixture."""

import hashlib
import json
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "focus" / "project.json"
FIXTURE_SHA256 = "4c8b1ce7a5bc79d78a3001318ac7da7adf644278517b9c706935c747157f014c"


def load_project() -> dict:
    data = FIXTURE.read_bytes()
    if hashlib.sha256(data).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Focus Project does not match the pinned fixture")
    return json.loads(data)


def lens_position(project: dict) -> list:
    """Mutable XYZ coordinate, in mm. Locate by component identity, not order."""
    lens, = (c for c in project["components"] if c["instance_id"] == "lens")
    return lens["nominal_pose"]["position_mm"]
