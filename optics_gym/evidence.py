"""Project-bound observations from the pinned, local OS simulation."""

from dataclasses import dataclass
import hashlib
import json
import math

from .project import FIXTURE
from .records import Observation, Record, require, sha256, unique_fields

READINGS = FIXTURE.with_name("readings.json")
READINGS_SHA256 = "c9f1a19d69c934b1a3967faebafac8d07f53ff8a342eda8e435d02566191859b"


def _lookup(project_sha256):
    data = READINGS.read_bytes()
    require(hashlib.sha256(data).hexdigest() == READINGS_SHA256, "Local OS recording changed")
    recording = json.loads(data, object_pairs_hook=unique_fields)
    for sample in recording["samples"]:
        if sample["project_sha256"] == project_sha256:
            return recording, sample
    return recording, None


@dataclass(frozen=True)
class Evidence(Record):
    schema = "gym.evidence.v1"
    project_sha256: str
    source: str
    recording_sha256: str | None
    beam_radius_mm: float | None
    assessment: str | None
    arena_evidence: None = None

    def __post_init__(self):
        require(sha256(self.project_sha256), "Invalid measured Project")
        require(self.arena_evidence is None, "Official Arena evidence is unavailable")
        require(type(self.source) is str, "Invalid evidence source")
        if self.source == "unavailable":
            require(self.recording_sha256 is None and self.beam_radius_mm is None
                    and self.assessment is None, "Unavailable measurements must be null")
            return
        require(self.source == "local_os" and sha256(self.recording_sha256)
                and self.recording_sha256 == READINGS_SHA256, "Unknown evidence source")
        require(type(self.beam_radius_mm) is float and math.isfinite(self.beam_radius_mm)
                and type(self.assessment) is str, "Expected a local OS measurement")
        _, sample = _lookup(self.project_sha256)
        require(sample is not None and sample["beam_radius_mm"] == self.beam_radius_mm
                and sample["assessment"] == self.assessment, "Measurement disagrees with local OS recording")

    def check_observation(self, observation: Observation):
        require(type(observation) is Observation and self.project_sha256 == observation.project_sha256,
                "Evidence belongs to a different Project")
        if self.source == "local_os":
            recording, sample = _lookup(self.project_sha256)
            require(observation.lens_z_mm == sample["lens_z_mm"]
                    and observation.screen_z_mm == recording["screen_z_mm"]
                    and observation.max_beam_radius_mm == recording["max_beam_radius_mm"],
                    "Observation disagrees with measured setup")


def recorded(observation: Observation) -> Evidence:
    """Look up a native design by full content hash, without interpolation."""
    require(type(observation) is Observation, "Expected an observation")
    key = observation.project_sha256
    _, sample = _lookup(key)
    if sample is None:
        return Evidence(key, "unavailable", None, None, None)
    evidence = Evidence(key, "local_os", READINGS_SHA256, sample["beam_radius_mm"], sample["assessment"])
    evidence.check_observation(observation)
    return evidence
