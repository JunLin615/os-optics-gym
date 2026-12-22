"""Project-bound observations from the pinned, local OS simulation."""

from dataclasses import dataclass
import hashlib
import json
import math

from .project import FAMILIES, FOCUS, family_by_name
from .records import Observation, Record, require, sha256, unique_fields
from .variants import variant_for_task


def _family(observation):
    variant = variant_for_task(observation.task)
    return FOCUS if variant is None else family_by_name(variant.family)


def load_recording(family):
    """Return detached, verified native metadata and samples for a registered family."""
    data = family.readings.read_bytes()
    require(hashlib.sha256(data).hexdigest() == family.recording_sha256, "Local OS recording changed")
    return json.loads(data, object_pairs_hook=unique_fields)


def _lookup(family, project_sha256):
    recording = load_recording(family)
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
        require(self.source == "local_os" and sha256(self.recording_sha256), "Unknown evidence source")
        family = next((f for f in FAMILIES if f.recording_sha256 == self.recording_sha256), None)
        require(family is not None, "Unknown recording")
        require(type(self.beam_radius_mm) is float and math.isfinite(self.beam_radius_mm)
                and type(self.assessment) is str, "Expected a local OS measurement")
        _, sample = _lookup(family, self.project_sha256)
        require(sample is not None and sample["beam_radius_mm"] == self.beam_radius_mm
                and sample["assessment"] == self.assessment, "Measurement disagrees with local OS recording")

    def check_observation(self, observation: Observation):
        require(type(observation) is Observation and self.project_sha256 == observation.project_sha256,
                "Evidence belongs to a different Project")
        if self.source == "local_os":
            family = _family(observation)
            require(self.recording_sha256 == family.recording_sha256, "Wrong recording for this family")
            recording, sample = _lookup(family, self.project_sha256)
            require(observation.lens_z_mm == sample["lens_z_mm"]
                    and observation.screen_z_mm == recording["screen_z_mm"]
                    and observation.max_beam_radius_mm == recording["max_beam_radius_mm"],
                    "Observation disagrees with measured setup")


def recorded(observation: Observation) -> Evidence:
    """Look up a native design by full content hash, without interpolation."""
    require(type(observation) is Observation, "Expected an observation")
    key = observation.project_sha256
    family = _family(observation)
    _, sample = _lookup(family, key)
    if sample is None:
        return Evidence(key, "unavailable", None, None, None)
    evidence = Evidence(key, "local_os", family.recording_sha256, sample["beam_radius_mm"], sample["assessment"])
    evidence.check_observation(observation)
    return evidence
