"""Scripted rail searches and deterministic offline batch replay."""

from dataclasses import dataclass
import json

from .episode import Episode
from .evidence import recorded
from .project import family_by_name
from .records import Record, canonical, digest, integer, require, sha256, unique_fields
from .trajectory import Trajectory
from .variants import Variant, variant_for_task

POLICY = "radius-search@1"


def _probe(observation, radii, best):
    """Bisect an unexplored interval next to the best measured detent."""
    task = observation.task
    left = max((z for z in radii if z < best), default=task.min_z_mm - 1)
    right = min((z for z in radii if z > best), default=task.max_z_mm + 1)
    options = []
    if best - left > 1:
        options.append((best - left, (left + best) // 2))
    if right - best > 1:
        options.append((right - best, (right + best + 1) // 2))
    if not options:
        return None
    # Seed the first direction and break later ties without shared RNG state.
    if len(options) == 2 and (len(radii) == 1 or options[0][0] == options[1][0]):
        key = digest([POLICY, observation.run.seed, observation.index])
        return options[int(key[-1], 16) % 2][1]
    return max(options)[1]


@dataclass(frozen=True)
class Rollout(Record):
    """One independent run request. The variant seed and policy seed are distinct."""

    schema = "gym.rollout.v1"
    variant: Variant
    seed: int
    attempt_limit: int

    def __post_init__(self):
        require(type(self.variant) is Variant, "Expected a registered variant")
        require(integer(self.seed, minimum=0), "Invalid policy seed")
        require(integer(self.attempt_limit, minimum=1), "Invalid rollout budget")

    def execute(self) -> Trajectory:
        env = Episode(variant=self.variant, seed=self.seed, agent_version=POLICY,
                      attempt_limit=self.attempt_limit)
        radii = {}
        while True:
            here = env.observe()
            reading = recorded(here)
            require(reading.beam_radius_mm is not None, "Search needs a recorded radius")
            radii[here.lens_z_mm] = reading.beam_radius_mm
            best = min(radii, key=radii.get)
            if reading.assessment == "MET" or here.remaining_attempts == 1:
                break
            # Reserve one attempt to return to the best design and one to submit.
            probe = _probe(here, radii, best) if here.remaining_attempts >= 3 else None
            if probe is None:
                if best != here.lens_z_mm:
                    env.move_lens(best)
                break
            env.move_lens(probe)
        env.submit()
        return Trajectory(env.history)

    @classmethod
    def from_trace(cls, trace: Trajectory):
        require(type(trace) is Trajectory, "Expected a trajectory")
        start = trace.steps[0].before
        require(start.run.agent_version == POLICY, "Unknown scripted policy")
        return cls(variant_for_task(start.task), start.run.seed, start.remaining_attempts)


@dataclass(frozen=True)
class Batch:
    schema = "gym.batch.v1"
    traces: tuple[Trajectory, ...]

    def __post_init__(self):
        require(type(self.traces) is tuple and self.traces, "Expected a nonempty batch")
        ids = [Rollout.from_trace(trace).identity for trace in self.traces]
        require(ids == sorted(set(ids)), "Duplicate or out-of-order rollout")

    def _content(self):
        episodes = []
        for trace in self.traces:
            request = Rollout.from_trace(trace)
            family = family_by_name(request.variant.family)
            episodes.append({
                "request": request.to_dict(),
                "recording_sha256": family.recording_sha256,
                "trajectory": trace.to_dict(),
            })
        return {"schema": self.schema, "episodes": episodes}

    @property
    def identity(self) -> str:
        return digest(self._content())

    def to_dict(self) -> dict:
        data = self._content()
        return {**data, "sha256": digest(data)}

    def to_json(self) -> str:
        return canonical(self.to_dict())

    @classmethod
    def from_json(cls, text: str):
        require(type(text) is str, "Expected batch JSON text")
        data = json.loads(text, object_pairs_hook=unique_fields)
        require(type(data) is dict and data.get("schema") == cls.schema
                and type(data.get("episodes")) is list, "Invalid batch envelope")
        traces = []
        for entry in data["episodes"]:
            require(type(entry) is dict, "Invalid batch entry")
            traces.append(Trajectory.from_dict(entry.get("trajectory")))
        batch = cls(tuple(traces))
        # Re-derive the complete requests, recording pins and checksum from the traces.
        require(canonical(data) == batch.to_json(), "Inconsistent batch or checksum")
        return batch

    def replay(self, *, expected_sha256: str | None = None) -> tuple[Episode, ...]:
        if expected_sha256 is not None:
            require(sha256(expected_sha256) and self.identity == expected_sha256, "Unexpected batch identity")
        episodes = []
        for trace in self.traces:
            episode = trace.replay()
            require(Rollout.from_trace(trace).execute() == trace, "Scripted policy did not reproduce trajectory")
            episodes.append(episode)
        return tuple(episodes)


def run_batch(requests) -> Batch:
    """Execute in the supplied order. Sort completed trajectories by request identity."""
    finished = {}
    for request in requests:
        require(type(request) is Rollout, "Expected a rollout request")
        key = request.identity
        require(key not in finished, "Duplicate rollout")
        finished[key] = request.execute()
    return Batch(tuple(finished[key] for key in sorted(finished)))
