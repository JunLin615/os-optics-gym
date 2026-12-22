"""Save complete Gym episodes and replay them from the pinned native Project."""

from dataclasses import dataclass
import json

from .episode import Episode
from .records import Transition, canonical, digest, require, sha256, unique_fields
from .variants import variant_for_task


@dataclass(frozen=True)
class Trajectory:
    schema = "gym.trajectory.v1"
    steps: tuple[Transition, ...]

    def __post_init__(self):
        require(type(self.steps) is tuple and self.steps
                and all(type(step) is Transition for step in self.steps), "Expected a nonempty trajectory")
        require(self.steps[0].before.index == 0, "Missing initial decision")
        for previous, step in zip(self.steps, self.steps[1:]):
            require(previous.terminal_reason is None, "Decision after termination")
            require(previous.observation == step.before, "Discontinuous trajectory")
        require(self.steps[-1].terminal_reason is not None, "Incomplete trajectory")

    def _content(self):
        return {"schema": self.schema, "steps": [step.to_dict() for step in self.steps]}

    @property
    def identity(self) -> str:
        return digest(self._content())

    def to_dict(self) -> dict:
        content = self._content()
        return {**content, "sha256": digest(content)}

    def to_json(self) -> str:
        return canonical(self.to_dict())

    @classmethod
    def from_dict(cls, data):
        require(type(data) is dict and all(type(key) is str for key in data)
                and data.keys() == {"schema", "steps", "sha256"}
                and type(data["schema"]) is str and data["schema"] == cls.schema
                and type(data["steps"]) is list, "Invalid trajectory envelope")
        saved = cls(tuple(Transition.from_dict(step) for step in data["steps"]))
        require(sha256(data["sha256"]) and saved.identity == data["sha256"], "Trajectory checksum mismatch")
        return saved

    @classmethod
    def from_json(cls, text: str):
        require(type(text) is str, "Expected JSON text")
        return cls.from_dict(json.loads(text, object_pairs_hook=unique_fields))

    def replay(self, *, expected_sha256: str | None = None) -> Episode:
        """Verify every step without a model, Kit session or export side effects."""
        if expected_sha256 is not None:
            require(sha256(expected_sha256) and self.identity == expected_sha256,
                    "Unexpected trajectory identity")
        start = self.steps[0].before
        run = start.run
        env = Episode(
            variant=variant_for_task(start.task),
            attempt_limit=start.remaining_attempts, seed=run.seed, agent_version=run.agent_version,
            model_version=run.model_version, kit_node=start.kit_node, reset_index=run.reset_index,
        )
        require(env.observe() == start, "Starting observation does not match the native fixture and tool")
        for number, saved in enumerate(self.steps, start=1):
            # A past filesystem failure is an external input. Never recreate the write.
            actual = env._advance(saved.action, write_failed=saved.diagnostic == "project_write_failed")
            require(actual == saved, f"Replay mismatch at decision {number}")
        return env
