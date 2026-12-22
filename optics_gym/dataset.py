"""Verified training-only exports of scripted Gym trajectories."""

from dataclasses import dataclass, field
import hashlib
import json

from .evidence import Evidence, load_recording, recorded
from .feedback import DEFAULT_COST_PER_ATTEMPT, DEFAULT_TARGET_BONUS, training_feedback
from .project import family_by_name
from .records import Action, Observation, canonical, digest, require, sha256, unique_fields
from .rollouts import Batch, Rollout
from .variants import validate_split

NOTICE_SHA256 = "87587789531d9669ede4f33898a2286f18157eb120d95e445d472e3ed5c76d1a"


@dataclass(frozen=True)
class Example:
    """Only the measurement history through this decision belongs in the policy input."""

    history: tuple[tuple[Observation, Evidence], ...]
    target: Action
    episode_reward: int | None
    trajectory_sha256: str


def _sources(variants):
    sources, samples = {}, {}
    for name in sorted({v.family for v in variants}):
        family = family_by_name(name)
        notice = family.fixture.with_name("LICENSE").read_bytes()
        require(hashlib.sha256(notice).hexdigest() == NOTICE_SHA256, "Unexpected design notice")
        recording = load_recording(family)
        for sample in recording.pop("samples"):
            samples[sample["project_sha256"]] = sample
        sources[family.recording_sha256] = {
            "family": name,
            "metadata": recording,
            "notice": notice.decode("utf-8"),
        }
    return sources, samples


@dataclass(frozen=True)
class TrainingSet:
    schema = "gym.training.v1"
    batch: Batch
    target_bonus: int = DEFAULT_TARGET_BONUS
    cost_per_attempt: int = DEFAULT_COST_PER_ATTEMPT
    identity: str = field(init=False)
    _text: str = field(init=False, repr=False)

    def __post_init__(self):
        require(type(self.batch) is Batch, "Expected a Gym batch")
        variants = [Rollout.from_trace(trace).variant for trace in self.batch.traces]
        validate_split(training=variants, evaluation=())
        # Regenerating the policy also excludes private client and Kit session metadata.
        self.batch.replay()
        sources, samples = _sources(variants)
        measurements, outcomes = {}, {}
        for trace in self.batch.traces:
            # Every verified rollout ends in a submission with the same final Project.
            for step in trace.steps:
                observation = step.before
                project = observation.project_sha256
                if project not in measurements:
                    evidence = recorded(observation)
                    require(evidence.source == "local_os", "Missing training observation")
                    sample = samples[project]
                    measurements[project] = {
                        "evidence": evidence.to_dict(),
                        "os_project_hash": sample["os_project_hash"],
                        "engine_input_hash": sample["engine_input_hash"],
                    }
            final = recorded(trace.steps[-1].observation)
            feedback = training_feedback(trace, final, target_bonus=self.target_bonus,
                                         cost_per_attempt=self.cost_per_attempt)
            outcomes[trace.identity] = {
                "final_evidence_sha256": feedback.evidence_sha256,
                "earned_bonus": feedback.earned_bonus,
                "attempt_cost": feedback.attempt_cost,
                "reward": feedback.reward,
            }
        content = {
            "schema": self.schema,
            "batch": self.batch.to_dict(),
            "recordings": sources,
            "measurements": measurements,
            "training": {
                "rule": "submitted-target@1",
                "target_bonus": self.target_bonus,
                "cost_per_attempt": self.cost_per_attempt,
                "outcomes": outcomes,
            },
        }
        identity = digest(content)
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "_text", canonical({**content, "sha256": identity}))

    def to_json(self) -> str:
        return self._text

    @classmethod
    def from_json(cls, text: str, *, expected_sha256: str | None = None):
        require(type(text) is str, "Expected training JSON text")
        data = json.loads(text, object_pairs_hook=unique_fields)
        require(type(data) is dict and data.get("schema") == cls.schema
                and type(data.get("training")) is dict, "Invalid training envelope")
        if expected_sha256 is not None:
            require(sha256(expected_sha256) and expected_sha256 == data.get("sha256"),
                    "Unexpected training set identity")
        settings = data["training"]
        batch = Batch.from_json(canonical(data.get("batch")))
        rebuilt = cls(batch, settings.get("target_bonus"), settings.get("cost_per_attempt"))
        require(rebuilt.to_json() == canonical(data), "Training data disagrees with verified replay")
        return rebuilt

    def examples(self):
        """Yield one supervised decision at a time, without later states in the input."""
        data = json.loads(self._text)
        by_project = {key: Evidence.from_dict(row["evidence"])
                      for key, row in data["measurements"].items()}
        for trace in self.batch.traces:
            key = trace.identity
            reward = data["training"]["outcomes"][key]["reward"]
            history = []
            for step in trace.steps:
                history.append((step.before, by_project[step.before.project_sha256]))
                yield Example(tuple(history), step.action, reward, key)
