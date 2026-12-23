"""Training-only groups of independent native design attempts from one frozen policy."""

from dataclasses import asdict, dataclass

import torch

from ..curriculum.families import select
from ..curriculum.tasks import Lesson
from ..dialogue.client import retrace
from ..hybrid import LIMITS
from ..language import policy, rollout
from ..language.decode import Decoder
from ..records import canonical, digest, integer, require, sha256


@dataclass(frozen=True)
class Plan:
    lesson: Lesson
    sampler: int
    size: int

    def __post_init__(self):
        require(type(self.lesson) is Lesson and integer(self.sampler, minimum=0)
                and integer(self.size, minimum=2) and self.size <= 8, "Invalid optical group")
        select(self.lesson.source, "train")
        require(len(set(self.streams)) == self.size, "Repeated sampling stream")

    @property
    def streams(self):
        """Use separate CPU generator seeds, independent of execution order and group size."""
        key = {"lesson": asdict(self.lesson), "sampler": self.sampler}
        return tuple(int(digest(key | {"slot": i})[:8], 16) for i in range(self.size))


def frozen(directory, expected):
    # Keep checkpoint loading independent of any caller's CPU random stream.
    with torch.random.fork_rng(devices=[]):
        policy.cpu(0)
        decoder = Decoder.load(directory, expected)
    decoder.model.requires_grad_(False)
    return decoder


def member(decoder, plan, index):
    """Create a new Project, Kit tree, budget and random stream even when retrying a slot."""
    require(type(plan) is Plan and integer(index, minimum=0) and index < plan.size,
            "Invalid group slot")
    require(not decoder.model.training and not any(p.requires_grad for p in decoder.model.parameters()),
            "Freeze the sampling policy")
    return rollout.episode(decoder, plan.lesson, "train", plan.streams[index])


def assemble(plan, expected, attempts):
    """Check custody and completeness. Use verify for independent regeneration."""
    require(type(plan) is Plan and sha256(expected) and type(attempts) is list
            and len(attempts) == plan.size, "Incomplete group")
    briefs = set()
    for seed, item in zip(plan.streams, attempts, strict=True):
        record = item["record"]
        session = record["session"]
        opts = rollout.options(expected, seed)
        require(item["policy"] == expected and session["policy"] == opts["policy"]
                and session["seed"] == seed and session["spec"] == asdict(plan.lesson)
                and session["split"] == "train" and session["limits"] == {
                    "calls": opts["calls"], "work": opts["work"]}
                and digest(record) == item["record_sha256"], "Wrong rollout or changed evidence")
        briefs.add(session["brief_sha256"])
    require(len(briefs) == 1, "Unequal starting briefs")
    return {"schema": "gym.optical-group.v1", "plan": asdict(plan), "policy": expected,
            "limits": dict(LIMITS), "attempts": attempts}


def sample(plan, directory, expected):
    """Load once from a trusted manifest identity. Each slot gets a complete conversation."""
    require(type(plan) is Plan, "Expected a training group")
    decoder = frozen(directory, expected)
    return assemble(plan, expected, [member(decoder, plan, i) for i in range(plan.size)])


def _regenerate(decoder, plan, index):
    """Replay from trusted inputs without seeing the sampled record."""
    actual = member(decoder, plan, index)
    if actual["record"]["session"]["terminal"] == "submission":
        retrace(actual["record"])
    return actual


def _match(saved, plan, expected, fresh):
    """Check the entire regenerated group, including order, tokens and debits."""
    result = assemble(plan, expected, fresh)
    for prior, actual in zip(saved["attempts"], fresh, strict=True):
        require(canonical(prior) == canonical(actual), "Regenerated attempt changed")
    require(canonical(saved) == canonical(result), "Training group changed")
    return result


def verify(saved, plan, directory, expected):
    """Reconstruct from trusted inputs and return only fresh records for learning."""
    require(type(saved) is dict and type(plan) is Plan and saved.get("policy") == expected
            and saved.get("plan") == asdict(plan), "Wrong training group")
    assemble(plan, expected, saved.get("attempts"))
    decoder = frozen(directory, expected)
    fresh = [_regenerate(decoder, plan, i) for i in range(plan.size)]
    return _match(saved, plan, expected, fresh)
