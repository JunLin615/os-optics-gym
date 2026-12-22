"""Optional training feedback. No OS simulation or Arena scoring runs here."""

from dataclasses import dataclass

from .evidence import Evidence
from .records import integer, require
from .trajectory import Trajectory

DEFAULT_TARGET_BONUS = 10
DEFAULT_COST_PER_ATTEMPT = 1


@dataclass(frozen=True)
class Feedback:
    trajectory_sha256: str
    evidence_sha256: str
    earned_bonus: int | None
    attempt_cost: int

    @property
    def reward(self) -> int | None:
        if self.earned_bonus is None:
            return None
        return self.earned_bonus - self.attempt_cost


def training_feedback(trajectory: Trajectory, evidence: Evidence, *,
                      target_bonus=DEFAULT_TARGET_BONUS, cost_per_attempt=DEFAULT_COST_PER_ATTEMPT) -> Feedback:
    require(type(trajectory) is Trajectory and type(evidence) is Evidence,
            "Expected a trajectory and recorded evidence")
    require(integer(target_bonus, minimum=0) and integer(cost_per_attempt, minimum=0),
            "Use nonnegative integer training weights")
    env = trajectory.replay()
    evidence.check_observation(env.observe())
    cost = len(trajectory.steps) * cost_per_attempt
    require(integer(cost, minimum=0), "Attempt cost out of range")
    bonus = None
    if evidence.assessment is not None:
        bonus = target_bonus if env.terminal_reason == "submission" and evidence.assessment == "MET" else 0
    return Feedback(trajectory.identity, evidence.identity, bonus, cost)
