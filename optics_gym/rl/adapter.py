"""CPU vector adapter for real optical training tasks."""

from stable_baselines3.common.vec_env import DummyVecEnv

from ..imaging.sources import SOURCES, check_partition
from ..imaging.tasks import Spec
from ..records import require
from .environment import Refinement, Weights


def training_batch(tasks, *, weights=Weights()):
    """Build independent local Kit trees. Each batch step runs in input order."""
    check_partition(SOURCES)
    require(type(tasks) in (list, tuple) and 1 <= len(tasks) <= 4
            and all(type(task) is Spec and task.parent.split == "train" for task in tasks),
            "Choose one to four training tasks")
    return DummyVecEnv([lambda task=task: Refinement(task, weights=weights) for task in tasks])
