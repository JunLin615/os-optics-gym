"""Deterministic starting designs with family-level split assignments."""

from dataclasses import dataclass

from .project import FOCUS, family_by_name, lens_position, load_project
from .records import Record, Task, digest, integer, require, sha256

MIN_Z_MM = 95
MAX_Z_MM = 110


@dataclass(frozen=True)
class Variant(Record):
    schema = "gym.variant.v1"
    family: str
    seed: int
    split: str
    parent_project_sha256: str

    def __post_init__(self):
        family = family_by_name(self.family)
        require(integer(self.seed, minimum=0), "Invalid variant seed")
        require(type(self.split) is str and self.split == family.split, "Wrong family split")
        require(sha256(self.parent_project_sha256)
                and self.parent_project_sha256 == digest(load_project(family.name)),
                "Wrong parent Project")

    @classmethod
    def create(cls, family: str, seed: int):
        root = family_by_name(family)
        return cls(root.name, seed, root.split, digest(load_project(root.name)))

    @property
    def task_name(self):
        return f"{self.family}/rail-v1/{self.seed}"

    def project(self):
        """Cycle through a fixed permutation of all non-parent starting detents."""
        project = load_project(self.family)
        position = lens_position(project)
        options = [z for z in range(MIN_Z_MM, MAX_Z_MM + 1) if z != position[2]]
        options.sort(key=lambda z: digest(["rail-v1", self.parent_project_sha256, z]))
        position[2] = options[self.seed % len(options)]
        return project


def starting_state(variant: Variant | None) -> tuple[Task, dict]:
    if variant is None:
        name, project = FOCUS.name, load_project()
    else:
        require(type(variant) is Variant, "Expected a Gym variant")
        name, project = variant.task_name, variant.project()
    return Task(name, digest(project), MIN_Z_MM, MAX_Z_MM), project


def variant_for_task(task: Task) -> Variant | None:
    """Recover the derivation from a saved task, including the original G0 case."""
    require(type(task) is Task, "Expected a Gym task")
    variant = None
    if task.name != FOCUS.name:
        parts = task.name.split("/")
        require(len(parts) == 3 and parts[1] == "rail-v1" and parts[2].isdigit(),
                "Unknown task derivation")
        variant = Variant.create(parts[0], int(parts[2]))
    expected, _ = starting_state(variant)
    require(task == expected, "Task does not match its derived Project")
    return variant


def validate_split(*, training, evaluation):
    """Reject a misplaced family even if the other side of the split is empty."""
    parents = {}
    for expected, variants in (("train", training), ("evaluation", evaluation)):
        for variant in variants:
            require(type(variant) is Variant and family_by_name(variant.family).split == expected,
                    f"Family leakage into {expected}")
            assigned = parents.setdefault(variant.parent_project_sha256, expected)
            require(assigned == expected, "Shared parent Project across splits")
