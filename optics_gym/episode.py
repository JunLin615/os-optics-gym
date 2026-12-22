"""Position a focusing lens on a rail with one-millimetre detents."""

from copy import deepcopy
from dataclasses import dataclass

from .project import lens_position, load_project

MIN_Z_MM = 95
MAX_Z_MM = 110


@dataclass(frozen=True)
class Observation:
    lens_z_mm: int
    screen_z_mm: int
    max_beam_radius_mm: float


@dataclass(frozen=True)
class Step:
    observation: Observation
    accepted: bool
    diagnostic: str
    terminal_reason: str | None = None


class Episode:
    def __init__(self):
        self.reset()

    def reset(self) -> Observation:
        self._project = load_project()
        self._submitted = False
        return self.observe()

    @property
    def project(self) -> dict:
        """Return a detached native Project that a caller can inspect or save."""
        return deepcopy(self._project)

    def observe(self) -> Observation:
        return Observation(
            lens_position(self._project)[2],
            self._project["observations"][0]["pose"]["position_mm"][2],
            self._project["targets"][0]["maximum"],
        )

    def _require_active(self):
        if self._submitted:
            raise RuntimeError("Episode already submitted. Reset before acting again.")

    def move_lens(self, z_mm: int) -> Step:
        self._require_active()
        if type(z_mm) is not int:
            raise ValueError("Lens position must be an integer in mm")
        if not MIN_Z_MM <= z_mm <= MAX_Z_MM:
            return Step(self.observe(), False, "outside_rail")
        lens_position(self._project)[2] = z_mm
        return Step(self.observe(), True, "lens_position_set")

    def submit(self) -> Step:
        self._require_active()
        self._submitted = True
        return Step(self.observe(), True, "submitted", "submission")
