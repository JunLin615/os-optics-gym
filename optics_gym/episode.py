"""Position a focusing lens on a rail with one-millimetre detents."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from .project import lens_position, load_project
from .records import Action, Observation, Run, Task, Transition, digest, integer

MIN_Z_MM = 95
MAX_Z_MM = 110
TOOL_VERSION = "gym-rail@2"


class Episode:
    def __init__(self, *, attempt_limit=4, seed=0, agent_version="scripted@1",
                 model_version=None, kit_node=None):
        if not integer(attempt_limit, minimum=1):
            raise ValueError("Expected a positive integer attempt limit")
        self._limit = attempt_limit
        self._next_run = Run(agent_version, model_version, TOOL_VERSION, seed, 0)
        self._initial_node = kit_node
        self.reset()

    def reset(self) -> Observation:
        project = load_project()
        project_id = digest(project)
        task = Task("green-focus", project_id, MIN_Z_MM, MAX_Z_MM)
        observation = Observation(
            task, self._next_run, 0, self._limit, project_id, lens_position(project)[2],
            project["observations"][0]["pose"]["position_mm"][2],
            project["targets"][0]["maximum"], self._initial_node,
        )
        self._project = project
        self._observation = observation
        self._next_run = replace(self._next_run, reset_index=self._next_run.reset_index + 1)
        self._terminal_reason = None
        return observation

    @property
    def project(self) -> dict:
        """Return a detached native Project that a caller can inspect or save."""
        return deepcopy(self._project)

    def observe(self) -> Observation:
        return self._observation

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    def step(self, action: Action, *, project_path: Path | None = None) -> Transition:
        if self._terminal_reason is not None:
            raise RuntimeError("Episode already ended. Reset before acting again.")
        if type(action) is not Action:
            raise ValueError("Expected a Gym Action")
        if project_path is not None and action.kind != "submit":
            raise ValueError("Only submission can export a Project")
        before = self.observe()
        action.check_parent(before)
        project = self._project
        after = replace(before, index=before.index + 1, remaining_attempts=before.remaining_attempts - 1)
        reason = "exhaustion" if after.remaining_attempts == 0 else None
        if action.kind == "submit":
            try:
                if project_path is not None:
                    with Path(project_path).open("x", encoding="utf-8") as output:
                        json.dump(project, output, indent=2, allow_nan=False)
                        output.write("\n")
            except OSError:
                # Persist a stable diagnostic without a machine-specific path or exception.
                result = Transition(before, action, after, False, "project_write_failed", "unrecoverable_error")
            else:
                result = Transition(before, action, after, True, "submitted", "submission")
        elif not before.task.min_z_mm <= action.z_mm <= before.task.max_z_mm:
            result = Transition(before, action, after, False, "outside_rail", reason)
        else:
            project = self.project
            lens_position(project)[2] = action.z_mm
            after = replace(after, project_sha256=digest(project), lens_z_mm=action.z_mm,
                            kit_node=action.result_kit_node)
            result = Transition(before, action, after, True, "lens_position_set", reason)
        self._project = project
        self._observation = after
        self._terminal_reason = result.terminal_reason
        return result

    def move_lens(self, z_mm: int, *, result_kit_node=None) -> Transition:
        return self.step(Action("move_lens", self.observe().identity, z_mm, result_kit_node))

    def submit(self, *, project_path: Path | None = None) -> Transition:
        return self.step(Action("submit", self.observe().identity), project_path=project_path)
