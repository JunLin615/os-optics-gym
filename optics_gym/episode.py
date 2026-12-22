"""Position a focusing lens on a rail with one-millimetre detents."""

from copy import deepcopy
from dataclasses import replace

from .project import lens_position, load_project
from .records import Action, Observation, Run, Task, Transition, digest

MIN_Z_MM = 95
MAX_Z_MM = 110
TOOL_VERSION = "gym-rail@1"


class Episode:
    def __init__(self, *, seed=0, agent_version="scripted@1", model_version=None, kit_node=None):
        self._next_run = Run(agent_version, model_version, TOOL_VERSION, seed, 0)
        self._initial_node = kit_node
        self.reset()

    def reset(self) -> Observation:
        project = load_project()
        project_id = digest(project)
        task = Task("green-focus", project_id, MIN_Z_MM, MAX_Z_MM)
        observation = Observation(
            task, self._next_run, 0, project_id, lens_position(project)[2],
            project["observations"][0]["pose"]["position_mm"][2],
            project["targets"][0]["maximum"], self._initial_node,
        )
        self._project = project
        self._observation = observation
        self._next_run = replace(self._next_run, reset_index=self._next_run.reset_index + 1)
        self._submitted = False
        return observation

    @property
    def project(self) -> dict:
        """Return a detached native Project that a caller can inspect or save."""
        return deepcopy(self._project)

    def observe(self) -> Observation:
        return self._observation

    def step(self, action: Action) -> Transition:
        if self._submitted:
            raise RuntimeError("Episode already submitted. Reset before acting again.")
        if type(action) is not Action:
            raise ValueError("Expected a Gym Action")
        before = self.observe()
        action.check_parent(before)
        project = self._project
        after = replace(before, index=before.index + 1)
        if action.kind == "submit":
            result = Transition(before, action, after, True, "submitted", "submission")
        elif not before.task.min_z_mm <= action.z_mm <= before.task.max_z_mm:
            result = Transition(before, action, after, False, "outside_rail", None)
        else:
            project = self.project
            lens_position(project)[2] = action.z_mm
            after = replace(after, project_sha256=digest(project), lens_z_mm=action.z_mm,
                            kit_node=action.result_kit_node)
            result = Transition(before, action, after, True, "lens_position_set", None)
        self._project = project
        self._observation = after
        self._submitted = result.terminal_reason is not None
        return result

    def move_lens(self, z_mm: int, *, result_kit_node=None) -> Transition:
        return self.step(Action("move_lens", self.observe().identity, z_mm, result_kit_node))

    def submit(self) -> Transition:
        return self.step(Action("submit", self.observe().identity))
