"""Gymnasium refinement of a native lens using charged Kit and Engine calls."""

from copy import deepcopy
from dataclasses import astuple, dataclass
from decimal import localcontext

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..checkpoint import prescription_context
from ..imaging.agent import Agent
from ..imaging.baseline import bend, first_curve
from ..imaging.tasks import Spec
from ..records import require

VERSION = "gym.refinement.v1"
SUBMIT = 0
PERCENT = (*range(80, 121, 2), 200)
DECISIONS = 4
CALLS, WORK = 2 + 2 * DECISIONS, 1 + 2 * DECISIONS


@dataclass(frozen=True)
class Weights:
    improvement: float = 1.0
    success: float = 1.0
    invalid: float = 0.25
    work: float = 0.01

    def __post_init__(self):
        require(all(type(v) in (float, int) and 0 <= v <= 100 for v in astuple(self)),
                "Expected finite training weights in [0, 100]")

    def terms(self, before, after, *, success, invalid, cost):
        return {"improvement": self.improvement * (after - before),
                "success": self.success * int(success),
                "invalid": -self.invalid * int(invalid),
                "work": -self.work * cost["work"]}


def _spots(reading, goals):
    """Bound both field values for the network. Keep exact µm and counts in info."""
    if not reading["available"]:
        return [0., 0., 0., 0., 0.]
    spots = {s["source"]: s for s in reading["evidence"]["spots"]}
    limit = goals["max_rms_um"]
    enough = all(len(s["rays_arrived"]) == 2 and s["rays_arrived"][-1] >= goals["min_fine_rays"]
                 for s in spots.values())
    return [1., float(enough), float(reading["meets"]),
            *(limit / (limit + spots[key]["rms_um"]) for key in ("axis", "edge"))]


def _quality(spots):
    return min(spots[3:]) if spots[1] else 0.


class Refinement(gym.Env):
    """One fixed, trusted G3 refinement task. Only observations go into a policy."""

    def __init__(self, task, *, weights=Weights()):
        require(type(task) is Spec and task.kind == "refine" and task.profile == "auto",
                "Expected an automatic refinement brief")
        require(type(weights) is Weights, "Invalid reward recipe")
        self._task = task
        self._weights = weights
        self._agent = None
        self.action_space = spaces.Discrete(len(PERCENT) + 1)
        self.observation_space = spaces.Dict({
            "lens": spaces.Box(-1., 1., shape=(7,), dtype=np.float32),
            "spots": spaces.Box(0., 1., shape=(5,), dtype=np.float32),
            "history": spaces.Box(-1., 1., shape=(self.action_space.n,), dtype=np.float32),
            "budget": spaces.Box(0., 1., shape=(2,), dtype=np.float32),
            "mask": spaces.MultiBinary(int(self.action_space.n)),
        })

    def close(self):
        if self._agent is not None:
            self._agent.close()
            self._agent = None

    def _call(self, tool, **kwargs):
        response = self._agent.call(tool, **kwargs)
        if not response["ok"] and response["error"] != "invalid_edit":
            raise RuntimeError(f"{tool} failed: {response['error']}")
        return response

    def reset(self, *, seed=None, options=None):
        require(options is None or options == {}, "Task and limits are fixed at construction")
        super().reset(seed=seed)
        self.close()
        try:
            with localcontext(prescription_context()):
                self._agent = Agent(self._task, calls=CALLS, work=WORK, policy=VERSION, seed=self._task.seed)
                brief = self._call("inspect")["result"]["brief"]
                self._brief = brief
                face = first_curve(brief["initial"])
                self._initial = self._current = 1 / float(face["radius_mm"])
                self._targets = [bend(face, p / 100) for p in PERCENT]
                self._goals, self._field = brief["goals"], brief["field"]
                self._history = np.full(self.action_space.n, -1., np.float32)
                self._reading = self._call("measure")["result"]
                self._history[0] = _quality(_spots(self._reading, self._goals))
                return self._observe(), self._info({"calls": CALLS, "work": WORK})
        except Exception:
            self.close()
            raise

    def _observe(self):
        obs = self._agent.observe()
        remaining = obs["remaining"]
        mask = [True, *(1 / 500 <= abs(t["value"]) <= 1 / 15 for t in self._targets)]
        if obs["terminal"]:
            mask = [False] * len(mask)
        field, goals = self._field, self._goals
        return {
            "lens": np.array([15 * self._initial, 15 * self._current, field["angle_deg"] / 5,
                              field["wavelength_nm"] / 1000, field["stop_radius_mm"] / 6,
                              goals["max_rms_um"] / 20, goals["min_fine_rays"] / 6400], np.float32),
            "spots": np.array(_spots(self._reading, goals), np.float32),
            "history": self._history.copy(),
            "budget": np.array([remaining["calls"] / CALLS, remaining["work"] / WORK], np.float32),
            "mask": np.array(mask, np.int8),
        }

    def _info(self, previous):
        state = self._agent.observe()
        remaining = state["remaining"]
        return {"reading": deepcopy(self._reading), "remaining": remaining,
                "cost": {k: previous[k] - remaining[k] for k in previous},
                "terminal": state["terminal"], "error": None, "valid_action": None, "reward_terms": {}}

    def step(self, action):
        if self._agent is None or self._agent.observe()["terminal"]:
            raise gym.error.ResetNeeded("Reset before taking another decision")
        require(type(action) is not bool and self.action_space.contains(action), "Unknown action")
        with localcontext(prescription_context()):
            return self._step(int(action))

    def _step(self, action):
        previous = self._agent.observe()["remaining"]
        before = _quality(_spots(self._reading, self._goals))
        error = None
        if action == SUBMIT:
            self._reading = self._call("submit")["result"]
        else:
            target = self._targets[action - 1]
            error = self._call("edit", action=target)["error"]
            if not error:
                self._current = target["value"]
            # A refusal retains the parent. Retrace it, with the same work charge.
            self._reading = self._call("measure")["result"]
        after = _quality(_spots(self._reading, self._goals))
        if action != SUBMIT:
            self._history[action] = 0. if error else after
        info = self._info(previous)
        info.update(error=error, valid_action=error is None,
                    control={"op": "submit"} if action == SUBMIT else deepcopy(target))
        terminated = info["terminal"] == "submission"
        truncated = info["terminal"] == "exhaustion"
        terms = self._weights.terms(before, after, success=terminated and self._reading["meets"],
                                    invalid=error is not None, cost=info["cost"])
        info["reward_terms"] = terms
        return self._observe(), float(sum(terms.values())), terminated, truncated, info

    def brief(self):
        """Detach the public native starting point for the experiment record."""
        require(self._agent is not None, "Environment closed")
        return deepcopy(self._brief)

    def transcript(self):
        """Return a detached, completed G4 session for the trusted harness."""
        require(self._agent is not None, "Environment closed")
        return self._agent.finish()
