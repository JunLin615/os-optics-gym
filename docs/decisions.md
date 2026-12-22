# Offline decision records

A client can inspect an observation, serialize an action, and give it to an
episode. This example uses the [green focus task](../fixtures/focus/README.md).

```python
from optics_gym import Action, Episode, Transition

env = Episode(seed=37, agent_version="bench@2")
before = env.observe()
action = Action("move_lens", before.identity, z_mm=105)
result = env.step(Action.from_json(action.to_json()))
assert Transition.from_json(result.to_json()) == result
assert result.before.project_sha256 != result.observation.project_sha256
```

Each record has a versioned Gym schema and an exact field set. Use
`to_dict()` for detached JSON values and `to_json()` for deterministic text.
The decoder rejects missing, extra or duplicate keys and inconsistent types.
Use plain JSON strings and signed 64-bit integers. Indices and seeds must
also be nonnegative. Booleans do not count as integers.

| Record | Meaning |
| --- | --- |
| `gym.task.v1` | Task name, starting Project identity, inclusive rail limits and millimetre unit. |
| `gym.run.v1` | Agent and tool versions, optional model version, nonnegative 63-bit seed and reset index. |
| `gym.observation.v2` | Task, run, decision index, remaining attempts, Project identity, lens and screen coordinates, beam radius limit and optional Kit node. The radius limit is a target. |
| `gym.action.v1` | Exact expected observation identity, either `move_lens` with absolute integer `z_mm` or `submit`, and an optional external Kit node for a successful edit. |
| `gym.transition.v2` | Before and resulting observations, action, acceptance, diagnostic and optional terminal reason. |

Gym hashes the ASCII bytes of compact, key-sorted JSON using SHA-256, escaping
non-ASCII characters and disallowing non-finite numbers. The Project identity
covers the entire native document. It differs from the fixture file checksum
and the OS runtime's own hashes. An action binds the full observation. A
rejected move preserves the Project but advances the index. Reusing that
action or sending one after reset raises `ValueError` before a decision.

Kit references are optional labels provided by a client. A rejected edit
keeps its parent node. A successful edit without a supplied child leaves
the new node unknown. No Kit session, model call or account is needed.
Use public identifiers only. Keep credentials and private sessions out of
records. These local records do not establish official evaluation identity.

## Attempts and termination

`Episode(attempt_limit=4)` gives four attempts by default. Choose a positive
integer. The observation index counts attempts used. It always adds up
with `remaining_attempts` to the original limit. Each well-formed current
action costs one, including a rejected or no-op edit. Invalid requests
and stale actions cannot change the budget or Project.

- A final edit at zero remaining attempts ends in `exhaustion`. It still
  applies if valid.
- `submit()` ends in `submission` even on the last attempt. With
  `project_path` it must first save a new file. An OS write failure ends
  in `unrecoverable_error`, preserving the design and recording a stable
  diagnostic without paths. A failed write may leave a partial new file.
- Terminal episodes refuse further actions. Reset reloads the original
  Project and budget and increments the run's reset index.

Observation and transition v2 require the budget. The decoder rejects
pre-budget v1 records because their limits are unknown. The tool identifier
is now `gym-rail@2`.

## Replay

Save a complete episode before resetting. The history is an immutable
snapshot of the current run, including rejected attempts.

```python
from optics_gym import Episode, Trajectory

env = Episode(seed=37)
env.move_lens(120)
env.move_lens(105)
env.submit()
saved = Trajectory(env.history)
restored = Trajectory.from_json(saved.to_json()).replay(expected_sha256=saved.identity)
assert restored.project == env.project
assert restored.history == saved.steps
```

`gym.trajectory.v1` stores ordered `steps` and a `sha256` over the schema
and steps using the same canonical JSON rules. Loading checks the envelope,
checksum and continuity from decision zero through termination. Replay
reloads the pinned native Project with the recorded run and limit, then
applies each action and compares every transition, including Project hashes,
diagnostics and attempts. A recorded export failure is an external input.
Replay never writes the submitted file or proves the past filesystem error.

An embedded checksum detects accidental changes. A coherent rewrite can
produce a different valid episode, such as a rejected move to 121 mm in
place of 120 mm. Retain the original identity independently and supply it
as `--expected-sha256` or `expected_sha256` to detect that substitution.

## Measurements and feedback

Call `recorded(observation)` to inspect the local simulation at any step.
An agent can compare beam radii before committing to a design. Save the
evidence separately from a trajectory and reuse it across reward settings.

```python
from optics_gym import Episode, Evidence, Trajectory, recorded, training_feedback

env = Episode()
initial = recorded(env.observe())
env.move_lens(105)
env.submit()
trace = Trajectory(env.history)
raw = recorded(env.observe()).to_json()
reading = Evidence.from_json(raw)
reading.check_observation(env.observe())
assert reading.beam_radius_mm < initial.beam_radius_mm
assert training_feedback(trace, reading, target_bonus=20, cost_per_attempt=3).reward == 14
assert reading.to_json() == raw
```

`gym.evidence.v1` binds a measurement to the full Project and the
[recording](../fixtures/focus/README.md). The decoder accepts matching
`local_os` data or an explicit `unavailable` record. An unknown design
gets a null radius and assessment, without guessing from the lens position.
An altered source file or a fabricated measurement fails validation.
Official `arena_evidence` is always null. There is no official score.

`training_feedback` replays the trajectory and checks the final design
against the evidence. By default a submitted `MET` result earns 10 points
and each attempt costs one. Missing measurements leave the reward unknown
while preserving cost. Training weights are nonnegative integers. Feedback
references the evidence and trajectory by identity. It cannot write back to
either record or influence an official run.
