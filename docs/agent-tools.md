# Optical design tools

Run Python 3.12 on Linux x86-64 from the repository root. The
[development requirements](../tools/agent-requirements.txt) add Kit 0.9.0
and its declared dependencies to the pinned G3 environment. Add
`--offline` after caching the wheels.

```sh
uv run --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python
```

## Compare two prescriptions

```python
from optics_gym.imaging.agent import Agent
from optics_gym.imaging.tasks import Spec

with Agent(Spec("ramsden", "refine", 0), calls=6, work=4) as agent:
    agent.call("measure")
    agent.call("fork")
    agent.call("edit", action={"op": "radius", "element": "L1",
                               "surface": "S2", "unit": "mm", "value": -35})
    agent.call("measure")
    comparison = agent.call("compare", branch="b0")["result"]
    print(comparison["other"]["meets"], comparison["current"]["meets"])
    agent.call("submit")
    session = agent.finish()
```

The original branch misses the goals. The new branch meets both field
limits. Submission uses the last call and work unit to retrace the native
Project. Exiting the context deletes the temporary Kit workspace. Keep
the private session record and [source notices](lens-sources.md) when
retaining a derived design.

## JSON interface

The harness selects a [task](imaging-tasks.md), policy label, seed and
limits. It creates a new verified task and keeps the specification and
witness private. Give the policy the current observation and a call
interface. Only the harness should access the Agent object or `finish()`.
This is an in-process separation for cooperating clients.

```python
import json
from optics_gym.imaging.agent import Agent, request
from optics_gym.imaging.tasks import Spec

with Agent(Spec("triplet", "repair", 1), calls=2) as agent:
    command = request(agent.observe(), "inspect")
    reply = json.loads(agent.dispatch_json(json.dumps(command)))
    print(reply["result"]["brief"]["goals"])
    stale = json.loads(agent.dispatch_json(json.dumps(command)))
    assert stale["error"] == "stale_parent"
    agent.call("submit")
```

Use `dispatch(command)` for the same protocol with Python JSON objects.
`call(tool, **args)` supplies the current cursor automatically. The exact
command fields are `schema` (`gym.tool-call.v1`), `cursor` (from the last
observation), `tool` and `args` (object). A `gym.tool-response.v1` has
`ok`, `error`, `result`, `cost` and the next `gym.tool-observation.v1`.
The latter identifies the public brief, current Kit node and Project,
branch tips, remaining budget, cursor and terminal reason. Each charged
call advances the cursor, including inspections and failed edits.
Commands may contain at most 16 nested objects or arrays, including the
envelope. Identical sessions share deterministic cursors. They check
decision order and do not authenticate clients.

| Tool | Arguments | Effect | Work units |
| --- | --- | --- | --- |
| inspect | none | Return a detached public brief, current Project and any current reading. | 0 |
| retrieve | optional `focal_mm` pair, optional `record_id` | Search training references, or open a selected native Project with provenance and MIT notice. Never replace the working design. | 0 for search, 1 for import |
| edit | `action` | Apply one [prescription edit](prescriptions.md) allowed by the brief. | 1 |
| measure | none | Request fresh OS imaging evidence with availability and goal flags. | 1 |
| fork | none | Start and enter the next branch at the current node. Names start at b0. | 0 |
| switch | `branch` | Select an existing branch tip. | 0 |
| compare | `branch` | Return current and other readings. Both tips must already be measured. | 0 |
| rollback | `kit_node` | Point only the active branch at an ancestor or its current node. | 0 |
| optimize | radius and bounds [below](#optimize-one-radius-and-test-the-margin) | Search a signed radius and remeasure a reproduced result. | ≤ evaluations + 3 |
| tolerance | radius, range, seed and samples [below](#optimize-one-radius-and-test-the-margin) | Test the current design with uncompensated perturbations. | ≤ 3 × samples + 2 |
| submit | none | Retrace, freeze the current Project and end the session. | 1 |

Kit commits have explicit parents. Gym stages a candidate on a private
Kit ref, checks the native object and parent, then moves the active tip
only if it still points to the expected parent. Kit also archives the
canonical edited JSON as a `gym-source` artifact. This preserves distinct
edits even when they normalize to the same OS object. Every charged call first
checks all branch tips and every retained node, parent link and artifact,
including previous versions kept after rollback. An inconsistent
workspace ends the session before the tool can use a stale design.

The same inserted element ID cannot be allocated twice in an episode, even on different branches. Rollback can restore the original
element. A fork shares its parent's recorded evidence until it changes
the design.

The default budget is 16 calls and 32 work units. The maxima are 64 and
256. Work units count logical optical operations. They exclude task
construction, bookkeeping, storage, retrieval of metadata and client
compute. Malformed JSON, an invalid envelope, a stale cursor and requests
after termination cost nothing and create no decision. A current request
costs one call. Invalid arguments can fail before optical work begins.
An invalid prescription attempt still uses one work unit. A refusal
such as `invalid_edit`, `unmeasured` or `not_ancestor` leaves the branch
unchanged. A storage failure ends the session with `unrecoverable_error`.
Running out of calls or work causes `exhaustion` unless submission already
ended the session. Submission and meeting a brief are distinct outcomes.

The private `gym.tool-session.v1` record retains the task selection,
versions, limits, policy and seed, ordered before states, commands,
responses, terminal reason and submitted Project. No tool runs Arena
or assigns a training reward.

## Optimize one radius and test the margin

```python
from optics_gym.imaging.agent import Agent
from optics_gym.imaging.tasks import Spec

face = {"element": "L1", "surface": "S2"}
with Agent(Spec("ramsden", "refine", 0), calls=4, work=25) as agent:
    agent.call("fork")
    search = agent.call("optimize", **face, lower_mm=-45, upper_mm=-20, evaluations=10)
    best = search["result"]["study"]["proxy"]["best"]
    print(best["candidate"]["R"], search["result"]["reading"]["meets"])
    test = agent.call("tolerance", **face, half_range_mm=0.08, samples=3, seed=24)
    study = test["result"]["study"]
    print(study["proxy"]["counts"]["by_outcome"]["PASS"], study["met"])
    agent.call("submit")
```

Expect about −34.80684 mm and `False`. The solver stops at its budget.
Its best verified candidate improves the worst field from 301.08 to
10.033 µm, just above the 10 µm limit. Kit's two 48-ray beam targets
both read below 0.001 mm. They provide a cheap search objective. The
[full-aperture trace](imaging-tasks.md) uses a different pupil and checks
convergence and ray arrivals. Only this trace establishes `reading.meets`.

All three perturbations pass the beam targets. Two meet the actual brief.
This is a small simulated sample, insufficient for a production yield
estimate. Compare branches using the same seed for paired offsets.

Both tools require a curved surface and a permitted radius edit. Use one
signed interval within −500 to −15 or 15 to 500 mm.

- `optimize` takes inclusive bounds containing the current radius, at
  least 0.000001 mm apart, and 1–16 evaluations. Kit uses single-worker
  trust-region reflective least squares on the two RMS radii scaled by
  0.01 mm. The start and forward differences count against the limit.
  Keep the best feasible candidate only after Kit reproduces it, Gym
  checks the geometry and the edited Project reproduces the saved Kit
  model under the same temporary targets. An unchanged result keeps its
  node. A verified candidate can still miss the brief.
- `tolerance` takes a uniform half-range of 0.000001–0.5 mm, 1–6
  independent draws and a nonnegative signed 64-bit seed. Kit runs its
  session evaluator with one worker and no compensators. Gym verifies the
  redraw, checks each geometry and remeasures the nominal and every
  buildable sample. The reported `met` count uses all requested draws as
  the denominator. Invalid geometry has null evidence. The tip stays put.

Each result includes a `gym.kit-study.v1` plan, input identity, temporary
overlay, settings, proxy results and work breakdown. The edited Project
never inherits the proxy targets or compute settings. An optimization
without a reproduced candidate returns `no_verified_candidate` with its
evidence. If the study fails before accounting completes, `study_failed`
charges the reservation and leaves the branch unchanged.

Before starting, reserve the upper bound below. A shortfall costs one
call and zero work. Return unused units once work is known.

| Tool | Reservation | Work charged |
| --- | --- | --- |
| optimize | evaluations + 3 | Kit trials including refused probes, Kit verification, candidate geometry check and aperture measurement. Solver cache hits cost zero. |
| tolerance | 3 × samples + 2 | One Kit run per nominal and sample, one geometry check per sample, one aperture measurement per valid geometry plus nominal. |

## Replay a design decision

Compare a local Kit search and a prescription transferred from OS Lens.
Run these commands from the repository root after caching the pinned
development wheels. Choose new output paths. Keep the session with the
native Project for provenance, MIT notices and attribution.

```sh
pinned_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python "$@"
}
pinned_python -m optics_gym.imaging.eyepiece --save decision.json
pinned_python -m optics_gym.imaging.eyepiece --replay decision.json --project final.json
pinned_python -m optics_gym.imaging.eyepiece --source huygens --seed 1
```

The policy receives only the call interface and tolerance seed.

1. It inspects the bench, searches the training partition for 25–26 mm
   eyepieces and imports both references. It measures b0. A direct trial
   of the shorter focal length design's unscaled −10.505305 mm rear
   radius on b1 fails the 15 mm magnitude limit. The call costs one
   work unit and leaves the parent available for recovery.
2. It searches L1 S2 on b1 with Kit. On a separate b2 from b0 it identifies
   the reference with the same curved face on L2. It scales the reference
   L1 rear radius by the ratio of current to reference L2 radii.
   This heuristic relies on these two bench adaptations sharing one
   radius scale across elements. It uses no hidden feasibility witness.
3. It tests both alternatives at the same three offsets. It prefers a
   nominal design meeting the brief, then more passing perturbations,
   then a smaller worst-field nominal RMS. Missing nominal radii rank last
   on that tie-break. The original b0 is a fallback with zero tested
   successes. Exact ties favor b1, b2, then b0. Submission retraces the
   selected Project for one additional work unit.

| Brief | Kit b1 worst RMS | Scaled b2 worst RMS | Of three draws, b1 vs b2 | Choice |
| --- | --- | --- | --- | --- |
| Ramsden seed 0 | 10.033 µm | 4.725 µm | 2 vs 3 | b2 at −35.014006 mm |
| Huygens seed 1 | 11.529 µm | 11.799 µm | 3 vs 3 | b1 at about −35.72553 mm |

Use task seeds 0, 1 and 2 for green, blue and red conditions.
`--sampling-seed` defaults to 24. Both runs above have a limit of 17
calls and 41 work units, including a possible final switch. These are
training examples. The script has access to the original training
sources, so its results do not measure transfer to new optical families.

The general Python function `optics_gym.imaging.transcript.replay(saved,
spec, **options)` takes a caller-selected task and the same trusted
configuration as `Agent`. It dispatches the recorded calls without a
policy, regenerates the Kit tree and remeasures the designs. It checks
the order, costs, validity, branch links, terminal reason, submitted
Project and complete evidence. Aperture RMS radii allow 0.00001 µm
absolute drift. Kit study identities and readings are exact on this
pinned runtime. A transient storage failure need not reproduce.

The example CLI also verifies that the script would choose those
commands given the regenerated responses. Pass the original session
digest to `--expected-sha256` to distinguish a specific record from
another internally consistent run. Keep the digest separately.
