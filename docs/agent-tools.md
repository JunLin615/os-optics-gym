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
