# Control a lens with an RL policy

Use `gym.refinement.v1` to change the first curved L1 surface on
a [native imaging task](imaging-tasks.md). One decision either
submits the current design or edits its signed curvature and measures
both fields at the fixed detector. The [Kit tools](agent-tools.md)
hold the native Projects, verify solids and make the Engine calls.
The environment uses local development briefs and geometric RMS spot
radii. It has no official score.

## Run a refinement

Use Linux x86-64, Python 3.12 and the optional [CPU wheels](../tools/rl-requirements.txt).
Run the first command once with public wheel access. It includes the
previously pinned OS tools. Later commands work offline.

```sh
uv run --no-build --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python -c "import stable_baselines3"
```

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
rl_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python "$@"
}
rl_python - <<'PY'
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.tasks import Spec
from optics_gym.rl.environment import PERCENT, SUBMIT, Refinement

with Refinement(Spec("ramsden", "refine", 0)) as env:
    obs, info = env.reset(seed=7)
    print("Start", peak(info["reading"]["evidence"]), info["cost"])
    for action in (1 + PERCENT.index(200), 1 + PERCENT.index(82), SUBMIT):
        obs, reward, terminated, truncated, info = env.step(action)
        print(info["error"], peak(info["reading"]["evidence"]),
              info["remaining"], round(reward, 4))
    assert terminated and not truncated and info["reading"]["meets"]
    print("Submitted", info["reading"]["project_sha256"])
PY
```

The worst field starts at 301.081453 µm. Doubling curvature would
reduce the radius magnitude below 15 mm. The Kit tree keeps the parent
after the refusal. At 82% the worst field reaches 4.72505253 µm, within
0.00001 µm on the pinned setup. Submission retraces that design.
Three calls and three work units remain. This example uses a known
setting to show recovery.

## Decisions and evidence

Construct `Refinement(Spec(source, "refine", seed))` for one automatic
G3 profile. `reset(seed=...)` follows the [Gymnasium API](https://gymnasium.farama.org/api/env/).
The caller chooses the task at construction. Reset seeds Gymnasium's
generator and opens a new Kit tree on that same task. This environment
draws no random optical parameters. Use the context manager or `close()`
to release the tree.

| Index | Command | Calls | Work |
| --- | --- | --- | --- |
| Reset | Inspect the brief and measure both fields | 2 | 1 |
| 0 | Submit and remeasure | 1 | 1 |
| 1–21 | Set 80% through 120% of starting curvature in 2% increments and measure | 2 | 2 |
| 22 | Try 200% and measure | 2 | 2 |

Targets are absolute, in 1/mm rounded to seven decimal places. A
refusal leaves the Project unchanged and remeasures it at full cost.
An index outside the action space raises before any tool call.
`info` gives the decision's cost, remaining budget, validity
(`valid_action` is null on reset), error code, terminal reason,
reward terms and current reading. The reading includes exact spots,
arrivals, availability, goal status, Project hash and Kit node.

Each episode has ten calls and nine work units including reset.
Generating and verifying the task at setup is separate from these
policy costs. Each measurement counts one work unit for both fields.
Submission terminates even on a miss. Four probes without submission
exhaust both budgets and truncate the episode, even if the last
reading met the goals. Neither case permits another step until reset.
Unexpected tool failures raise. Keep failed runs out of training.
For a completed single environment, `env.transcript()` gives the
trusted harness a detached [G4 replay record](agent-tools.md#replay-a-design-decision).
Keep the spec, transcript, [source attribution](lens-sources.md#source-partition)
and [MIT notice](../LICENSE) with saved designs.

## Policy input

Send only the observation dictionary to the network. Its arrays carry
no family labels, seeds, private witness, future results or rewards.
The environment is partially observed. The policy sees one surface
and measurements, without the full prescription.

| Key | Contents in order |
| --- | --- |
| `lens` | Starting and current signed curvature × 15 mm, field angle / 5°, wavelength / 1000 nm, stop radius / 6 mm, spot limit / 20 µm, minimum fine arrivals / 6400 |
| `spots` | Available, enough arrivals in both fields, meets brief, axis feature, edge feature. All zero for unavailable spots |
| `history` | Starting quality at 0, then most recent quality per probe. −1 for unseen, 0 for refused, clipped below the floor or unavailable |
| `budget` | Remaining calls / 10 and work / 9 |
| `mask` | One bit per action. Allows submission and nominal radii in 15–500 mm magnitude. All zero after the episode |

Features use float32 and the mask uses int8. The mask is advisory.
It checks the numeric envelope. Kit and Engine still have to verify
geometry and optical validity. Actions with a zero bit can be attempted
while the episode is active. Repeating a setting costs another probe.

For spot limit L and measured radius r in µm, each field feature is
L / (L + r). Quality is the smaller feature, or zero if a field is
unavailable or either ray count misses the floor. The default training
reward adds the change in quality and 1 for a successful submission,
subtracts 0.25 for a refused edit and charges 0.01 per step work unit.
The fixed reset cost is in the budget and has no reward. Pass a
`Weights` value at construction to change these terms. Only the tool
reading determines whether the brief is met.

## Run a training batch

Use the `rl_python` function defined above. The [Stable-Baselines3
2.7.1 adapter](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/vec_envs.html)
accepts one to four training tasks. Each lane has a separate tree
and budget. The CPU executes them sequentially.

```sh
rl_python - <<'PY'
import numpy as np
from optics_gym.imaging.tasks import Spec
from optics_gym.rl.adapter import training_batch
from optics_gym.rl.environment import PERCENT, SUBMIT

batch = training_batch([Spec("ramsden", "refine", 0), Spec("huygens", "refine", 1)])
try:
    batch.reset()
    obs, rewards, done, infos = batch.step(np.array([SUBMIT, 1 + PERCENT.index(82)]))
    assert done.tolist() == [True, False]
    print(infos[0]["terminal"], infos[1]["remaining"])
finally:
    batch.close()
PY
```

`DummyVecEnv` combines termination and truncation into `done` and
resets each finished lane immediately. Read `infos[i]["terminal_observation"]`
for its final state and `infos[i]["TimeLimit.truncated"]` for exhaustion.
Here the first lane submits immediately. The second retains six calls
and six work units. Held-out families are refused at batch construction.
Use a separate single environment for evaluation.
