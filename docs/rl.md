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

## Export and check a rollout

Run the pinned [Stable-Baselines3 A2C](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/a2c.html)
policy locally on CPU. The collector samples a categorical action from
all 23 choices. It can attempt masked edits. It collects four vector
steps with two training lanes and performs no optimizer step.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
rl_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python "$@"
}
OUT=$(mktemp -d)
PYTHONHASHSEED=37 rl_python -m optics_gym.rl.rollout --seed 17 --save "$OUT/train.json"
PYTHONHASHSEED=707 rl_python -m optics_gym.rl.rollout --seed 17 --replay "$OUT/train.json"
```

The file must be new. Both invocations should print the same initial
tensor and rollout digests. The policy seed controls initialization
and sampling. It does not select the tasks. These were the sampled
indices with seed 17 on Python 3.12.16 and the pinned Linux wheels.

| Lane | Task | Indices | Boundary |
| --- | --- | --- | --- |
| 0 | Ramsden, seed 0 | 18, 16, 6, 9 | Four probes, truncated |
| 1 | Huygens, seed 1 | 4, 0, 7, 10 | Submitted after one probe, reset, then two probes |

The second lane's last episode is still open at the collection horizon.
The first lane resets after truncation even on the last vector step.
All reset readings and costs are retained, including that unused reset.

### Read the training file

`gym.a2c-rollout.v1` is a local experiment record. Its header binds
the two trusted tasks to Lens records and permissions, MIT notice,
optical recipe, runtime versions, adapter hashes, training weights,
policy settings and initial tensor identity. `briefs` contains the
public starting native Projects and constraints. Keep them with
the header. Generation witnesses are excluded.

- `initial[lane]` records reset. In `steps[time][lane]`, only `input`
  is a network observation. SB3 stores it in float32, including the
  mask. Keep the action, sampled natural log probability, value,
  episode start, results, rewards and targets outside the input.
- `parent` identifies the Project and Kit node at decision time.
  `info.control` records the submitted command or signed edit with
  units. The resulting reading includes both new identities.
  `after` is the actual next observation, including the last observation
  of a finished episode. `reset` holds the subsequent reset information
  if the lane restarted. It belongs to the next episode.
- `reward` is the raw float32 vector reward. `buffer_reward` includes
  SB3's correction for a time limit. On the last Ramsden step, the
  critic estimated 0.5170514 at the final observation. The trainer
  used −0.0484691 + 0.99 × 0.5170514 ≈ 0.4634117. Submission receives
  no continuation value. A still-open lane uses its last observation
  to estimate the remaining return. `advantage` and `target_return`
  are the trainer's targets. None of these affect the measured spots.

### Ingestion boundary

Use `checked_batch(record, seed=17)` from `optics_gym.rl.rollout` as a
context manager. It checks the training selection first, builds a fresh
policy and two new optical sessions, resamples and compares the entire
canonical record. Only then can the caller access the regenerated
on-policy buffer. Replacing a training observation with evaluation
data, adding an outcome to an input or changing a sample fails.
The file never supplies executable code, task selection or model weights.

This strict check targets the same pinned runtime and machine. It is
stricter than the optical replay tolerance because small value changes
can change the sampled policy update. Use the commands in a dedicated
CPU process. The collector uses the pinned SB3 setup hook and callback
fields and temporarily controls random generators and CPU thread count.
Recheck the API and numerical results before changing versions.

## Take one CPU step

Use the [cached RL environment](#run-a-refinement). Start with a new
directory. The first command after setup produces the training batch.
The next two commands run the same experiment independently.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
rl_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python "$@"
}
OUT=$(mktemp -d)
PYTHONHASHSEED=37 rl_python -m optics_gym.rl.rollout --seed 17 --save "$OUT/train.json"
PYTHONHASHSEED=91 rl_python -m optics_gym.rl.update "$OUT/train.json" --save "$OUT/policy.json"
PYTHONHASHSEED=319 rl_python -m optics_gym.rl.update "$OUT/train.json" --replay "$OUT/policy.json"
```

Both invocations check the entire rollout before the optimizer can run.
Each starts with the same seed, collects eight decisions on two training
eyepieces and calls the pinned A2C trainer once. Replay redoes this
single step from the initial policy. It leaves the saved model untouched.
Use `--seed` consistently to try another initial policy.

The model has 2,360 parameters. The actor and critic each have a
16-unit tanh layer. SB3 uses the whole batch with learning rate
0.0007, value coefficient 0.5, no entropy bonus and gradient norm
limit 0.5. The first RMSprop step uses zero initial running average,
decay 0.99 and epsilon 0.00001. For a clipped gradient g the parameter
change is −0.0007 g / (√(0.01 g²) + 0.00001). The test independently
checks this change for every parameter.

### What changed

With seed 17, Python 3.12.16 and the pinned CPU wheels, the mean total
variation of the eight action distributions was 0.0153787. For each
observation take half the sum over all 23 actions of the absolute
probability changes. Then average across observations. This shows
that the actor changed. It provides no evidence of optical improvement.

- Initial tensors `20c82066cc603137d233e2384d138a3149b0cbdee1ed7cf829bdf0ad443ae06b`
- Updated tensors `312432cf308597871f3861660faefe0fbaaaeb8d4814bc18cb4a27dc7dd2ca45`

The local `gym.a2c-policy.v1` file contains float32 parameters encoded
as JSON numbers, the training header and notices, trainer and rollout
digests, update count and distribution change. It is for inference.
It omits optimizer state. Keep the rollout with it for reproduction.

Both commands load the saved values into a new CPU policy, compare all
tensors by digest and require identical probabilities on every training
observation. For inference from Python call
`load_policy(path, expected_sha256=identity)` from `optics_gym.rl.update`
with the **Policy identity** printed by the trusted update. This is the
digest of the whole canonical record, distinct from the tensor hashes
above. Keep that value separately. Computing it from an untrusted file
cannot verify its origin.

[Compare the two actors with a scripted search](policy-comparison.md)
on separate lens families before interpreting the update.
