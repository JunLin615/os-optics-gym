# Compare policies on held-out optics

The scripted search met **6 of 6** briefs. Both the initial actor and
the actor after [one CPU update](rl.md#take-one-cpu-step) met **0 of 6**.
On every task the updated actor probed the same absolute setting
three times. The experiment shows why a change in model parameters or
average spot size alone is insufficient evidence of better decisions.

## Reproduce the comparison

Use the optional [pinned Linux CPU wheels](rl.md#run-a-refinement) and
a new local directory. Each stage checks the earlier inputs. The
comparison independently repeats the single training update from its
seed and checks the saved policy before it opens a held-out task.
It freezes both actors throughout evaluation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
rl_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/rl-requirements.txt python "$@"
}
OUT=$(mktemp -d)
PYTHONHASHSEED=37 rl_python -m optics_gym.rl.rollout --seed 17 --save "$OUT/train.json"
PYTHONHASHSEED=91 rl_python -m optics_gym.rl.update "$OUT/train.json" --save "$OUT/policy.json"
PYTHONHASHSEED=111 rl_python -m optics_gym.rl.evaluate "$OUT/train.json" "$OUT/policy.json" --save "$OUT/held-out.json" > "$OUT/summary.txt"
PYTHONHASHSEED=333 rl_python -m optics_gym.rl.evaluate "$OUT/train.json" "$OUT/policy.json" --replay "$OUT/held-out.json" > "$OUT/replay.txt"
diff -u "$OUT/summary.txt" "$OUT/replay.txt"
cat "$OUT/summary.txt"
```

Both processes should report the same evaluation digest on the same
machine. The private `gym.held-out-refinement.v1` file preserves Lens
attributions, the MIT notice, training and policy identities, observations,
decisions, full Kit sessions and submitted native Projects. The
`by` field distinguishes actor and scripted choices from client submission.
Keep this file outside training. The training importer rejects it.

## Fixed protocol

The [protocol recorded before evaluation](https://github.com/JunLin615/os-optics-gym/pull/35)
uses the [two held-out families](lens-sources.md#source-partition).
Each supplies automatic refinement tasks with seeds 0, 1 and 2. The
training pair consists of Ramsden and Huygens eyepieces. Publications
and optical families are disjoint across splits. All controllers see
the same [policy features](rl.md#policy-input) at a given state.

- **Initial and updated actors.** Seed 17, greedy predictions. Check
  the initial parameter digest against the training record. Load the
  updated actor from the saved numerical weights. Each chooses from
  the same 23 actions, including early submission.
- **Scripted.** Probe 90% and 110% of the starting signed curvature.
  Recover normalized worst-field RMS as 1/q − 1 from quality q.
  Fit the [quadratic](imaging-tasks.md#reproduce-task-difficulty) to
  squared RMS at those settings and the start. Round the estimated
  minimum to the nearest allowed 2% grid point between 80% and 120%.
  If the fit is unavailable, try the best observed setting. The 100%
  grid point approximates the start at the action's quoted precision.
- **Shared client.** Reserve decision four for submission if still
  open. Honor any earlier submission. Start each controller in a fresh
  Kit tree with ten calls and nine work units including reset. Keep
  refusals in the totals. Each probe and submission measures both
  fields at the same fixed detector.

## Results

Values are the larger of the on-axis and edge geometric RMS spot
radii in µm. Lower is better. Success also requires sufficient fine-grid
arrivals and all [brief constraints](imaging-tasks.md#generating-a-brief).
The last column gives the scripted final curvature relative to the start.

| Family and seed | Limit | Start | Initial actor | Updated actor | Scripted | Setting |
| --- | --- | --- | --- | --- | --- | --- |
| Triplet 0 | 10 | 267.33 | 222.73 | 222.73 | 7.35 | 88% |
| Triplet 1 | 15 | 289.90 | 322.97 | 322.97 | 11.93 | 118% |
| Triplet 2 | 20 | 128.56 | 93.39 | 93.39 | 15.95 | 92% |
| Four lenses 0 | 10 | 294.78 | 327.25 | 327.25 | 2.44 | 118% |
| Four lenses 1 | 15 | 436.13 | 388.90 | 388.90 | 11.66 | 82% |
| Four lenses 2 | 20 | 208.25 | 2034.22 | 172.01 | 12.93 | 88% |
| Mean | — | 270.83 | 564.91 | 254.54 | 10.38 | — |

All three controllers used **54 calls, 48 work units and 30 two-field
measurements each** across six episodes. Per episode that includes the
initial inspection and reading, three edit and measurement pairs and
submission. No edits were refused. No readings were unavailable. The
client made all 18 submissions. Each submitted Project was remeasured
in a fresh Engine session within 0.00001 µm. Harness verification and
task generation are outside the policy budget.

On the red four-lens task the initial actor chose 98%, 84% and 200%.
The updated actor chose 98% on every probe, including the other five
tasks. This removed one large error. The other five final prescriptions
were unchanged by training. In two cases the updated actor left a
worse design than it started with. The repeated measurement cost it
a chance to estimate which way to move.

These results use Python 3.12.16 and the development stack. They cover
one training seed and three profiles of each of two held-out designs.
The exercise tests geometric spot quality and a ray-count floor.
It establishes neither production yield nor an Arena result.
