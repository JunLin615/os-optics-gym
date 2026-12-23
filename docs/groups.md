# Train on optical trajectories

## Sample a group

Start with the [tiny supervised experiment](language.md#train-and-reload-a-tiny-qwen2)
and its offline environment. Keep the new experiment's `$run` path and
its trusted `experiment.json`. This example samples, saves and verifies
six independent attempts to refocus the same finite relay.

```sh
group="$(mktemp -d)/group.json"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python - "$run" "$group" <<'PY'
from pathlib import Path
import sys
from optics_gym.checkpoint import read, save
from optics_gym.curriculum.tasks import Lesson
from optics_gym.groups import Plan, sample, verify
from optics_gym.records import digest

run, output = map(Path, sys.argv[1:])
plan = Plan(Lesson("relay", "focus", 0), sampler=31, size=6)
identity = read(run / "experiment.json")["trained"]
save(output, sample(plan, run / "trained", identity))
group = verify(read(output), plan, run / "trained", identity)
print("group", digest(group))
for seed, attempt in zip(plan.streams, group["attempts"], strict=True):
    result = attempt["result"]
    print(seed, result["sampled"], result["usage"]["calls"],
          result["usage"]["work"], result["outcome"])
PY
```

A `Plan` selects a training lesson, sampler seed and two to eight slots.
Resolve the split before constructing any lens. The sampler loads
one verified policy in evaluation mode with gradients disabled. Each
slot gets a new native Project, private Kit tree, 20 calls and 26
work units. The [G11 menu](language-validation.md#what-the-model-controls)
uses only observed history. All slots start at the same detector
and prescription. No other slot supplies an action or observation.

For slot `i`, start a private Torch generator with the first eight
hex digits of the [canonical digest](../optics_gym/records.py) of
`{"lesson": asdict(plan.lesson), "sampler": plan.sampler, "slot": i}`
interpreted as an unsigned integer. Reject duplicate seeds within a
group. Adding slots or evaluating in another order leaves existing
streams unchanged. Independent draws can reach the same lens.
Retain every attempt and its own charges.

## Relay results

The two N-BK7 elements start with L1 front radius 98.56 mm. The
object is at −170 mm and the detector stays at 62.300414 mm.
At 550 nm the target is at most 15 µm at both fields with at least
4,690 fine-grid arrivals each. All six attempts terminated by
submission. The two rollbacks restored the original Project.

| Slot | Stream | Model choices | Sampled tokens | Calls | Work | Worst RMS µm | Met |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 2535788813 | Bend +10%, submit | 3 | 4 | 4 | 5.285345 | Yes |
| 1 | 2025812515 | Fit, undo | 2 | 4 | 17 | 59.415362 | No |
| 2 | 3129987203 | Bend +10%, submit | 3 | 4 | 4 | 5.285345 | Yes |
| 3 | 4210634337 | Fit, submit | 2 | 3 | 17 | 6.643362 | Yes |
| 4 | 2320007356 | Fit, submit | 2 | 3 | 17 | 6.643362 | Yes |
| 5 | 322924787 | Bend −10%, undo | 3 | 5 | 4 | 59.415362 | No |

Here a bend changes **curvature** relative to the start. The +10%
probe set L1 S1 to 0.0111607 mm⁻¹. It gave 5.285345 µm on axis
and 4.129835 µm off axis at four work units. Keeping the Kit fit
gave 5.000105 and 6.643362 µm at 17 units. Improving the axial
spot alone would favor the more expensive result with the worse
edge field. This is one training example.

## Recover probabilities and evidence

In each attempt, `record` contains the complete G9 conversation,
responses, costs, native submission and terminal reason. The
`decisions` list records the input and output IDs for each policy
call. At each branching position, `choices` lists the zero-based
output position, legal next token IDs and the selected natural log
probability. The token is `tokens[position]`. A position omitted
from this list was forced by the menu, with probability one.

In slot 0 the first call chose at positions 10 and 51, then the
second call chose at 10. The probability of this exact trajectory
under the restricted policy is
`exp(−0.24921749 − 0.38051949 − 1.05476182) ≈ 0.1855374`.
Across all six attempts there are 15 sampled positions among 606
output tokens. Host calls consume budget and have no policy tokens.

`assemble` checks group size, slot order, identity, budgets and
record digests. Before learning, `verify` uses the caller's trusted
plan and checkpoint identity, reconstructs every action and response
from scratch, compares the entire saved group exactly and retraces
each submitted lens. It returns the fresh records. Verification
work sits outside the policy budgets. Exact comparisons assume the
same pinned CPU environment. No reward or official score is part
of the group. [Compute separate feedback and take one gradient step](group-objective.md).
