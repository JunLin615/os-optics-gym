# Group-relative optical training

This local GRPO objective gives feedback on a **submitted** design.
A good fit that the agent rolls back confers no success bonus. Keep
the complete [optical group](groups.md) and its charges unchanged.
The reward is a Gym training choice. It has no official standing.

## Reward from a verified conversation

Let `t` be the maximum allowed spot radius in µm and `r` the larger
of the two submitted geometric RMS radii, also in µm. Deduct the same
cost from each applicable base value.

| Terminal result | Base value |
| --- | --- |
| Measured submission with sufficient rays | `1[all goals met] + 0.5 × 1[count and spacer met] + 0.5 × t/(t+r)` |
| Unavailable submission reading or inadequate aperture | −0.5 |
| Exhaustion without submission or unrecoverable tool error | −1 |

The cost is `0.1 × work used / work limit + 0.1 × failed calls / call limit`.
All Kit trials, including work on discarded branches, count according
to the optical meter. Each dispatched refusal still costs a call and
its recorded work. If the fit finishes but Kit cannot save its
candidate, the terminal reply still records the actual debit. Count
that amount once in `failed_reservations`. The trial breakdown is
unknown. A transient failure that cannot be reproduced will still
fail group verification.

The free-form parsing diagnostic in G11 has no
part in the update. An incomplete group fails ingestion.

With these prices, any measured pass beats any miss. Assembly credit
keeps the lens count and spacing relevant when a small spot is easy
to obtain on the wrong system. The bounded, dimensionless spot term
distinguishes different defocus errors without a singularity at zero.
The prices express a training preference for economical actions.
`work_price` can be varied for a separate analysis of the same records.

## Probability ratios and clipping

1. Regenerate the whole group under its trusted plan and frozen
   checkpoint. Give the learner a separate immutable batch. Each
   choice has its public prompt plus earlier action tokens, the
   legal token IDs, selected ID and recorded log probability. Later
   tokens, future replies and rewards stay outside the model input.
   Loading the sampler preserves the caller's CPU random stream.
2. Subtract the mean reward within this brief and divide by the
   population standard deviation. Equal rewards get equal advantages.
   At deviation ≤ 10⁻⁸ set all advantages to zero. There is no update
   signal for this case.
3. At every sampled position compute a new log probability from the
   logits over the same legal IDs. Use `ρ = exp(new_logp − old_logp)`
   with the old policy fixed. For advantage `A` minimize the negative
   of `min(ρ × A, clamp(ρ, 0.8, 1.2) × A)`. The sign matters. Increasing
   probability on a bad decision still incurs its full penalty.
4. Average over the sampled positions in one trajectory, then average
   over trajectories. Prompts, tool responses, host actions, padding
   and forced tokens have no direct loss. The model can still attend
   to earlier tokens. A path with no sampled choices is rejected.
   There is no reference-policy penalty (coefficient zero).
   `outside` counts all ratios outside the interval, including changes
   where the unclipped term wins.

## Check the gradient by hand

Consider two equally likely actions with rewards 0 and 2. The
advantages are −1 and +1. Let `p` be the new probability of action
one. The two ratios are `2(1−p)` and `2p`. Repeat the second
trajectory's sampled term twice to check equal trajectory weighting.

| p | Ratios | Mean loss | Derivative with respect to logit one |
| ---: | --- | ---: | ---: |
| 0.5 | 1, 1 | 0 | −0.5 |
| 0.9 | 0.2, 1.8 | −0.2 | 0 |
| 0.1 | 1.8, 0.2 | 0.8 | −0.18 |

At equal logits the loss is zero but the gradient is nonzero.
An SGD step of 0.2 changes logits `[0, 0]` to `[−0.1, 0.1]`.
The [test](../tests/groups/test_objective.py) includes a third,
masked logit of 100. It remains unchanged.

## Take one step on the relay

Use `$run`, `$group` and the offline settings from the
[six-attempt example](groups.md#sample-a-group). This command changes
only an in-memory copy of the supervised model.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python - "$run" "$group" <<'PY'
from pathlib import Path
import sys
import torch
from optics_gym.checkpoint import read
from optics_gym.curriculum.tasks import Lesson
from optics_gym.groups import Plan
from optics_gym.groups.objective import objective, prepare
from optics_gym.language import policy
from optics_gym.records import digest

run = Path(sys.argv[1])
saved = read(Path(sys.argv[2]))
key = read(run / "experiment.json")["trained"]
plan = Plan(Lesson("relay", "focus", 0), 31, 6)
batch = prepare(saved, plan, run / "trained", key)
model, _, _, _ = policy.restore(run / "trained", key)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03, foreach=False)
print("rewards", batch.rewards)
loss, before = objective(model, batch)
print("advantages", before["advantages"])
print("initial ratios", before["ratios"])
loss.backward()
optimizer.step()
with torch.no_grad():
    _, after = objective(model, batch)
    print("updated loss", after["loss"], "outside", after["outside"])
assert digest(saved) == batch.group_sha256
PY
```

| Slot | Reward | Advantage | Active tokens |
| ---: | ---: | ---: | ---: |
| 0 | 1.854340 | 0.767653 | 3 |
| 1 | 0.535401 | −1.454115 | 2 |
| 2 | 1.854340 | 0.767653 | 3 |
| 3 | 1.781142 | 0.644349 | 2 |
| 4 | 1.781142 | 0.644349 | 2 |
| 5 | 0.585401 | −1.369889 | 3 |

The mean reward is 1.398628 and population deviation is 0.593644.
Slots 1 and 5 both returned to the original 59.415362 µm spot.
Slot 1 used 13 more work units, lowering its reward by 0.05.
All 15 initial ratios were one. On this training group a pilot
step of 0.01 left every ratio inside the interval. The rate of 0.03
exercises clipping on six positions and gives a new surrogate loss
of approximately −0.093697. This is a gradient check on the sampled
data. [Compare optical performance after learning](grpo.md) on separate
validation rollouts.
