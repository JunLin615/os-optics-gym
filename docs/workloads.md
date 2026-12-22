# Offline training and evaluation tasks

Start with two original MIT optical families. Both expose the same actions.
The policy needs to inspect the measurements because a successful lens
position on one bench can fail on the other.

| Family | Split | Native layout | Radius limit |
| --- | --- | --- | --- |
| [green-focus](../fixtures/focus/README.md) | train | 532 nm, single positive lens | 0.020 mm |
| [red-relay](../fixtures/relay/README.md) | evaluation | 635 nm, fixed negative and movable positive lenses | 0.017 mm |

## Generate and replay a variant

```python
from optics_gym import Episode, Trajectory, Variant, recorded, validate_split, variant_for_task

train = Variant.create("green-focus", seed=0)
held = Variant.create("red-relay", seed=0)
validate_split(training=[train], evaluation=[held])

env = Episode(variant=train, seed=82)
initial = recorded(env.observe())
env.move_lens(105)
env.submit()
restored = Trajectory.from_json(Trajectory(env.history).to_json()).replay()
assert variant_for_task(restored.observe().task) == train
assert recorded(restored.observe()).beam_radius_mm < initial.beam_radius_mm
```

`gym.variant.v1` records the family, split, seed and canonical SHA-256 of
the unmodified parent Project. All variants are derivatives. Keep the
parent's MIT notice. The only initial change is the movable lens position.
The versioned task name, for example `green-focus/rail-v1/0`, and initial
Project hash bind that derivation to every decision. Reset restores it.
A separate run seed belongs to the policy. The original `green-focus`
task without a suffix still replays unchanged.

The `rail-v1` generator orders the 15 other detents by the
[canonical digest](decisions.md) of `["rail-v1", parent_project_sha256, z_mm]`.
The zero-based index is the nonnegative variant seed modulo 15. Seeds 0–14
visit every different starting design once. Larger seeds repeat positions
and still have distinct task identities. Count unique Projects separately
when measuring diversity.

## Split rule

Split by the registered native family before generating any training data.
Every seed and descendant of a family stays on the same side. A caller
cannot select the split by changing a label. `validate_split` rejects a
misplaced family even when only one side is supplied. Replay checks the
versioned recipe and the regenerated initial Project. The evaluation family
is public and intended for behavioral checks. It cannot provide a blind
benchmark or demonstrate generalization to an unseen competition.
