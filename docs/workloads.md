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

## Scripted search

`radius-search@1` looks at the recorded spot at the current position and
submits as soon as the target is met. Otherwise it bisects an untested
interval next to the best position visited. The policy seed chooses the
first direction when both sides are available. Later probes favor the
wider interval, with seeded tie breaking. The search reserves two attempts
before probing so it can return to the best measured design and submit.
One or two attempts suffice only for immediate submission under this rule.
It assumes a single useful focus region and can miss a distant minimum.

For example, the green variant below starts at 103 mm. A probe at 107 mm
increases beam radius. With three attempts the policy returns to 103 mm
and submits an unmet design. With eight it continues to explore, measures
0.011286 mm at 105 mm and submits on attempt five.

```python
from optics_gym import Batch, Rollout, Variant, recorded, run_batch

start = Variant.create("green-focus", 0)
requests = [Rollout(start, seed=0, attempt_limit=limit) for limit in (3, 8)]
batch = run_batch(requests)
assert batch.to_json() == run_batch(reversed(requests)).to_json()
restored = Batch.from_json(batch.to_json()).replay(expected_sha256=batch.identity)
results = {env.observe().index: recorded(env.observe()).assessment for env in restored}
assert results == {3: "UNMET", 5: "MET"}
```

Each `gym.rollout.v1` request combines a variant, policy seed and positive
attempt limit. The runner gives every request its own episode, measurements
and budget. It executes in input order, rejects duplicate requests and
sorts completed traces by request digest. `gym.batch.v1` binds each request,
its recording digest and its complete trajectory. The batch checksum covers
the canonical schema and ordered entries.

Loading checks structure, request consistency, pins and checksums. Call
`replay()` to recompute the transitions **and** rerun the scripted policy.
This catches valid manual edits that the recorded policy would never choose.
Provide a separately retained digest via `expected_sha256` or the CLI's
`--expected-sha256` to detect replacement by another valid batch, including
removal of an entire episode. A mixed batch supports comparison only.

## Training export

Use [the three export commands](../README.md#export-decisions-for-training)
with new output paths. Pass `--expected-sha256` with an independently saved
input identity to verify the batch on export or the training set on import.
To compare feedback settings, export the same batch to another file with
`--target-bonus 20 --cost-per-attempt 3`.

```python
from optics_gym import Rollout, TrainingSet, Variant, run_batch

task = Variant.create("green-focus", 0)
batch = run_batch([Rollout(task, seed=0, attempt_limit=3)])
data = TrainingSet(batch)
restored = TrainingSet.from_json(data.to_json(), expected_sha256=data.identity)
first, recovery, submission = restored.examples()
assert len(recovery.history) == 2
before, probe = recovery.history
assert probe[1].beam_radius_mm > before[1].beam_radius_mm
assert recovery.target.z_mm == before[0].lens_z_mm
assert submission.episode_reward == -3
```

For supervised examples, feed only `history` to the policy. It contains
ordered pairs of observations and raw evidence through the current decision.
Keep the action target, episode reward and trajectory identity outside
the input. The recovery above returns to the smaller spot but misses the
optical target. Retaining failures makes budget trade-offs visible.

`gym.training.v1` contains the complete source batch and three sections.

| Section | Contents |
| --- | --- |
| `recordings` | Each training family's recording digest, native metadata, runtime and requirements identities and MIT notice. |
| `measurements` | Only visited Projects, keyed by full Project hash, with local OS evidence, native Project hash and Engine input hash. |
| `training` | The [training rule](decisions.md#measurements-and-feedback), weights and outcomes keyed by trajectory identity. |

Export checks the split before writing and replays the scripted policy.
It rejects the entire batch if any trajectory comes from an evaluation
family or carries unverified client metadata. Re-import repeats these checks,
rebuilds each section from the pinned local sources and compares the full
canonical document. Changing weights affects only `training` and the outer
hash. Keep the source checkout for verification. No Engine installation,
provider, live session or official Arena report is required.
